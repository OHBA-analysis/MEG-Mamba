"""Generate token rollouts for the held-out sessions.

The held-out sessions (``holdout_sessions.json`` in the run's inputs) never appear
in training. For each we take a random ``n_context + n_generate`` window of its
recording, condition on the first ``n_context`` real tokens of that window plus the
session's channel + session ids (which index the feature table), then
autoregressively generate ``n_generate`` more tokens per channel. Saves one
``*_gen.npz`` per session (``generated`` and ``real`` tokens, ``(T, n_parcels)``).

A run trained with ``--holdout sessions+windows`` is rolled out on its window sessions
(``window_sessions`` in ``training_config.json``) instead: sessions it trained on
outside their rollout windows. Its held-out sessions stay unseen. A session-encoder model
distilled from such a run (``distill.py``) is rolled out on them with ``--unseen``, into
``<checkpoint name>_unseen``.

A model with a session encoder gets its session term from the rest of the recording:
the tokens outside the window, cut into stretches of the training reference length
(``--ref-tokens`` limits how many tokens it is given).

Output: ``$MEG_MAMBA_PROJECT/generated/<model>/<run>/<checkpoint>/`` unless
``--output-dir`` is given.

Example:

    python -m meg_mamba.generate --model meg-mamba --run v1-rest --checkpoint snapshot_e3.pt
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from .data import free_stretches, load_inputs, rollout_window
from .models import MODELS, load_model
from .paths import generated_dir, inputs_dir, run_dir, tokens_path
from .utils import git_info


def _safe_name(sid):
    return sid.replace("/", "_").replace("\\", "_")


def _filter_logits(logits, top_k=0, top_p=1.0):
    """Top-k / nucleus (top-p) filtering along the last (vocab) axis.

    logits: (..., V). Returns logits with filtered entries set to -inf.
    """
    if top_k and top_k < logits.shape[-1]:
        kth = logits.topk(top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        remove = cum > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        remove = torch.zeros_like(remove).scatter(-1, sorted_idx, remove)
        logits = logits.masked_fill(remove, float("-inf"))

    return logits


def _sample(logits, temperature=1.0, top_k=0, top_p=1.0, generator=None):
    """Sample one token per row. logits (M, V) → (M,)."""
    logits = logits / max(temperature, 1e-6)
    logits = _filter_logits(logits, top_k=top_k, top_p=top_p)
    probs = logits.softmax(dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def reference_pieces(n_samples, window, ref_len, max_tokens=0, min_len=64):
    """``(start, stop)`` stretches of a recording for the session encoder: consecutive
    ``ref_len``-token pieces of the parts outside ``window``, in time order, at most
    ``max_tokens`` tokens in total (0 = no limit). If not even one fits (a short
    recording, or ``max_tokens`` < ``ref_len``), one shorter piece: a multiple of 8
    tokens, at least ``min_len``."""
    pieces = [(first + k * ref_len, first + (k + 1) * ref_len)
              for first, n_starts in free_stretches(n_samples, ref_len, [window])
              for k in range((n_starts - 1) // ref_len + 1)]
    if max_tokens:
        pieces = pieces[:max_tokens // ref_len]
    if pieces:
        return pieces
    first, n_starts = max(free_stretches(n_samples, min_len, [window]), key=lambda g: g[1],
                          default=(0, 0))
    length = min(n_starts + min_len - 1, max_tokens or ref_len, ref_len) // 8 * 8
    if length < min_len:
        raise ValueError(f"no {min_len}-token reference stretch outside the window "
                         f"({n_samples} tokens, --ref-tokens {max_tokens})")
    return [(first, first + length)]


@torch.no_grad()
def encode_session(model, tokens, pieces, piece_batch=4):
    """Session term (C, d_model) of one recording for a model with a session encoder.

    tokens: (T, C) int array; pieces: equal-length ``(start, stop)`` stretches. Each
    channel's summary is averaged over the pieces.
    """
    device = next(model.parameters()).device
    C = tokens.shape[1]
    total = 0
    for i in range(0, len(pieces), piece_batch):
        ref = np.stack([tokens[a:b] for a, b in pieces[i:i + piece_batch]])  # (K, R, C)
        ref = torch.from_numpy(ref).to(device).permute(0, 2, 1).reshape(-1, ref.shape[1])  # (K*C, R)
        total = total + model.session_encoder(ref).reshape(len(pieces[i:i + piece_batch]), C, -1).sum(0)
    return model.session_term(total / len(pieces))


@torch.no_grad()
def generate(
    model,
    context,
    channel_ids,
    n_generate,
    session_ids,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
    seed=0,
    session_term=None,
):
    """Per-channel autoregressive rollout with O(1)-per-step state caching.

    Args:
        context:     (M, n_ctx) int tokens — M independent channel-sequences.
        channel_ids: (M,) int channel index for each row.
        n_generate:  number of new tokens to generate per row.
        session_ids: (M,) int session index (indexes the feature table).
        temperature / top_k / top_p: sampling controls (defaults = plain
            multinomial at temperature 1.0).
        session_term: (M, d_model) session term of each row, for a model with a
            session encoder (``encode_session``).

    Returns:
        (M, n_ctx + n_generate) int tokens (context followed by generations).
    """
    from mamba_ssm.utils.generation import InferenceParams

    model.eval()
    device = next(model.parameters()).device
    context = context.to(device).long()  # (M, n_ctx)
    channel_ids = channel_ids.to(device).long()  # (M,)
    M, n_ctx = context.shape
    session_ids = session_ids.to(device).long()
    gen = torch.Generator(device=device).manual_seed(seed)
    cond = {} if session_term is None else {"session_term": session_term.to(device)}

    total_len = n_ctx + n_generate
    inference_params = InferenceParams(max_seqlen=total_len, max_batch_size=M)

    # Prefill: process the whole context (seqlen_offset stays 0 → full forward
    # path populates each row's conv/SSM cache with the end-of-context state).
    logits = model(
        context,
        channel_ids,
        inference_params=inference_params,
        session_ids=session_ids,
        **cond,
    )  # (M, n_ctx, V)
    inference_params.seqlen_offset = n_ctx  # → step mode hereafter

    next_tok = _sample(logits[:, -1], temperature, top_k, top_p, gen)  # (M,)
    out = [next_tok]
    for _ in range(n_generate - 1):
        logits = model(
            next_tok.unsqueeze(1),
            channel_ids,
            inference_params=inference_params,
            session_ids=session_ids,
            **cond,
        )  # (M, 1, V)
        inference_params.seqlen_offset += 1
        next_tok = _sample(logits[:, 0], temperature, top_k, top_p, gen)
        out.append(next_tok)

    generated = torch.stack(out, dim=1)  # (M, n_generate)

    return torch.cat([context, generated], dim=1)  # (M, total_len)


def main():
    p = argparse.ArgumentParser(description="Generate rollouts for the held-out sessions.")
    p.add_argument("--model", default="meg-mamba", choices=sorted(MODELS))
    p.add_argument("--run", required=True,
                   help="run name under $MEG_MAMBA_PROJECT/runs/<model> (or a path)")
    p.add_argument("--checkpoint", default="best_model.pt",
                   help="checkpoint file in the run directory, e.g. snapshot_e3.pt")
    p.add_argument("--inputs", default=None,
                   help="inputs to take held-out sessions + features from (default: the run's)")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--n-context", type=int, default=1000)   # 4 s @ 250 Hz
    p.add_argument("--n-generate", type=int, default=7500)  # 30 s self-conditioned
    p.add_argument("--session-batch", type=int, default=4,
                   help="held-out sessions per chunk; kernel batch = session_batch x n_parcels.")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ref-tokens", type=int, default=0,
                   help="session-encoder models: give the encoder at most this many tokens of the "
                        "recording outside the rollout window (0 = all of it)")
    p.add_argument("--unseen", action="store_true",
                   help="session-encoder models: roll out the unseen sessions of the run "
                        "(unseen_sessions in training_config.json) instead of its window sessions")
    p.add_argument("--chunks", default=None,
                   help="comma list of session-batch indices to run (default: all). Each "
                        "batch keeps its index-based seed, so jobs that each run some "
                        "chunks give the same files as one job running all of them.")
    args = p.parse_args()

    # The MIMO kernel prefills the whole context in one chunked pass, so the
    # context length must be a multiple of chunk_size (8) — same constraint
    # train.py enforces on --seq-len. (n_generate is unconstrained: it is rolled
    # out one token at a time through the step kernel.)
    if args.n_context % 8 != 0:
        raise SystemExit(
            f"--n-context ({args.n_context}) must be a multiple of 8 for the "
            f"Mamba-3 MIMO kernel (chunk_size=8)."
        )

    rdir = run_dir(args.model, args.run)
    training_config = json.loads((rdir / "training_config.json").read_text())
    if args.inputs is None:
        in_dir = Path(training_config["inputs_dir"])
    else:
        in_dir = inputs_dir(args.inputs)
    total_len = args.n_context + args.n_generate
    if training_config.get("holdout") in ("windows", "sessions+windows") and (
            total_len != training_config["holdout_window_len"]
            or args.seed != training_config["holdout_window_seed"]):
        raise SystemExit(
            f"{rdir.name} held out {training_config['holdout_window_len']}-token windows placed "
            f"with seed {training_config['holdout_window_seed']} and trained on the rest of each "
            f"session: --n-context + --n-generate and --seed must match them.")
    manifest, holdout_sessions, features_path = load_inputs(in_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(rdir / args.checkpoint, device, session_features=features_path)
    C = model.n_parcels
    encoder = getattr(model, "session_embedding", "features") == "encoder"
    ref_len = training_config.get("ref_len", 0) if encoder else 0

    if args.unseen and not (encoder and training_config.get("unseen_sessions")):
        raise SystemExit("--unseen needs a session-encoder model whose run has unseen sessions.")
    tag = Path(args.checkpoint).stem + ("_unseen" if args.unseen else "")
    out = Path(args.output_dir) if args.output_dir else generated_dir(args.model, args.run, tag)
    out.mkdir(parents=True, exist_ok=True)
    chunks = None if args.chunks is None else {int(c) for c in args.chunks.split(",")}
    cfg_name = "generate_config.json" if chunks is None else f"generate_config.chunks-{args.chunks.replace(',', '+')}.json"
    (out / cfg_name).write_text(json.dumps(
        {**vars(args), "run_dir": str(rdir), "inputs_dir": str(in_dir), "git": git_info()}, indent=2))
    if args.unseen:
        eval_set = set(training_config["unseen_sessions"])
    else:
        eval_set = set(training_config.get("window_sessions") or holdout_sessions)
    entries = [(int(e["index"]), e) for e in manifest["entries"] if int(e["index"]) in eval_set]
    print(f"Generating for {len(entries)} eval sessions "
          f"(n_context={args.n_context}, n_generate={args.n_generate}, "
          f"session_batch={args.session_batch})")

    n_done = 0
    for chunk_idx, i in enumerate(range(0, len(entries), args.session_batch)):
        if chunks is not None and chunk_idx not in chunks:
            continue
        chunk = entries[i:i + args.session_batch]
        contexts, reals, sess, sids, terms, n_ref = [], [], [], [], [], []
        for idx, e in chunk:
            with h5py.File(tokens_path(e), "r") as h:
                T = h["tokens"].shape[0]
                window = rollout_window(T, total_len, idx, args.seed)
                if window is None:
                    print(f"  skip {e['session']} ({T} tokens < {total_len})")
                    continue
                seg = np.asarray(h["tokens"][window[0]:window[1]], dtype=np.int64)  # (total_len, C)
                if encoder:
                    pieces = reference_pieces(T, window, ref_len, args.ref_tokens)
                    terms.append(encode_session(model, h["tokens"][:], pieces))
                    n_ref.append(sum(b - a for a, b in pieces))
            contexts.append(seg[:args.n_context].T)  # (C, n_ctx)
            reals.append(seg)  # (total_len, C)
            sess.append(idx)
            sids.append(e["session"])
        if not contexts:
            continue

        B = len(contexts)
        context = torch.from_numpy(np.stack(contexts)).reshape(B * C, args.n_context)  # (B*C, n_ctx)
        channel_ids = torch.arange(C).repeat(B)  # (B*C,)
        session_ids = torch.tensor(sess).repeat_interleave(C)  # (B*C,) session idx per row

        gen = generate(
            model,
            context,
            channel_ids,
            args.n_generate,
            session_ids=session_ids,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed + chunk_idx,  # independent sampling stream per chunk
            session_term=torch.cat(terms) if encoder else None,  # (B*C, d_model)
        )
        gen = gen.cpu().numpy().reshape(B, C, total_len)  # (B, C, total_len)

        for j, sid in enumerate(sids):
            # _safe_name flattens any dataset-prefix slash for the on-disk filename
            np.savez(
                out / f"{_safe_name(sid)}_gen.npz",
                generated=gen[j].T.astype(np.int32),  # (total_len, C)
                real=reals[j].astype(np.int32),  # (total_len, C)
                session_id=sid, n_context=args.n_context,
                sfreq=manifest.get("sfreq", 250),
                **({"n_reference": n_ref[j]} if encoder else {}),
            )
            n_done += 1
        print(f"  [{n_done}/{len(entries)}] {sids[0]}…{sids[-1]}"
              + (f" (reference tokens {min(n_ref)}–{max(n_ref)})" if encoder else ""))

    print(f"Done — {n_done} eval sessions → {out}")


if __name__ == "__main__":
    main()
