"""Generate token rollouts for the held-out sessions.

The held-out sessions (``holdout_sessions.json`` in the run's inputs) never appear
in training. For each we take a random ``n_context + n_generate`` window of its
recording, condition on the first ``n_context`` real tokens of that window plus the
session's channel + session ids (which index the feature table), then
autoregressively generate ``n_generate`` more tokens per channel. With
``--n-burn-in N`` the window is ``n_context + N + n_generate`` long and N extra tokens
are generated before the ``n_generate`` that are evaluated; the output records
``n_burn_in`` so downstream code drops them with the context. Channel-layout
models (MEG-Mamba) roll out each channel independently; joint-layout models
(MEG-Mamba-2) roll out all channels together, sampling every channel's next token
from one step of the model. Saves one ``*_gen.npz`` per session (``generated`` and
``real`` tokens, ``(T, n_parcels)``).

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

from .data import load_inputs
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


def _sampling_logits(model, out):
    """(..., V) logits from the model output (models with a non-logit head define output_logits)."""
    f = getattr(model, "output_logits", None)
    return f(out) if f is not None else out


def _sample(logits, temperature=1.0, top_k=0, top_p=1.0, generator=None):
    """Sample one token per row. logits (M, V) → (M,)."""
    logits = logits / max(temperature, 1e-6)
    logits = _filter_logits(logits, top_k=top_k, top_p=top_p)
    probs = logits.softmax(dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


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
):
    """Per-channel autoregressive rollout with O(1)-per-step state caching.

    Args:
        context:     (M, n_ctx) int tokens — M independent channel-sequences.
        channel_ids: (M,) int channel index for each row.
        n_generate:  number of new tokens to generate per row.
        session_ids: (M,) int session index (indexes the feature table).
        temperature / top_k / top_p: sampling controls (defaults = plain
            multinomial at temperature 1.0).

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

    total_len = n_ctx + n_generate
    inference_params = InferenceParams(max_seqlen=total_len, max_batch_size=M)

    # Prefill: process the whole context (seqlen_offset stays 0 → full forward
    # path populates each row's conv/SSM cache with the end-of-context state).
    logits = model(
        context,
        channel_ids,
        inference_params=inference_params,
        session_ids=session_ids,
    )  # (M, n_ctx, V)
    inference_params.seqlen_offset = n_ctx  # → step mode hereafter

    next_tok = _sample(_sampling_logits(model, logits[:, -1]), temperature, top_k, top_p, gen)  # (M,)
    out = [next_tok]
    for _ in range(n_generate - 1):
        logits = model(
            next_tok.unsqueeze(1),
            channel_ids,
            inference_params=inference_params,
            session_ids=session_ids
        )  # (M, 1, V)
        inference_params.seqlen_offset += 1
        next_tok = _sample(_sampling_logits(model, logits[:, 0]), temperature, top_k, top_p, gen)
        out.append(next_tok)

    generated = torch.stack(out, dim=1)  # (M, n_generate)

    return torch.cat([context, generated], dim=1)  # (M, total_len)


@torch.no_grad()
def generate_joint(
    model,
    context,
    n_generate,
    session_ids,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
    seed=0,
):
    """Joint autoregressive rollout over all channels with O(1)-per-step state caching.

    Args:
        context:     (B, n_ctx, C) int tokens — B independent windows.
        n_generate:  number of new timesteps (all C channels each) to generate.
        session_ids: (B,) int session index per window (indexes the feature table).
        temperature / top_k / top_p: sampling controls, applied to each channel's
            next-token distribution.

    Returns:
        (B, n_ctx + n_generate, C) int tokens (context followed by generations).
    """
    from mamba_ssm.utils.generation import InferenceParams

    if n_generate < 1:
        raise ValueError("n_generate must be >= 1.")
    model.eval()
    device = next(model.parameters()).device
    context = context.to(device).long()  # (B, n_ctx, C)
    B, n_ctx, C = context.shape
    session_ids = session_ids.to(device).long()
    gen = torch.Generator(device=device).manual_seed(seed)

    # Each Mamba-3 layer allocates its cache from the batch it is given (B rows
    # for the latent stream, B·C for per-channel streams), keyed by layer index.
    inference_params = InferenceParams(max_seqlen=n_ctx + n_generate, max_batch_size=B)

    def sample(logits):  # (B, C, V) -> (B, C)
        return _sample(logits.float().reshape(B * C, -1), temperature, top_k, top_p, gen).reshape(B, C)

    logits = model(context, session_ids, inference_params=inference_params, num_last_tokens=1)  # (B, 1, C, V)
    inference_params.seqlen_offset = n_ctx

    next_tok = sample(logits[:, -1])
    out = [next_tok]
    for _ in range(n_generate - 1):
        logits = model(next_tok.unsqueeze(1), session_ids, inference_params=inference_params)  # (B, 1, C, V)
        inference_params.seqlen_offset += 1
        next_tok = sample(logits[:, 0])
        out.append(next_tok)

    generated = torch.stack(out, dim=1)  # (B, n_generate, C)
    return torch.cat([context, generated], dim=1)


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
    p.add_argument("--n-burn-in", type=int, default=0,
                   help="extra generated steps between the context and the saved rollout; "
                        "they are generated but marked for dropping (n_burn_in in the output)")
    p.add_argument("--session-batch", type=int, default=4,
                   help="held-out sessions per chunk; per-channel kernel batch = session_batch x n_parcels.")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-sessions", type=int, default=0,
                   help="roll out at most this many held-out sessions, picked in turn from each "
                        "dataset (seeded by --seed); 0 = all")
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
    if args.inputs is None:
        in_dir = Path(json.loads((rdir / "training_config.json").read_text())["inputs_dir"])
    else:
        in_dir = inputs_dir(args.inputs)
    manifest, holdout_sessions, features_path = load_inputs(in_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(rdir / args.checkpoint, device, session_features=features_path)
    C = model.n_parcels

    tag = Path(args.checkpoint).stem
    out = Path(args.output_dir) if args.output_dir else generated_dir(args.model, args.run, tag)
    out.mkdir(parents=True, exist_ok=True)
    chunks = None if args.chunks is None else {int(c) for c in args.chunks.split(",")}
    cfg_name = "generate_config.json" if chunks is None else f"generate_config.chunks-{args.chunks.replace(',', '+')}.json"
    (out / cfg_name).write_text(json.dumps(
        {**vars(args), "run_dir": str(rdir), "inputs_dir": str(in_dir), "git": git_info()}, indent=2))
    total_len = args.n_context + args.n_burn_in + args.n_generate
    eval_set = set(holdout_sessions)
    entries = [(int(e["index"]), e) for e in manifest["entries"] if int(e["index"]) in eval_set]
    if args.max_sessions and len(entries) > args.max_sessions:
        rng = np.random.RandomState(args.seed)
        by_dataset = {}
        for item in entries:
            by_dataset.setdefault(item[1].get("dataset", ""), []).append(item)
        for items in by_dataset.values():
            rng.shuffle(items)
        picked = []
        while len(picked) < args.max_sessions:
            for name in sorted(by_dataset):
                if by_dataset[name] and len(picked) < args.max_sessions:
                    picked.append(by_dataset[name].pop())
        entries = sorted(picked, key=lambda item: item[0])
    print(f"Generating for {len(entries)} eval sessions "
          f"(n_context={args.n_context}, n_burn_in={args.n_burn_in}, n_generate={args.n_generate}, "
          f"session_batch={args.session_batch})")

    n_done = 0
    for chunk_idx, i in enumerate(range(0, len(entries), args.session_batch)):
        if chunks is not None and chunk_idx not in chunks:
            continue
        chunk = entries[i:i + args.session_batch]
        contexts, reals, sess, sids = [], [], [], []
        for idx, e in chunk:
            with h5py.File(tokens_path(e), "r") as h:
                T = h["tokens"].shape[0]
                if T < total_len:
                    print(f"  skip {e['session']} ({T} tokens < {total_len})")
                    continue
                start = int(np.random.RandomState(args.seed + idx).randint(0, T - total_len + 1))
                seg = np.asarray(h["tokens"][start:start + total_len], dtype=np.int64)  # (total_len, C)
            contexts.append(seg[:args.n_context].T)  # (C, n_ctx)
            reals.append(seg)  # (total_len, C)
            sess.append(idx)
            sids.append(e["session"])
        if not contexts:
            continue

        B = len(contexts)
        sampling = dict(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                        seed=args.seed + chunk_idx)  # independent sampling stream per chunk
        if model.data_layout == "joint":
            context = torch.from_numpy(np.stack(contexts)).transpose(1, 2)  # (B, n_ctx, C)
            gen = generate_joint(model, context, args.n_burn_in + args.n_generate, torch.tensor(sess), **sampling)
            gen = gen.transpose(1, 2).cpu().numpy()  # (B, C, total_len)
        else:
            context = torch.from_numpy(np.stack(contexts)).reshape(B * C, args.n_context)  # (B*C, n_ctx)
            channel_ids = torch.arange(C).repeat(B)  # (B*C,)
            session_ids = torch.tensor(sess).repeat_interleave(C)  # (B*C,) session idx per row
            gen = generate(model, context, channel_ids, args.n_burn_in + args.n_generate,
                           session_ids=session_ids, **sampling)
            gen = gen.cpu().numpy().reshape(B, C, total_len)  # (B, C, total_len)

        for j, sid in enumerate(sids):
            # _safe_name flattens any dataset-prefix slash for the on-disk filename
            np.savez(
                out / f"{_safe_name(sid)}_gen.npz",
                generated=gen[j].T.astype(np.int32),  # (total_len, C)
                real=reals[j].astype(np.int32),  # (total_len, C)
                session_id=sid, n_context=args.n_context, n_burn_in=args.n_burn_in,
                sfreq=manifest.get("sfreq", 250),
            )
            n_done += 1
        print(f"  [{n_done}/{len(entries)}] {sids[0]}…{sids[-1]}")

    print(f"Done — {n_done} eval sessions → {out}")


if __name__ == "__main__":
    main()
