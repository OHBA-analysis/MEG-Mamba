"""Generate token rollouts.

For each session we take its rollout window (``data.rollout_window``, held out of
training), condition on the first ``--n-context`` real tokens of that window, then
generate the rest of the window autoregressively, one channel at a time. Saves one
``<session>_gen.npz`` per session with the ``generated`` and ``real`` tokens,
``(window_len, n_parcels)``; ``generated`` starts with the context.

A trained model is rolled out on its window sessions: sessions it trained on outside
their rollout windows. A session-encoder model distilled from it (``distill.py``) is
rolled out on the same sessions, or with ``--unseen`` on the sessions that were never
trained on. It gets its session embedding from the rest of the recording: the tokens
outside the window, cut into stretches of the reference length it was distilled with.

Example:

    python -m meg_mamba.generate --run runs/meg-mamba --checkpoint snapshot_e3.pt --out rollouts/
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mamba_ssm.utils.generation import InferenceParams

from .data import free_stretches, read_tokens, rollout_window
from .model import load_model


def reference_pieces(n_samples, window, ref_len, min_len=64):
    """``(start, stop)`` stretches of a recording for the session encoder: consecutive
    ``ref_len``-token pieces of the parts outside ``window``, in time order. If not even
    one fits (a short recording), one shorter piece: a multiple of 8 tokens, at least
    ``min_len``."""
    pieces = [(first + k * ref_len, first + (k + 1) * ref_len)
              for first, n_starts in free_stretches(n_samples, ref_len, [window])
              for k in range((n_starts - 1) // ref_len + 1)]
    if pieces:
        return pieces
    first, n_starts = max(free_stretches(n_samples, min_len, [window]), key=lambda g: g[1],
                          default=(0, 0))
    length = min(n_starts + min_len - 1, ref_len) // 8 * 8
    if length < min_len:
        raise ValueError(f"no {min_len}-token reference stretch outside the window ({n_samples} tokens)")
    return [(first, first + length)]


@torch.no_grad()
def encode_session(model, tokens, pieces, piece_batch=4):
    """Session embedding (C, d_model) of one recording for a model with a session encoder.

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
def generate(model, context, channel_ids, n_generate, session_ids, seed=0, session_term=None):
    """Per-channel autoregressive rollout with O(1)-per-step state caching.

    Args:
        context:     (M, n_ctx) int tokens — M independent channel-sequences.
        channel_ids: (M,) int channel index for each row.
        n_generate:  number of new tokens to generate per row.
        session_ids: (M,) int session index of each row (lookup session embedding).
        seed:        seed of the sampling.
        session_term: (M, d_model) session embedding of each row, for a model with a
            session encoder (``encode_session``).

    Returns:
        (M, n_ctx + n_generate) int tokens (context followed by generations).
    """
    model.eval()
    device = next(model.parameters()).device
    context = context.to(device).long()
    channel_ids = channel_ids.to(device).long()
    session_ids = session_ids.to(device).long()
    M, n_ctx = context.shape
    rng = torch.Generator(device=device).manual_seed(seed)
    cond = {} if session_term is None else {"session_term": session_term.to(device)}

    def sample(logits):  # (M, V) → (M,)
        return torch.multinomial(logits.softmax(dim=-1), 1, generator=rng).squeeze(-1)

    # The whole context in one pass, which leaves each row's conv/SSM state in the
    # cache; then one token at a time.
    inference_params = InferenceParams(max_seqlen=n_ctx + n_generate, max_batch_size=M)
    logits = model(context, channel_ids, session_ids, inference_params=inference_params, **cond)
    inference_params.seqlen_offset = n_ctx
    out = [sample(logits[:, -1])]
    for _ in range(n_generate - 1):
        logits = model(out[-1].unsqueeze(1), channel_ids, session_ids,
                       inference_params=inference_params, **cond)
        inference_params.seqlen_offset += 1
        out.append(sample(logits[:, 0]))
    return torch.cat([context, torch.stack(out, dim=1)], dim=1)


def main():
    p = argparse.ArgumentParser(description="Generate rollouts.")
    p.add_argument("--run", required=True, help="run directory of train.py or distill.py")
    p.add_argument("--checkpoint", required=True,
                   help="checkpoint file in the run directory, e.g. snapshot_e3.pt or distilled.pt")
    p.add_argument("--out", required=True, help="directory to write the rollouts to")
    p.add_argument("--data", default=None, help="directory of token files (default: the run's)")
    p.add_argument("--unseen", action="store_true",
                   help="session-encoder models: roll out the unseen sessions instead of the "
                        "window sessions")
    p.add_argument("--n-context", type=int, default=1000,
                   help="real tokens at the start of each rollout window (4 s at 250 Hz); the rest "
                        "of the window is generated")
    p.add_argument("--session-batch", type=int, default=8,
                   help="sessions rolled out together; the kernel batch is this x n_parcels")
    p.add_argument("--chunks", default=None,
                   help="comma list of session-batch indices to run (default: all). Each batch "
                        "has its own sampling seed, so jobs that each run some chunks give the "
                        "same files as one job running all of them.")
    p.add_argument("--seed", type=int, default=0, help="seed of the sampling")
    args = p.parse_args()

    if args.n_context % 8 != 0:
        raise SystemExit(f"--n-context ({args.n_context}) must be a multiple of 8 (Mamba-3 MIMO kernel).")

    run = Path(args.run)
    config = json.loads((run / "training_config.json").read_text())
    data_dir = Path(args.data or config["data"])
    window_len = config["window_len"]
    n_generate = window_len - args.n_context
    index = {name: i for i, name in enumerate(config["sessions"])}

    device = torch.device("cuda")
    model = load_model(run / args.checkpoint, device)
    C = model.n_parcels
    encoder = model.session_embedding == "encoder"
    if args.unseen and not encoder:
        raise SystemExit("--unseen needs a session-encoder model: the trained model has no "
                         "embedding for a session it never trained on.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = config["unseen" if args.unseen else "window"]
    chunks = None if args.chunks is None else {int(c) for c in args.chunks.split(",")}
    print(f"Generating for {len(names)} sessions (n_context={args.n_context}, "
          f"n_generate={n_generate}, session_batch={args.session_batch})")

    n_done = 0
    for chunk_idx, i in enumerate(range(0, len(names), args.session_batch)):
        if chunks is not None and chunk_idx not in chunks:
            continue
        done, contexts, reals, terms, n_ref = [], [], [], [], []
        for name in names[i:i + args.session_batch]:
            tokens = read_tokens(data_dir, name)  # (T, C)
            window = rollout_window(len(tokens), window_len, index[name])
            if window is None:
                print(f"  skip {name} ({len(tokens)} tokens < {window_len})")
                continue
            seg = np.asarray(tokens[window[0]:window[1]], dtype=np.int64)  # (window_len, C)
            if encoder:
                pieces = reference_pieces(len(tokens), window, config["ref_len"])
                terms.append(encode_session(model, tokens, pieces))
                n_ref.append(sum(b - a for a, b in pieces))
            contexts.append(seg[:args.n_context].T)  # (C, n_ctx)
            reals.append(seg)
            done.append(name)
        if not done:
            continue

        B = len(done)
        gen = generate(
            model,
            torch.from_numpy(np.stack(contexts)).reshape(B * C, args.n_context),
            torch.arange(C).repeat(B),
            n_generate,
            session_ids=torch.tensor([index[name] for name in done]).repeat_interleave(C),
            seed=args.seed + chunk_idx,
            session_term=torch.cat(terms) if encoder else None,  # (B*C, d_model)
        )
        gen = gen.cpu().numpy().reshape(B, C, window_len)

        for j, name in enumerate(done):
            np.savez(
                out / f"{name}_gen.npz",
                generated=gen[j].T.astype(np.uint8),  # (window_len, C)
                real=reals[j].astype(np.uint8),
                session=name, n_context=args.n_context,
                **({"n_reference": n_ref[j]} if encoder else {}),
            )
        n_done += B
        print(f"  [{n_done}/{len(names)}] {done[0]}…{done[-1]}"
              + (f" (reference tokens {min(n_ref)}–{max(n_ref)})" if encoder else ""))

    print(f"Done — {n_done} sessions → {out}")


if __name__ == "__main__":
    main()
