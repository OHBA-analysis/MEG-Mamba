"""Generate token rollouts.

For each session we take its rollout window (``data.rollout_window``), condition on the first ``--n-context`` real tokens of that window, then
generate the rest of the window autoregressively, one channel at a time. Saves one
``<session>_gen.npz`` per session with the ``generated`` and ``real`` tokens,
``(window_len, n_parcels)``; ``generated`` starts with the context.

By default the model is rolled out on its validation sessions: sessions it trained on
outside their rollout windows, with their learned session embedding. With ``--test``
it is rolled out on the test sessions, which it never trained on. Their session
embedding comes from the session encoder (``distill.py``), which is given the rest of the recording: the
tokens outside the window, cut into stretches of the reference length it was trained
with.

Example:

    python -m meg_mamba.generate --run runs/meg-mamba --out rollouts/validation
    python -m meg_mamba.generate --run runs/meg-mamba --test --out rollouts/test
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mamba_ssm.utils.generation import InferenceParams

from .data import free_stretches, read_tokens, rollout_window
from .model import load_model, load_session_encoder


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
def encode_session(encoder, tokens, pieces, piece_batch=4):
    """Session embedding (C, d_model) of one recording from the session encoder.

    tokens: (T, C) int array; pieces: equal-length ``(start, stop)`` stretches. Each
    channel's embedding is averaged over the pieces.
    """
    device = next(encoder.parameters()).device
    C = tokens.shape[1]
    total = 0
    for i in range(0, len(pieces), piece_batch):
        ref = np.stack([tokens[a:b] for a, b in pieces[i:i + piece_batch]])  # (K, R, C)
        ref = torch.from_numpy(ref).to(device).permute(0, 2, 1).reshape(-1, ref.shape[1])  # (K*C, R)
        total = total + encoder(ref).reshape(len(pieces[i:i + piece_batch]), C, -1).sum(0)
    return total / len(pieces)


@torch.no_grad()
def generate(model, context, channel_ids, n_generate, session_ids=None, session_embedding=None, seed=0):
    """Per-channel autoregressive rollout with O(1)-per-step state caching.

    Args:
        context:     (M, n_ctx) int tokens — M independent channel-sequences.
        channel_ids: (M,) int channel index for each row.
        n_generate:  number of new tokens to generate per row.
        session_ids: (M,) int session index of each row, for sessions the model was
            trained on.
        session_embedding: (M, d_model) session embedding of each row, used instead of
            ``session_ids`` (``encode_session``).
        seed:        seed of the sampling.

    Returns:
        (M, n_ctx + n_generate) int tokens (context followed by generations).
    """
    model.eval()
    device = next(model.parameters()).device
    context = context.to(device).long()
    channel_ids = channel_ids.to(device).long()
    if session_embedding is None:
        session_ids = session_ids.to(device).long()
    else:
        session_ids, session_embedding = None, session_embedding.to(device)
    M, n_ctx = context.shape
    rng = torch.Generator(device=device).manual_seed(seed)

    def sample(logits):  # (M, V) → (M,)
        return torch.multinomial(logits.softmax(dim=-1), 1, generator=rng).squeeze(-1)

    # The whole context in one pass, which leaves each row's conv/SSM state in the
    # cache; then one token at a time.
    inference_params = InferenceParams(max_seqlen=n_ctx + n_generate, max_batch_size=M)
    logits = model(context, channel_ids, session_ids, session_embedding, inference_params=inference_params)
    inference_params.seqlen_offset = n_ctx
    out = [sample(logits[:, -1])]
    for _ in range(n_generate - 1):
        logits = model(out[-1].unsqueeze(1), channel_ids, session_ids, session_embedding,
                       inference_params=inference_params)
        inference_params.seqlen_offset += 1
        out.append(sample(logits[:, 0]))
    return torch.cat([context, torch.stack(out, dim=1)], dim=1)


def main():
    p = argparse.ArgumentParser(description="Generate rollouts.")
    p.add_argument("--run", required=True, help="run directory of train.py")
    p.add_argument("--checkpoint", default="latest.pt",
                   help="checkpoint file in the run directory, e.g. snapshot_e1.pt")
    p.add_argument("--out", required=True, help="directory to write the rollouts to")
    p.add_argument("--data", default=None, help="directory of token files (default: the run's)")
    p.add_argument("--test", action="store_true",
                   help="roll out the test sessions instead of the validation sessions, with "
                        "session embeddings from the session encoder")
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
    if n_generate < 1:
        raise SystemExit(f"--n-context ({args.n_context}) must be less than the rollout window ({window_len}).")
    index = {name: i for i, name in enumerate(config["sessions"])}

    device = torch.device("cuda")
    model = load_model(run / args.checkpoint, device)
    C = model.n_parcels
    if args.test:
        if not (run / "session_encoder.pt").exists():
            raise SystemExit(f"--test needs the session encoder: run distill.py on {run} first.")
        encoder_config = json.loads((run / "session_encoder_config.json").read_text())
        if encoder_config["checkpoint"] != args.checkpoint:
            raise SystemExit(f"the session encoder was trained for {encoder_config['checkpoint']}, "
                             f"not {args.checkpoint}.")
        encoder = load_session_encoder(run, device)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = config["test" if args.test else "validation"]
    chunks = None if args.chunks is None else {int(c) for c in args.chunks.split(",")}
    print(f"Generating for {len(names)} sessions (n_context={args.n_context}, "
          f"n_generate={n_generate}, session_batch={args.session_batch})")

    n_done = 0
    for chunk_idx, i in enumerate(range(0, len(names), args.session_batch)):
        if chunks is not None and chunk_idx not in chunks:
            continue
        done, contexts, reals, embeddings, n_ref = [], [], [], [], []
        for name in names[i:i + args.session_batch]:
            tokens = read_tokens(data_dir, name)  # (T, C)
            if tokens.shape[1] != C:
                raise SystemExit(f"{name} has {tokens.shape[1]} parcels, the model {C}.")
            window = rollout_window(len(tokens), window_len, index[name])
            if window is None:
                print(f"  skip {name} ({len(tokens)} tokens < {window_len})")
                continue
            seg = np.asarray(tokens[window[0]:window[1]], dtype=np.int64)  # (window_len, C)
            if args.test:
                pieces = reference_pieces(len(tokens), window, encoder_config["ref_len"])
                embeddings.append(encode_session(encoder, tokens, pieces))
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
            session_embedding=torch.cat(embeddings) if args.test else None,  # (B*C, d_model)
            seed=args.seed + chunk_idx,
        )
        gen = gen.cpu().numpy().reshape(B, C, window_len)

        for j, name in enumerate(done):
            np.savez(
                out / f"{name}_gen.npz",
                generated=gen[j].T.astype(np.uint8),  # (window_len, C)
                real=reals[j].astype(np.uint8),
                session=name, n_context=args.n_context,
                **({"n_reference": n_ref[j]} if args.test else {}),
            )
        n_done += B
        print(f"  [{n_done}/{len(names)}] {done[0]}…{done[-1]}"
              + (f" (reference tokens {min(n_ref)}–{max(n_ref)})" if args.test else ""))

    print(f"Done — {n_done} sessions → {out}")


if __name__ == "__main__":
    main()
