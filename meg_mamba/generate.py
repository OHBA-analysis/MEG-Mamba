"""Generate token rollouts.

For each session we take its rollout window (``data.rollout_window``), condition on the first ``--n-context`` real tokens of that window, then
generate the rest of the window autoregressively: one parcel at a time, or all the parcels
together for MEG-Mamba-2. Saves one
``<session>_gen.npz`` per session with the ``generated`` and ``real`` tokens,
``(window_len, n_parcels)``; ``generated`` starts with the context.

By default the model is rolled out on its validation sessions: sessions it trained on
outside their rollout windows, with their learned session embedding. With ``--test``
it is rolled out on the test sessions, which it never trained on. Their session
embedding comes from the session encoder (``distill.py``), which is given the rest of
the recording: the tokens outside the window, cut into stretches of the reference length
it was trained with. ``--encoder`` uses the session encoder for the validation sessions
too.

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

from .data import free_stretches, read_tokens, rollout_window, session_rows
from .model import MEGMamba2, load_model, load_session_encoder


def reference_pieces(n_samples, window, ref_len, min_len):
    """``(start, stop)`` stretches of a recording for the session encoder: consecutive
    ``ref_len``-token pieces of the parts outside ``window`` (None: the whole recording),
    in time order. If not even one fits (a short recording), one shorter piece of at
    least ``min_len`` tokens."""
    blocked = [] if window is None else [window]
    pieces = [(first + k * ref_len, first + (k + 1) * ref_len)
              for first, n_starts in free_stretches(n_samples, ref_len, blocked)
              for k in range((n_starts - 1) // ref_len + 1)]
    if pieces:
        return pieces
    gaps = free_stretches(n_samples, min_len, blocked)
    if not gaps:
        raise ValueError(f"no {min_len}-token reference stretch outside the window ({n_samples} tokens)")
    first, n_starts = max(gaps, key=lambda g: g[1])
    return [(first, first + n_starts + min_len - 1)]


@torch.no_grad()
def encode_session(encoder, tokens, pieces):
    """Session embedding (d_emb,) of one recording from the session encoder: the mean
    over its reference pieces.

    tokens: (T, C) int array, all parcels; pieces: equal-length ``(start, stop)`` stretches.
    """
    device = next(encoder.parameters()).device
    channel_ids = torch.arange(tokens.shape[1], device=device)[None]
    total = 0
    for a, b in pieces:
        piece = torch.from_numpy(np.ascontiguousarray(tokens[a:b].T)).to(device)[None]  # (1, C, R)
        total = total + encoder(piece, channel_ids)[0]
    return total / len(pieces)


@torch.no_grad()
def generate(model, context, channel_ids, n_generate, session_ids=None, session_embedding=None, seed=0,
             temperature=1.0):
    """Per-parcel autoregressive rollout with O(1)-per-step state caching.

    Args:
        context:     (M, n_ctx) int tokens — M independent parcel-sequences.
        channel_ids: (M,) int parcel index for each row.
        n_generate:  number of new tokens to generate per row.
        session_ids: (M,) int row of ``session_emb`` for each row, for sessions the model was
            trained on.
        session_embedding: (M, d_emb) session embedding of each row, used instead of
            ``session_ids`` (``encode_session``).
        seed:        seed of the sampling.
        temperature: the logits are divided by it before sampling.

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
        return torch.multinomial((logits / temperature).softmax(dim=-1), 1, generator=rng).squeeze(-1)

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


@torch.no_grad()
def generate_joint(model, context, n_generate, session_ids=None, session_embedding=None, seed=0, temperature=1.0):
    """Rollout of MEG-Mamba-2 with O(1)-per-step state caching: at each step one token per
    parcel is sampled, and all of them are the input of the next step.

    Args:
        context:     (B, n_ctx, C) int tokens of all the parcels of B sessions.
        n_generate:  number of new time steps.
        session_ids: (B,) int rows of ``session_emb``, for sessions the model was trained on.
        session_embedding: (B, d_emb) session embeddings, used instead of ``session_ids``
            (``encode_session``).
        seed:        seed of the sampling.
        temperature: the logits are divided by it before sampling.

    Returns:
        (B, n_ctx + n_generate, C) int tokens (context followed by generations).
    """
    model.eval()
    device = next(model.parameters()).device
    context = context.to(device).long()
    if session_embedding is None:
        session_ids = session_ids.to(device).long()
    else:
        session_ids, session_embedding = None, session_embedding.to(device)
    B, n_ctx, C = context.shape
    rng = torch.Generator(device=device).manual_seed(seed)

    def sample(logits):  # (B, C, V) → (B, 1, C)
        return torch.multinomial((logits.flatten(0, 1) / temperature).softmax(dim=-1), 1, generator=rng).view(B, 1, C)

    # The batch size of the cache differs between the private and the latent layers; each
    # layer allocates its own.
    inference_params = InferenceParams(max_seqlen=n_ctx + n_generate, max_batch_size=B * C)
    logits = model(context, session_ids, session_embedding, inference_params=inference_params)
    inference_params.seqlen_offset = n_ctx
    out = [sample(logits[:, -1])]
    for _ in range(n_generate - 1):
        logits = model(out[-1], session_ids, session_embedding, inference_params=inference_params)
        inference_params.seqlen_offset += 1
        out.append(sample(logits[:, 0]))
    return torch.cat([context, *out], dim=1)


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
    p.add_argument("--encoder", action="store_true",
                   help="use the session encoder for the validation sessions too, instead of their "
                        "learned session embeddings")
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
    p.add_argument("--temperature", type=float, default=1.0,
                   help="the logits are divided by this before sampling")
    args = p.parse_args()
    use_encoder = args.test or args.encoder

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
    if use_encoder:
        if not (run / "session_encoder.pt").exists():
            raise SystemExit(f"no session encoder in {run}: run distill.py on it first.")
        encoder_config = json.loads((run / "session_encoder_config.json").read_text())
        if encoder_config["checkpoint"] != args.checkpoint:
            raise SystemExit(f"the session encoder was trained for {encoder_config['checkpoint']}, "
                             f"not {args.checkpoint}.")
        encoder = load_session_encoder(run, device)
    else:
        rows = session_rows(config, model.session_emb.num_embeddings)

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
            if use_encoder:
                pieces = reference_pieces(len(tokens), window, encoder_config["ref_len"], encoder.receptive_field)
                embeddings.append(encode_session(encoder, tokens, pieces))
                n_ref.append(sum(b - a for a, b in pieces))
            contexts.append(seg[:args.n_context])  # (n_ctx, C)
            reals.append(seg)
            done.append(name)
        if not done:
            continue

        B = len(done)
        context = torch.from_numpy(np.stack(contexts))  # (B, n_ctx, C)
        session_ids = None if use_encoder else torch.tensor([rows[name] for name in done])
        embedding = torch.stack(embeddings) if use_encoder else None
        seed = args.seed + chunk_idx
        if isinstance(model, MEGMamba2):
            gen = generate_joint(model, context, n_generate, session_ids, embedding, seed, args.temperature)
        else:
            gen = generate(
                model,
                context.transpose(1, 2).reshape(B * C, args.n_context),
                torch.arange(C).repeat(B),
                n_generate,
                session_ids=None if use_encoder else session_ids.repeat_interleave(C),
                session_embedding=embedding.repeat_interleave(C, 0) if use_encoder else None,
                seed=seed, temperature=args.temperature,
            ).view(B, C, window_len).transpose(1, 2)
        gen = gen.cpu().numpy()  # (B, window_len, C)

        for j, name in enumerate(done):
            np.savez(
                out / f"{name}_gen.npz",
                generated=gen[j].astype(np.uint8),  # (window_len, C)
                real=reals[j].astype(np.uint8),
                session=name, n_context=args.n_context,
                **({"n_reference": n_ref[j]} if use_encoder else {}),
            )
        n_done += B
        print(f"  [{n_done}/{len(names)}] {done[0]}…{done[-1]}"
              + (f" (reference tokens {min(n_ref)}–{max(n_ref)})" if use_encoder else ""))

    print(f"Done — {n_done} sessions → {out}")


if __name__ == "__main__":
    main()
