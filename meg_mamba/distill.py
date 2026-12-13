"""Train the session encoder.

A trained model (``train.py``) has one learned session embedding per session it was
trained on. The session encoder gives the session embedding of any session from
``--ref-len`` tokens of all its parcels. Here it is trained to reproduce the model's
learned embeddings (mean squared error). The model itself is not changed.

The model's test sessions have no learned embedding and are not used. Its validation
sessions are held out and validate the encoder, which reads the parts of them outside
their validation windows.

Writes to the run directory: ``session_encoder_metrics.json`` as it trains, then
``session_encoder.pt`` and ``session_encoder_config.json`` at the end.
``generate.py --test`` then rolls the model out on its test sessions.

Example:

    python -m meg_mamba.distill --run runs/meg-mamba
"""

import argparse
import json
import time
from pathlib import Path

import mamba_ssm
import numpy as np
import torch

from .data import free_stretches, load_tokens, read_tokens, rollout_window, session_rows
from .generate import encode_session, reference_pieces
from .model import SessionEncoder, load_model
from .train import BETAS, GRAD_CLIP, WEIGHT_DECAY, get_lr

VAL_EVERY = 500


def training_batch(tokens, session_ids, n_sessions, n_parcels, ref_len, rng):
    """A reference stretch of ``n_sessions`` random sessions, each at a random position
    and with ``n_parcels`` random parcels: tokens (S, P, R), channel_ids (S, P) and the
    rows of the sessions' learned embeddings (S,)."""
    picked = rng.choice(len(tokens), n_sessions, replace=False)
    refs, channels = [], []
    for i in picked:
        t = tokens[i]
        a = int(rng.integers(len(t) - ref_len + 1))
        ch = np.sort(rng.choice(t.shape[1], n_parcels, replace=False))
        refs.append(t[a:a + ref_len][:, ch].T)
        channels.append(ch)
    return (torch.from_numpy(np.stack(refs)), torch.from_numpy(np.stack(channels)),
            torch.tensor([session_ids[i] for i in picked]))


@torch.no_grad()
def evaluate(encoder, references, target, scale):
    """Mean squared error of the session embeddings of whole sessions, as a fraction of
    ``scale``. ``references``: (tokens, reference pieces) per session; ``target`` (S, d_emb)."""
    encoder.eval()
    embedding = torch.stack([encode_session(encoder, tokens, pieces) for tokens, pieces in references])
    encoder.train()
    return float((embedding - target).pow(2).mean() / scale)


def main():
    p = argparse.ArgumentParser(description="Train the session encoder of a trained model.")
    p.add_argument("--run", required=True, help="run directory of train.py")
    p.add_argument("--checkpoint", default="latest.pt", help="checkpoint of the model in the run directory")
    p.add_argument("--data", default=None, help="directory of token files (default: the run's)")
    p.add_argument("--ref-len", type=int, default=15000,
                   help="tokens of a reference stretch (60 s at 250 Hz)")
    p.add_argument("--sessions", type=int, default=32, help="sessions per step")
    p.add_argument("--parcels", type=int, default=16, help="random parcels of each reference stretch")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")

    run = Path(args.run)
    config = json.loads((run / "training_config.json").read_text())
    data_dir = args.data or config["data"]
    index = {name: i for i, name in enumerate(config["sessions"])}

    model = load_model(run / args.checkpoint, device)
    table = model.session_emb.weight.detach().float()  # (n_sessions, d_emb)
    rows = session_rows(config, len(table))
    encoder = SessionEncoder(n_parcels=model.n_parcels, vocab_size=model.vocab_size, d_emb=model.d_emb)

    # Sessions the model trained on: its validation sessions validate, the rest train.
    held_out = set(config["test"]) | set(config["validation"])
    names = [name for name in config["sessions"] if name not in held_out]
    tokens = load_tokens(data_dir, names)
    train = [(t, rows[name]) for name, t in zip(names, tokens) if len(t) >= args.ref_len]
    if len(train) < len(names):
        print(f"  dropped {len(names) - len(train)} of {len(names)} sessions: shorter than {args.ref_len} tokens")
    tokens, session_ids = [t for t, _ in train], [s for _, s in train]
    references, val_ids = [], []
    for name in config["validation"]:
        t = read_tokens(data_dir, name)
        window = rollout_window(len(t), config["window_len"], index[name])
        if window is not None and free_stretches(len(t), encoder.receptive_field, [window]):
            references.append((t, reference_pieces(len(t), window, args.ref_len, encoder.receptive_field)))
            val_ids.append(rows[name])
    if not train or not references:
        raise SystemExit("no training or no validation session is long enough for a reference stretch.")
    n_sessions, n_parcels = min(args.sessions, len(train)), min(args.parcels, model.n_parcels)
    print(f"Model: {run} ({args.checkpoint}) | train on {len(train)} sessions, validate on "
          f"{len(references)} | {len(config['test'])} test sessions | {args.ref_len}-token reference stretches")

    # Targets: the model's learned session embeddings. The encoder's offset is their mean
    # over the training sessions, and ``scale`` their mean square about it.
    mean = table[session_ids].mean(dim=0)  # (d_emb,)
    scale = (table[session_ids] - mean).pow(2).mean()
    encoder.offset.copy_(mean)
    encoder = encoder.to(device).train()
    del model
    print(f"Session encoder: {sum(p.numel() for p in encoder.parameters()) / 1e6:.3f}M params")

    params = list(encoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=WEIGHT_DECAY, betas=BETAS)
    metrics, losses, t0 = [], [], time.time()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, args.steps + 1):
        # Linear warmup, then a cosine to zero at the last step.
        lr = get_lr(step - 1, args.warmup_steps, args.lr, args.steps, args.steps - args.warmup_steps)
        for g in optimizer.param_groups:
            g["lr"] = lr
        reference, channel_ids, sessions = (
            x.to(device) for x in training_batch(tokens, session_ids, n_sessions, n_parcels, args.ref_len, rng))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            embedding = encoder(reference, channel_ids)
        loss = (embedding - table[sessions]).pow(2).mean() / scale
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        optimizer.step()
        losses.append(loss.item())

        if step % VAL_EVERY == 0 or step == args.steps:
            train_loss, losses = float(np.mean(losses)), []
            val = evaluate(encoder, references, table[val_ids], scale)
            print(f"step {step}/{args.steps}: unexplained {train_loss:.4f}, validation {val:.4f} "
                  f"(lr {lr:.2e}, gnorm {float(gnorm):.2f}, {(time.time() - t0) / step:.3f} s/step, "
                  f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)
            metrics.append({"step": step, "train": train_loss, "val": val})
            (run / "session_encoder_metrics.json").write_text(json.dumps(metrics, indent=2))

    record = {"encoder": encoder.config, **vars(args), "mamba_ssm": mamba_ssm.__version__}
    tmp = run / "session_encoder.pt.tmp"
    torch.save(encoder.state_dict(), tmp)
    tmp.replace(run / "session_encoder.pt")
    (run / "session_encoder_config.json").write_text(json.dumps(record, indent=2))
    print(f"Done — {run / 'session_encoder.pt'}")


if __name__ == "__main__":
    main()
