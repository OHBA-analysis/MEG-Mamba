"""Train the session encoder.

A trained model (``train.py``) has one learned session embedding per session it was
trained on. The session encoder gives the session embedding of any session from
``--ref-len`` tokens of one of its parcels. Here it is trained to reproduce the model's
learned embeddings (mean squared error). The model itself is not changed.

The model's test sessions have no learned embedding and are not used. Its validation
sessions are held out and validate the encoder.

Writes to the run directory: ``session_encoder_metrics.json`` as it trains, then
``session_encoder.pt`` and ``session_encoder_config.json`` at the end. ``generate.py --test`` then rolls the model out on
its test sessions.

Example:

    python -m meg_mamba.distill --run runs/meg-mamba
"""

import argparse
import json
import random
import time
from pathlib import Path

import mamba_ssm
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import free_stretches, load_tokens, rollout_window
from .model import SessionEncoder, load_model
from .train import BETAS, GRAD_CLIP, LOG_EVERY, WEIGHT_DECAY, get_lr

VAL_EVERY = 500


class ReferenceDataset(Dataset):
    """One reference stretch per (session, parcel): ``ref_len`` tokens that touch no span
    in ``blocked`` (``{position in the list: (start, stop)}``), at a new random position
    at every access (``ref_random``) or at a fixed one. Sessions with no room for one are
    dropped."""

    def __init__(self, tokens, session_ids, ref_len, blocked=None, ref_random=True):
        self.tokens = tokens
        self.ref_len = ref_len
        self.ref_random = ref_random
        self.n_parcels = tokens[0].shape[1]
        blocked = blocked or {}
        self.sessions = []  # (position in the list, session index, free stretches)
        for i, t in enumerate(tokens):
            stretches = free_stretches(len(t), ref_len, [blocked[i]] if i in blocked else [])
            if stretches:
                self.sessions.append((i, session_ids[i], stretches))
        if len(self.sessions) < len(tokens):
            print(f"  dropped {len(tokens) - len(self.sessions)} of {len(tokens)} sessions: no room "
                  f"for a {ref_len}-token reference stretch")

    def __len__(self):
        return len(self.sessions) * self.n_parcels

    def __getitem__(self, idx):
        s, channel = divmod(idx, self.n_parcels)
        i, session_id, stretches = self.sessions[s]
        total = sum(n for _, n in stretches)
        k = int(torch.randint(total, (1,))) if self.ref_random else (idx * 2654435761 + 12345) % total
        for first, n in stretches:
            if k < n:
                break
            k -= n
        ref = self.tokens[i][first + k:first + k + self.ref_len, channel]
        return {"reference": torch.from_numpy(np.ascontiguousarray(ref)), "session_id": session_id}


def unexplained(encoder, batch, target, scale):
    """Mean squared error of the encoder's session embeddings against the learned ones,
    ``target`` (n_sessions, d_model), as a fraction of ``scale``."""
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        embedding = encoder(batch["reference"])
    return (embedding - target[batch["session_id"]]).pow(2).mean() / scale


@torch.no_grad()
def evaluate(encoder, loader, target, scale, device):
    encoder.eval()
    total, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        total += float(unexplained(encoder, batch, target, scale)) * len(batch["session_id"])
        n += len(batch["session_id"])
    encoder.train()
    return total / n


def main():
    p = argparse.ArgumentParser(description="Train the session encoder of a trained model.")
    p.add_argument("--run", required=True, help="run directory of train.py")
    p.add_argument("--checkpoint", default="latest.pt", help="checkpoint of the model in the run directory")
    p.add_argument("--data", default=None, help="directory of token files (default: the run's)")
    p.add_argument("--ref-len", type=int, default=15000,
                   help="tokens the session encoder reads (60 s at 250 Hz; a multiple of 8)")
    p.add_argument("--batch-size", type=int, default=256, help="(session, parcel) pairs per step")
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.ref_len % 8 != 0:
        raise SystemExit(f"--ref-len ({args.ref_len}) must be a multiple of 8 (Mamba-3 MIMO kernel).")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    run = Path(args.run)
    config = json.loads((run / "training_config.json").read_text())
    index = {name: i for i, name in enumerate(config["sessions"])}

    # Sessions the model trained on: its validation sessions validate, the rest train.
    trained = [name for name in config["sessions"] if name not in set(config["test"])]
    tokens = load_tokens(args.data or config["data"], trained)
    session_ids = [index[name] for name in trained]
    spans = {i: rollout_window(len(tokens[i]), config["window_len"], index[name])
             for i, name in enumerate(trained) if name in set(config["validation"])}
    spans = {i: span for i, span in spans.items() if span is not None}
    val_pos = sorted(spans)
    train_pos = [i for i in range(len(trained)) if i not in spans]

    def subset(positions, ref_random):
        return ReferenceDataset([tokens[i] for i in positions], [session_ids[i] for i in positions],
                                args.ref_len, blocked={k: spans[i] for k, i in enumerate(positions) if i in spans},
                                ref_random=ref_random)

    train_ds = subset(train_pos, ref_random=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(subset(val_pos, ref_random=False), batch_size=args.batch_size)
    train_ids = torch.tensor([s for _, s, _ in train_ds.sessions], device=device)
    print(f"Model: {run} ({args.checkpoint}) | train on {len(train_ds.sessions)} sessions, validate "
          f"on {len(val_pos)} | {len(config['test'])} test sessions | "
          f"{args.ref_len}-token reference stretches")

    # Targets: the model's learned session embeddings. The encoder's offset is their mean
    # over the training sessions, and ``scale`` their mean square about it.
    model = load_model(run / args.checkpoint, device)
    target = model.session_emb.weight.detach().float()  # (n_sessions, d_model)
    mean = target[train_ids].mean(dim=0)  # (d_model,)
    scale = (target[train_ids] - mean).pow(2).mean()
    print(f"Session embeddings: mean square {float(target[train_ids].pow(2).mean()):.4g}, of which "
          f"{float(mean.pow(2).mean()):.4g} is their mean and {float(scale):.4g} the rest | "
          f"channel embedding {float(model.channel_emb.weight.detach().pow(2).mean()):.4g}")

    encoder = SessionEncoder(
        vocab_size=model.vocab_size, d_model=model.d_model, warmup=model.loss_start,
        **{k: model.config[k] for k in ("d_state", "expand", "mimo_rank", "is_outproj_norm")})
    encoder.offset.copy_(mean)
    encoder = encoder.to(device).train()
    del model
    print(f"Session encoder: {sum(p.numel() for p in encoder.parameters()) / 1e6:.3f}M params")

    params = list(encoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=WEIGHT_DECAY, betas=BETAS)

    def batches():
        while True:
            yield from train_loader

    metrics, run_loss, t0 = [], 0.0, time.time()
    torch.cuda.reset_peak_memory_stats()
    for step, batch in zip(range(1, args.steps + 1), batches()):
        # Linear warmup, then a cosine to zero at the last step.
        lr = get_lr(step - 1, args.warmup_steps, args.lr, args.steps, args.steps - args.warmup_steps)
        for g in optimizer.param_groups:
            g["lr"] = lr
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        loss = unexplained(encoder, batch, target, scale)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        optimizer.step()
        run_loss += loss.item()

        if step % LOG_EVERY == 0:
            print(f"it{step}/{args.steps} unexplained {run_loss / LOG_EVERY:.4f} lr {lr:.2e} "
                  f"gnorm {float(gnorm):.2f} {(time.time() - t0) / step:.3f} s/step", flush=True)
            run_loss = 0.0
        if step % VAL_EVERY == 0 or step == args.steps:
            val = evaluate(encoder, val_loader, target, scale, device)
            print(f"== step {step}: validation unexplained {val:.4f} "
                  f"(peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB) ==", flush=True)
            metrics.append({"step": step, "train": loss.item(), "val": val})
            (run / "session_encoder_metrics.json").write_text(json.dumps(metrics, indent=2))

    record = {"encoder": encoder.config, **vars(args), "mamba_ssm": mamba_ssm.__version__}
    tmp = run / "session_encoder.pt.tmp"
    torch.save(encoder.state_dict(), tmp)
    tmp.replace(run / "session_encoder.pt")
    (run / "session_encoder_config.json").write_text(json.dumps(record, indent=2))
    print(f"Done — {run / 'session_encoder.pt'}")


if __name__ == "__main__":
    main()
