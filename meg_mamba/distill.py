"""Distil the trained session embedding into a session encoder.

The teacher is a trained run (``train.py``), which has one learned vector per session.
The student has a session encoder instead and the teacher's predictor: its token
embedding, Mamba-3 stack and head are copied from the teacher and frozen.

The teacher's session vectors are split in two: their mean over sessions, which is added
to the student's channel embedding, and the remainder, which the student's session
encoder and its linear layer are trained to give from ``--ref-len`` tokens of one parcel
of the same session (mean squared error).

The teacher's unseen sessions have no vector and are not used. Its window sessions are
held out of the distillation and validate it.

Writes to ``--out``: ``model_config.json``, ``training_config.json`` (with the teacher's
sessions and split, so ``generate.py`` rolls the student out on the teacher's window
sessions, or on its unseen sessions with ``--unseen``), ``metrics.json`` and
``distilled.pt``.

Example:

    python -m meg_mamba.distill --teacher runs/meg-mamba --out runs/meg-mamba-encoder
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
from .model import MEGMamba, load_model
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
        return {"session_ref": torch.from_numpy(np.ascontiguousarray(ref)),
                "channel_id": channel, "session_id": session_id}


def build_student(teacher, mean):
    """A session-encoder model with the teacher's predictor, frozen, and ``mean``
    (d_model,) added to its channel embedding."""
    config = {k: v for k, v in teacher.config.items() if k != "n_sessions"}
    student = MEGMamba(**{**config, "session_embedding": "encoder"})
    own = ("session_encoder.", "session_proj.")
    state = {k: v for k, v in teacher.state_dict().items() if not k.startswith("session_emb.")}
    missing, unexpected = student.load_state_dict(state, strict=False)
    assert not unexpected and all(k.startswith(own) for k in missing), (missing, unexpected)
    with torch.no_grad():
        student.channel_emb.weight += mean.to(student.channel_emb.weight)
    for name, p in student.named_parameters():
        p.requires_grad_(name.startswith(own))
    return student


def unexplained(student, batch, target, scale):
    """Mean squared error of the student's session embedding against ``target``
    (n_sessions, d_model), as a fraction of ``scale``."""
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        term = student.session_term(student.session_encoder(batch["session_ref"]))
    return (term.float() - target[batch["session_id"]]).pow(2).mean() / scale


@torch.no_grad()
def evaluate(student, loader, target, scale, device):
    student.eval()
    total, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        total += float(unexplained(student, batch, target, scale)) * len(batch["channel_id"])
        n += len(batch["channel_id"])
    student.train()
    return total / n


def main():
    p = argparse.ArgumentParser(description="Distil the trained session embedding into a session encoder.")
    p.add_argument("--teacher", required=True, help="run directory of train.py")
    p.add_argument("--teacher-checkpoint", default="latest.pt")
    p.add_argument("--out", required=True, help="run directory to write to")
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

    teacher_dir = Path(args.teacher)
    config = json.loads((teacher_dir / "training_config.json").read_text())
    index = {name: i for i, name in enumerate(config["sessions"])}

    # Sessions the teacher trained on: its window sessions validate, the rest train.
    trained = [name for name in config["sessions"] if name not in set(config["unseen"])]
    tokens = load_tokens(config["data"], trained)
    session_ids = [index[name] for name in trained]
    spans = {i: rollout_window(len(tokens[i]), config["window_len"], index[name])
             for i, name in enumerate(trained) if name in set(config["window"])}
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
    print(f"Teacher: {teacher_dir} ({args.teacher_checkpoint}) | distil on {len(train_ds.sessions)} "
          f"sessions, validate on {len(val_pos)} | {len(config['unseen'])} sessions unseen | "
          f"{args.ref_len}-token reference stretches")

    # Targets: the teacher's session vectors, minus their mean over the distillation's sessions.
    teacher = load_model(teacher_dir / args.teacher_checkpoint, device)
    vectors = teacher.session_emb.weight.detach().float()  # (n_sessions, d_model)
    mean = vectors[train_ids].mean(dim=0)  # (d_model,)
    target = vectors - mean
    scale = target[train_ids].pow(2).mean()
    print(f"Session vectors: mean square {float(vectors[train_ids].pow(2).mean()):.4g}, of which "
          f"{float(mean.pow(2).mean()):.4g} is the mean over sessions and {float(scale):.4g} the "
          f"rest (the target) | channel embedding {float(teacher.channel_emb.weight.detach().pow(2).mean()):.4g}")

    student = build_student(teacher, mean).to(device).train()
    del teacher
    trainable = [p for p in student.parameters() if p.requires_grad]
    print(f"Student: {sum(p.numel() for p in student.parameters()) / 1e6:.2f}M params, "
          f"{sum(p.numel() for p in trainable) / 1e6:.3f}M trained (session encoder and its linear layer)")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "model_config.json").write_text(json.dumps(student.config, indent=2))
    record = {**vars(args), **{k: config[k] for k in ("data", "sessions", "unseen", "window", "window_len")},
              "mamba_ssm": mamba_ssm.__version__}
    (out / "training_config.json").write_text(json.dumps(record, indent=2))

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=WEIGHT_DECAY, betas=BETAS)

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
        loss = unexplained(student, batch, target, scale)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
        optimizer.step()
        run_loss += loss.item()

        if step % LOG_EVERY == 0:
            print(f"it{step}/{args.steps} unexplained {run_loss / LOG_EVERY:.4f} lr {lr:.2e} "
                  f"gnorm {float(gnorm):.2f} {(time.time() - t0) / step:.3f} s/step", flush=True)
            run_loss = 0.0
        if step % VAL_EVERY == 0 or step == args.steps:
            val = evaluate(student, val_loader, target, scale, device)
            print(f"== step {step}: validation unexplained {val:.4f} "
                  f"(peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB) ==", flush=True)
            metrics.append({"step": step, "train": loss.item(), "val": val})
            (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    tmp = out / "distilled.pt.tmp"
    torch.save({"model": student.state_dict(), "step": args.steps}, tmp)
    tmp.replace(out / "distilled.pt")
    print(f"Done — {out / 'distilled.pt'}")


if __name__ == "__main__":
    main()
