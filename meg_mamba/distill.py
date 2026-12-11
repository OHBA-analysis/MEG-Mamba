"""Distil a lookup session embedding into a session encoder.

The teacher is a trained run with the lookup session embedding. The student has the
session-encoder embedding and the teacher's predictor: its token embedding, Mamba-3 stack
and head are copied from the teacher and frozen.

The teacher's session term of a session and parcel,
``sess_emb_mlp([session vector, parcel vector])``, is split in two: its mean over
sessions, which is added to the student's channel embedding, and the remainder, which the
student's session encoder and session MLP are trained to give from ``--ref-len`` tokens of
the same session and parcel (mean squared error).

Sessions the teacher never trained on (``unseen_sessions``) have no target and are not
used. With ``--val window`` the teacher's window sessions are held out of the
distillation and are its validation set; with ``--val none`` they are trained on, outside
their rollout windows.

Writes to ``$MEG_MAMBA_PROJECT/runs/<model>/<run>/``: ``model_config.json``,
``training_config.json``, ``metrics.json`` and ``distilled.pt``. ``training_config.json``
carries the teacher's split, so ``generate.py`` rolls the student out on the teacher's
window sessions, or on its unseen sessions with ``--unseen``.

Example:

    python -m meg_mamba.distill --teacher mulaw-lookup --teacher-checkpoint snapshot_e2.pt \\
        --run mulaw-lookup-enc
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

from . import models
from .data import _preload_token_store, free_stretches, load_inputs, rollout_window
from .models import load_model
from .paths import run_dir
from .train import get_lr
from .utils import git_info


class ReferenceDataset(Dataset):
    """One reference stretch per (session, parcel): ``ref_len`` tokens that touch no span
    in ``blocked`` (``{entry position: (start, stop)}``), at a new random position at every
    access (``ref_random``) or at a fixed one. Sessions with no room for one are dropped."""

    def __init__(self, entries, token_store, ref_len, blocked=None, ref_random=True):
        self.token_store = token_store
        self.ref_len = ref_len
        self.ref_random = ref_random
        self.n_parcels = token_store[0].shape[1]
        blocked = blocked or {}
        self.sessions = []  # (entry position, session index, free stretches)
        for i, e in enumerate(entries):
            stretches = free_stretches(int(e["n_samples"]), ref_len, [blocked[i]] if i in blocked else [])
            if stretches:
                self.sessions.append((i, int(e["index"]), stretches))
        if len(self.sessions) < len(entries):
            print(f"  dropped {len(entries) - len(self.sessions)} of {len(entries)} sessions: no room "
                  f"for a {ref_len}-token reference stretch")

    def __len__(self):
        return len(self.sessions) * self.n_parcels

    def __getitem__(self, idx):
        s, channel = divmod(idx, self.n_parcels)
        entry_idx, session_id, stretches = self.sessions[s]
        total = sum(n for _, n in stretches)
        k = int(torch.randint(total, (1,))) if self.ref_random else (idx * 2654435761 + 12345) % total
        for first, n in stretches:
            if k < n:
                break
            k -= n
        ref = self.token_store[entry_idx][first + k:first + k + self.ref_len, channel]
        return {"session_ref": torch.from_numpy(np.ascontiguousarray(ref)),
                "channel_id": channel, "session_id": session_id}


def teacher_terms(teacher):
    """The teacher's session term for every (session, parcel): (n_sessions, n_parcels, d_model)."""
    table, parcel = teacher.session_table.weight, teacher.session_parcel_emb.weight
    with torch.no_grad():
        return torch.stack([
            teacher.sess_emb_mlp(torch.cat([row.expand(len(parcel), -1), parcel], dim=-1))
            for row in table])


def build_student(teacher, config, parcel_mean, enc_d_model, enc_n_layers, enc_headdim):
    """A session-encoder model with the teacher's predictor, frozen, and ``parcel_mean``
    (n_parcels, d_model) added to its channel embedding. Returns ``(model, model kwargs)``."""
    kwargs = {k: v for k, v in config.items()
              if k not in ("model", "n_sessions", "sess_emb_dim", "sess_table_init_std", "session_film")}
    kwargs.update(session_embedding="encoder", enc_d_model=enc_d_model, enc_n_layers=enc_n_layers,
                  enc_headdim=enc_headdim)
    student = type(teacher)(**kwargs)
    own = ("session_encoder.", "sess_emb_mlp.")
    state = {k: v for k, v in teacher.state_dict().items()
             if not k.startswith(("session_table.", "session_parcel_emb.", "sess_emb_mlp."))}
    missing, unexpected = student.load_state_dict(state, strict=False)
    assert not unexpected and all(k.startswith(own) for k in missing), (missing, unexpected)
    with torch.no_grad():
        student.channel_emb.weight += parcel_mean.to(student.channel_emb.weight)
    for name, p in student.named_parameters():
        p.requires_grad_(name.startswith(own))
    return student, kwargs


def unexplained(student, batch, target, scale, amp_dtype):
    """Mean squared error of the student's session term against ``target`` (n_sessions,
    n_parcels, d_model), as a fraction of ``scale``."""
    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        term = student.session_term(student.session_encoder(batch["session_ref"]))
    return (term.float() - target[batch["session_id"], batch["channel_id"]]).pow(2).mean() / scale


@torch.no_grad()
def evaluate(student, loader, target, scale, device, amp_dtype):
    student.eval()
    total, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        total += float(unexplained(student, batch, target, scale, amp_dtype)) * len(batch["channel_id"])
        n += len(batch["channel_id"])
    student.train()
    return total / n


def parse_args():
    p = argparse.ArgumentParser(description="Distil a lookup session embedding into a session encoder.")
    p.add_argument("--model", default="meg-mamba", choices=sorted(models.MODELS))
    p.add_argument("--teacher", required=True,
                   help="run with the lookup session embedding, under $MEG_MAMBA_PROJECT/runs/<model> (or a path)")
    p.add_argument("--teacher-checkpoint", default="snapshot_e3.pt")
    p.add_argument("--run", required=True, help="run name of the student (or a path)")
    p.add_argument("--enc-d-model", type=int, default=64, help="width of the session encoder")
    p.add_argument("--enc-n-layers", type=int, default=1, help="layers of the session encoder")
    p.add_argument("--enc-headdim", type=int, default=32, help="head size of the session encoder")
    p.add_argument("--ref-len", type=int, default=15000,  # 60 s @ 250 Hz
                   help="tokens of a reference stretch (a multiple of 8)")
    p.add_argument("--val", choices=["window", "none"], default="window",
                   help="window: the teacher's window sessions are held out of the distillation "
                        "and validate it; none: every session the teacher trained on is used")
    p.add_argument("--batch-size", type=int, default=256, help="(session, parcel) pairs per step")
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-amp", action="store_true", help="Disable bf16 autocast.")
    return p.parse_args()


def main():
    args = parse_args()
    if args.ref_len % 8 != 0:
        raise SystemExit(f"--ref-len ({args.ref_len}) must be a multiple of 8 (Mamba-3 MIMO kernel).")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    amp_dtype = None if args.no_amp else torch.bfloat16

    teacher_dir = run_dir(args.model, args.teacher)
    teacher_config = json.loads((teacher_dir / "training_config.json").read_text())
    model_config = json.loads((teacher_dir / "model_config.json").read_text())
    if model_config.get("session_embedding") != "lookup" or model_config.get("session_film"):
        raise SystemExit(f"{teacher_dir.name}: the teacher must have the lookup session embedding, "
                         f"without --session-film.")
    in_dir = Path(teacher_config["inputs_dir"])
    manifest, holdout_sessions, _ = load_inputs(in_dir)
    unseen = {int(s) for s in teacher_config.get("unseen_sessions", [])}
    window_sessions = {int(s) for s in teacher_config.get("window_sessions") or holdout_sessions}
    window_len, window_seed = teacher_config["holdout_window_len"], teacher_config["holdout_window_seed"]

    # Sessions: those the teacher trained on, split into the distillation's own train and validation.
    entries = [e for e in manifest["entries"] if int(e["index"]) not in unseen]
    store = _preload_token_store(entries)
    spans = {i: rollout_window(int(e["n_samples"]), window_len, int(e["index"]), window_seed)
             for i, e in enumerate(entries) if int(e["index"]) in window_sessions}
    spans = {i: span for i, span in spans.items() if span is not None}
    val_pos = sorted(spans) if args.val == "window" else []
    train_pos = [i for i in range(len(entries)) if i not in set(val_pos)]

    def subset(positions, ref_random):
        return ReferenceDataset([entries[i] for i in positions], [store[i] for i in positions], args.ref_len,
                                blocked={k: spans[i] for k, i in enumerate(positions) if i in spans},
                                ref_random=ref_random)

    train_ds = subset(train_pos, ref_random=True)
    workers = dict(num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **workers)
    val_loader = None
    if val_pos:
        val_loader = DataLoader(subset(val_pos, ref_random=False), batch_size=args.batch_size, **workers)
    train_ids = torch.tensor([s for _, s, _ in train_ds.sessions], device=device)
    print(f"Teacher: {teacher_dir.name} ({args.teacher_checkpoint}) | distil on {len(train_ds.sessions)} "
          f"sessions, validate on {len(val_pos)} | {len(unseen)} sessions unseen | "
          f"{args.ref_len}-token reference stretches")

    # Targets: the teacher's session terms, minus their mean over the distillation's sessions.
    teacher = load_model(teacher_dir / args.teacher_checkpoint, device)
    term = teacher_terms(teacher).float()  # (n_sessions, C, d_model)
    parcel_mean = term[train_ids].mean(dim=0)  # (C, d_model)
    target = term - parcel_mean
    scale = target[train_ids].pow(2).mean()
    print(f"Session term: mean square {float(term[train_ids].pow(2).mean()):.4g}, of which "
          f"{float(parcel_mean.pow(2).mean()):.4g} is the mean over sessions and {float(scale):.4g} the "
          f"rest (the target) | channel embedding {float(teacher.channel_emb.weight.detach().pow(2).mean()):.4g}")

    student, model_kwargs = build_student(teacher, model_config, parcel_mean, args.enc_d_model,
                                          args.enc_n_layers, args.enc_headdim)
    student = student.to(device).train()
    del teacher
    trainable = [p for p in student.parameters() if p.requires_grad]
    print(f"Student: {sum(p.numel() for p in student.parameters()) / 1e6:.2f}M params, "
          f"{sum(p.numel() for p in trainable) / 1e6:.3f}M trained (session encoder and session MLP)")

    out = run_dir(args.model, args.run)
    out.mkdir(parents=True, exist_ok=True)
    (out / "model_config.json").write_text(json.dumps({"model": args.model, **model_kwargs}, indent=2))
    record = {**vars(args), "inputs": teacher_config.get("inputs"), "inputs_dir": str(in_dir),
              "seq_len": teacher_config.get("seq_len"), "holdout": teacher_config.get("holdout"),
              "holdout_window_len": window_len, "holdout_window_seed": window_seed,
              "window_sessions": sorted(window_sessions), "unseen_sessions": sorted(unseen),
              "teacher_dir": str(teacher_dir), "teacher_git": teacher_config.get("git"),
              "git": git_info(), "mamba_ssm": mamba_ssm.__version__}
    (out / "training_config.json").write_text(json.dumps(record, indent=2))

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    def batches():
        while True:
            yield from train_loader

    metrics, run_loss, t0 = [], 0.0, time.time()
    torch.cuda.reset_peak_memory_stats()
    for step, batch in zip(range(1, args.steps + 1), batches()):
        lr = get_lr(step - 1, args.warmup_steps, args.lr, "cosine", args.steps)
        for g in optimizer.param_groups:
            g["lr"] = lr
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        loss = unexplained(student, batch, target, scale, amp_dtype)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
        optimizer.step()
        run_loss += loss.item()

        if step % args.log_every == 0:
            print(f"it{step}/{args.steps} unexplained {run_loss / args.log_every:.4f} lr {lr:.2e} "
                  f"gnorm {float(gnorm):.2f} {(time.time() - t0) / step:.3f} s/step", flush=True)
            run_loss = 0.0
        if step % args.val_every == 0 or step == args.steps:
            row = {"step": step, "train": loss.item()}
            if val_loader is not None:
                row["val"] = evaluate(student, val_loader, target, scale, device, amp_dtype)
                print(f"== step {step}: validation unexplained {row['val']:.4f} "
                      f"(peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB) ==", flush=True)
            metrics.append(row)
            (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    tmp = out / "distilled.pt.tmp"
    torch.save({"model": student.state_dict(), "step": args.steps}, tmp)
    tmp.replace(out / "distilled.pt")
    print(f"Done — {out / 'distilled.pt'}")


if __name__ == "__main__":
    main()
