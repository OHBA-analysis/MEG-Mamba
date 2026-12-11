"""Train a model.

Training loop with bf16 AMP, linear warmup then a constant, cosine or WSD LR, best/latest
checkpointing, periodic snapshots, and resume. One GPU with ``python -m meg_mamba.train``;
several GPUs on one node with ``torchrun --nproc_per_node=N -m meg_mamba.train`` (data
parallel; ``--batch-size`` is the global batch, split evenly between the GPUs).

Writes to ``$MEG_MAMBA_PROJECT/runs/<model>/<run>/``: ``model_config.json``,
``training_config.json`` (every argument, the inputs used and the repo
branch/commit), ``launches.jsonl`` (commit of every launch/resume), ``metrics.json`` (one row per epoch), ``latest.pt``,
``best_model.pt`` and ``snapshot_e<N>.pt``. Rerun the same command to resume.

Example (the released MEG-Mamba recipe is the default):

    python -m meg_mamba.train --model meg-mamba --inputs v1-camcan-rest --run v1-rest
"""

import argparse
import builtins
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import mamba_ssm
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler

torch.multiprocessing.set_sharing_strategy("file_system")

from . import models
from .data import create_dataloaders, load_inputs
from .paths import inputs_dir, run_dir
from .utils import git_info


def get_lr(step, warmup_steps, max_lr, schedule="constant", total_steps=None, min_lr=0.0, decay_steps=0):
    """Learning rate at ``step``.

    Linear warmup over ``warmup_steps`` to ``max_lr``, then:

    - ``"constant"``: ``max_lr``;
    - ``"cosine"``: cosine decay from ``max_lr`` to ``min_lr`` at ``total_steps``;
    - ``"wsd"`` (warmup-stable-decay): ``max_lr`` until ``total_steps - decay_steps``, then a
      cosine decay to ``min_lr`` at ``total_steps``.

    Held at ``min_lr`` after ``total_steps``.
    """
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if schedule == "constant":
        return max_lr
    start = warmup_steps if schedule == "cosine" else max(warmup_steps, total_steps - decay_steps)
    if step < start:
        return max_lr
    progress = min(1.0, (step - start) / max(1, total_steps - start))
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


class BatchLoss(torch.nn.Module):
    """Runs ``model.batch_loss`` as the forward pass, so DistributedDataParallel can wrap it."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch):
        return self.model.batch_loss(batch)


def batch_stream(loader, first_pass=0):
    """Shuffled passes over ``loader``, back to back, starting at pass ``first_pass``."""
    n = first_pass
    while True:
        if isinstance(loader.sampler, DistributedSampler):
            loader.sampler.set_epoch(n)
        yield from loader
        n += 1


def save_checkpoint(path, model, optimizer, epoch, global_step, best_val):
    """Write a training checkpoint to ``path`` via a temporary file, so an interrupted save
    leaves the previous checkpoint intact."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_val": best_val,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state() if torch.cuda.is_available() else None
            ),
        },
        tmp,
    )
    tmp.replace(path)


@torch.no_grad()
def evaluate(model, val_loader, device, amp_dtype, max_batches=0, distributed=False):
    model.eval()
    # Weight each batch's mean by its row count so the final partial batch
    # (val_loader has no drop_last) doesn't get over-weighted. Every sequence is
    # the same length, so row-weighting recovers the exact token-level mean.
    tot_ce, tot_top1, tot_ent, tot_conf, n = 0.0, 0.0, 0.0, 0.0, 0
    for i, batch in enumerate(val_loader):
        if max_batches and i >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            _, m = model.batch_loss(batch)
        nb = batch["input_seq"].shape[0]
        tot_ce += m["ce"] * nb
        tot_top1 += m["top1_acc"] * nb
        tot_ent += m["entropy"] * nb
        tot_conf += m["top1_prob"] * nb
        n += nb
    if distributed:
        sums = torch.tensor([tot_ce, tot_top1, tot_ent, tot_conf, n], dtype=torch.float64, device=device)
        dist.all_reduce(sums)
        tot_ce, tot_top1, tot_ent, tot_conf, n = sums.tolist()
    model.train()
    return {
        "val_ce": tot_ce / max(1, n),
        "val_top1": tot_top1 / max(1, n),
        "val_entropy": tot_ent / max(1, n),
        "val_top1_prob": tot_conf / max(1, n),
    }


def parse_args():
    # torchrun is given "-m meg_mamba.train -- <args>" (its own parser would otherwise
    # take --run as an abbreviation of --run-path); drop the separator it passes on.
    if sys.argv[1:2] == ["--"]:
        del sys.argv[1]
    # The model's own arguments depend on --model, so parse that first.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--model", default="meg-mamba", choices=sorted(models.MODELS))
    model_name = pre.parse_known_args()[0].model
    spec = models.get(model_name)

    p = argparse.ArgumentParser(description="Train a model.", parents=[pre])
    p.add_argument("--inputs", required=True,
                   help="inputs directory name under $MEG_MAMBA_PROJECT/inputs (or a path), built by prepare.py")
    p.add_argument("--run", required=True,
                   help="run name; outputs go to $MEG_MAMBA_PROJECT/runs/<model>/<run> (or a path)")
    p.add_argument("--seq-len", type=int, default=1000)  # 4 s @ 250 Hz
    p.add_argument("--holdout", choices=["sessions", "windows", "sessions+windows"], default="sessions",
                   help="validation set: the held-out sessions, never trained on; or only each "
                        "held-out session's rollout window (the rest of it is trained on). "
                        "sessions+windows: "
                        "the held-out sessions are never trained on or validated (unseen), and "
                        "--n-window-sessions other sessions each lose their rollout window, "
                        "which is the validation set and what generate.py rolls out")
    p.add_argument("--n-window-sessions", type=int, default=62,
                   help="--holdout sessions+windows: sessions whose rollout window is held out, drawn from "
                        "the sessions not held out with --holdout-window-seed")
    p.add_argument("--holdout-window-len", type=int, default=16000,
                   help="--holdout windows: tokens per held-out window (generate.py's "
                        "--n-context + --n-generate)")
    p.add_argument("--holdout-window-seed", type=int, default=0,
                   help="--holdout windows: generate.py's --seed, which places the windows")

    p.add_argument("--ref-len", type=int, default=15000,
                   help="--session-embedding encoder: tokens of the reference stretch the session "
                        "encoder reads for each example (60 s @ 250 Hz)")

    spec.add_args(p)

    # Optimizer
    p.add_argument("--batch-size", type=int, default=512,
                   help="channel-sequences per step (the global batch, split evenly between the GPUs)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--warmup-steps", type=int, default=None,
                   help="Override warmup length in steps (else warmup_epochs * steps_per_epoch).")
    p.add_argument("--schedule", default="constant", choices=["constant", "cosine", "wsd"],
                   help="LR after warmup: constant; cosine decay to --min-lr at the end of --epochs; "
                        "or wsd, constant then a cosine decay to --min-lr over the last --decay-epochs "
                        "(the end is set by --epochs, so keep it fixed on resume).")
    p.add_argument("--decay-epochs", type=float, default=1.0,
                   help="wsd: length of the final decay, in epochs (of --max-steps-per-epoch steps if set)")
    p.add_argument("--min-lr", type=float, default=0.0, help="final LR of the cosine / wsd decay")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--no-amp", action="store_true", help="Disable bf16 autocast (train in fp32).")

    # IO
    p.add_argument("--snapshot-every", type=int, default=1)
    p.add_argument("--checkpoint-every", type=int, default=500,
                   help="Steps between mid-epoch rolling saves to latest.pt "
                        "(crash safety; 0 disables). Overwrites one file, so it "
                        "costs no extra disk. On resume the in-progress epoch "
                        "re-runs from its start with the saved (warmed) weights.")
    p.add_argument("--no-resume", action="store_true",
                   help="start from scratch even if <run>/latest.pt exists")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--num-workers", type=int, default=0,
                   help="DataLoader worker processes assembling batches (0 = main process)")
    p.add_argument("--max-steps-per-epoch", type=int, default=0,
                   help="fixed-length epochs of this many steps (0 = one full pass per epoch). Epochs "
                        "are then consecutive chunks of back-to-back shuffled passes, so e.g. 8 "
                        "epochs of a quarter pass cover the data twice")
    p.add_argument("--max-val-batches", type=int, default=0,
                   help="evaluate on at most this many held-out batches per GPU (0 = all)")
    p.add_argument("--seed", type=int, default=42,
                   help="RNG seed (Python/NumPy/torch+CUDA) for reproducible data "
                        "order + weight init. NB: the Mamba-3 GPU kernels are not "
                        "bitwise-deterministic, so runs are closely but not "
                        "bit-identically reproducible.")
    p.set_defaults(**spec.TRAIN_DEFAULTS)
    return p.parse_args(), spec


def main():
    args, spec = parse_args()

    # Reproducibility: seed Python / NumPy / torch (+ CUDA) before any RNG use
    # (weight init, DataLoader shuffle). Bit-identical reproduction isn't possible
    # — the Mamba-3 TileLang kernels are nondeterministic on GPU — but this fixes
    # the data order and weight init so runs are closely reproducible.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Data parallel under torchrun: one process per GPU. Only rank 0 prints and writes files.
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    distributed = world_size > 1
    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
        device = torch.device("cuda", local_rank)
        if rank:
            builtins.print = lambda *a, **k: None
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    main_process = rank == 0
    amp_dtype = None if args.no_amp else torch.bfloat16
    out = run_dir(args.model, args.run)
    if main_process:
        out.mkdir(parents=True, exist_ok=True)

    # Mamba-3 MIMO kernel requires seq_len divisible by chunk_size (8).
    if args.seq_len % 8 != 0:
        raise SystemExit(
            f"--seq-len ({args.seq_len}) must be a multiple of 8 for the "
            f"Mamba-3 MIMO kernel (chunk_size=8)."
        )
    session_embedding = getattr(args, "session_embedding", "features")
    ref_len = args.ref_len if session_embedding == "encoder" else 0
    if ref_len % 8 != 0:
        raise SystemExit(f"--ref-len ({ref_len}) must be a multiple of 8 (Mamba-3 MIMO kernel).")

    # Data: train on the non-held-out sessions (full time); the held-out
    # sessions are the validation set (zero-shot, via feature conditioning).
    # Inputs: manifest, frozen held-out sessions, session-feature table.
    # Data dims come from the manifest so the model always matches the tokens.
    in_dir = inputs_dir(args.inputs)
    manifest, holdout_sessions, features_path = load_inputs(in_dir)
    n_parcels = manifest["n_parcels"]
    vocab_size = int(manifest["vocab_size"])

    n_sessions = max(int(e["index"]) for e in manifest["entries"]) + 1
    if session_embedding == "lookup" and args.holdout == "sessions":
        raise SystemExit("--session-embedding lookup needs --holdout windows or sessions+windows: a "
                         "validation session's vector would never be trained.")
    unseen_sessions = []
    if args.holdout == "sessions+windows":
        unseen_sessions = sorted(int(s) for s in holdout_sessions)
        rest = sorted({int(e["index"]) for e in manifest["entries"]} - set(unseen_sessions))
        if args.n_window_sessions > len(rest):
            raise SystemExit(f"--n-window-sessions {args.n_window_sessions} > {len(rest)} sessions")
        rng = np.random.RandomState(args.holdout_window_seed)
        holdout_sessions = sorted(int(s) for s in rng.choice(rest, args.n_window_sessions, replace=False))
        args.window_sessions = holdout_sessions
        args.unseen_sessions = unseen_sessions

    if session_embedding != "features":
        cond_table, sess_emb_feat_dim = None, 0
        print(f"Inputs: {in_dir} | session embedding: {session_embedding} ({n_sessions} sessions"
              + (f", {ref_len}-token reference stretches)" if ref_len else ")"))
    else:
        # Embedding-MLP feature table (per session, parcel) — zero-shot to held-out sessions.
        cond_table = torch.tensor(np.load(features_path)["feat"], dtype=torch.float32)  # (n_sess, n_parcels, F)
        sess_emb_feat_dim = int(cond_table.shape[-1])
        print(f"Inputs: {in_dir} | features table {tuple(cond_table.shape)}")

    train_loader, val_loader = create_dataloaders(
        manifest, holdout_sessions,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        num_workers=args.num_workers,
        rank=rank,
        world_size=world_size,
        seed=args.seed,
        holdout_window=((args.holdout_window_len, args.holdout_window_seed)
                        if args.holdout in ("windows", "sessions+windows") else None),
        ref_len=ref_len,
        unseen_sessions=unseen_sessions,
    )

    # Model
    model_kwargs = spec.model_kwargs(args, n_parcels, vocab_size, sess_emb_feat_dim, n_sessions)
    model = spec.MODEL_CLASS(**model_kwargs).to(device)
    if cond_table is not None:
        model.set_session_features(cond_table)
    step_loss = BatchLoss(model)
    if distributed:
        # Every process installs the same session-feature table, so buffers aren't re-broadcast each step.
        step_loss = DistributedDataParallel(step_loss, device_ids=[device.index], broadcast_buffers=False)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model}: {n_params/1e6:.2f}M params, {len(holdout_sessions)} sessions "
          f"held out ({args.holdout}; validation)"
          + (f", {len(unseen_sessions)} sessions unseen" if unseen_sessions else "")
          + f", sess_emb_feat_dim={sess_emb_feat_dim}, {world_size} GPU(s)")

    if main_process:
        (out / "model_config.json").write_text(json.dumps({"model": args.model, **model_kwargs}, indent=2))
        record = {**vars(args), "inputs_dir": str(in_dir), "n_parameters": n_params,
                  "world_size": world_size, "git": git_info(), "mamba_ssm": mamba_ssm.__version__}
        (out / "training_config.json").write_text(json.dumps(record, indent=2))
        with open(out / "launches.jsonl", "a") as f:  # one line per launch/resume
            f.write(json.dumps({"epochs": args.epochs, "world_size": world_size, **record["git"]}) + "\n")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )

    steps_per_epoch = len(train_loader)
    if args.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, args.max_steps_per_epoch)
    warmup_steps = args.warmup_steps if args.warmup_steps is not None else args.warmup_epochs * steps_per_epoch

    # Resume
    start_epoch, global_step, best_val = 0, 0, float("inf")
    metrics_log = []
    latest_path = out / "latest.pt"
    if not args.no_resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"]      # epochs completed so far (1-indexed)
        global_step = ckpt["global_step"]
        best_val = ckpt["best_val"]
        torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if ckpt.get("cuda_rng_state") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"].cpu())
        if (out / "metrics.json").exists():
            metrics_log = json.loads((out / "metrics.json").read_text())
            # Keep only completed-epoch rows. If a crash landed between the
            # metrics.json write and the end-of-epoch checkpoint, metrics_log can
            # hold a row for the epoch we're about to re-run; drop it so that
            # epoch isn't logged twice.
            metrics_log = metrics_log[:start_epoch]
        print(f"Resuming at epoch {start_epoch + 1} (global_step {global_step})")

    total_steps = args.epochs * steps_per_epoch
    decay_steps = round(args.decay_epochs * steps_per_epoch) if args.schedule == "wsd" else 0
    sched = {"constant": "constant",
             "cosine": f"cosine to {args.min_lr} at step {total_steps}",
             "wsd": f"constant, then cosine to {args.min_lr} from step {total_steps - decay_steps} "
                    f"to {total_steps}"}[args.schedule]
    print(f"{steps_per_epoch} steps/epoch, {warmup_steps} warmup steps, LR {args.lr} (warmup → {sched})")

    stream = None
    if args.max_steps_per_epoch:
        # On resume, start a fresh shuffled pass after the passes already used.
        stream = batch_stream(train_loader, first_pass=start_epoch * steps_per_epoch // len(train_loader))

    model.train()
    for epoch in range(start_epoch + 1, args.epochs + 1):   # epochs are 1-indexed (1..N)
        t0 = time.time()
        if distributed and stream is None:
            train_loader.sampler.set_epoch(epoch)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        run_ce, run_top1, gnorm_sum, gnorm_max = 0.0, 0.0, 0.0, 0.0
        t_log = time.time()
        lr = args.lr
        batches = train_loader if stream is None else (next(stream) for _ in range(steps_per_epoch))
        for it, batch in enumerate(batches):
            if it >= steps_per_epoch:
                break
            lr = get_lr(global_step, warmup_steps, args.lr, args.schedule, total_steps, args.min_lr, decay_steps)
            for g in optimizer.param_groups:
                g["lr"] = lr

            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                loss, m = step_loss(batch)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            global_step += 1
            run_ce += m["ce"]
            run_top1 += m["top1_acc"]
            g = float(gnorm)
            gnorm_sum += g
            gnorm_max = max(gnorm_max, g)

            # Mid-epoch crash-safety: overwrite latest.pt every N steps. Store
            # `epoch - 1` as epochs-completed so --resume re-runs this still
            # in-progress epoch from its start with the warmed weights (the
            # DataLoader can't resume mid-epoch); global_step is preserved so
            # the LR-warmup schedule continues seamlessly.
            if main_process and args.checkpoint_every and global_step % args.checkpoint_every == 0:
                save_checkpoint(latest_path, model, optimizer, epoch - 1, global_step, best_val)

            if it % args.log_every == 0:
                now = time.time()
                s_step = (now - t_log) / (args.log_every if it else 1)
                t_log = now
                print(f"e{epoch} it{it}/{steps_per_epoch} "
                      f"ce {m['ce']:.4f} top1 {m['top1_acc']:.3f} "
                      f"lr {lr:.2e} gnorm {float(gnorm):.2f} {s_step:.3f} s/step")

        t_train = time.time() - t0
        peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        # Validation = the held-out SESSIONS (unseen session × unseen time).
        val = evaluate(model, val_loader, device, amp_dtype, args.max_val_batches, distributed)
        if distributed:
            sums = torch.tensor([run_ce, run_top1], dtype=torch.float64, device=device)
            dist.all_reduce(sums)
            run_ce, run_top1 = (sums / world_size).tolist()
        train_ce = run_ce / max(1, steps_per_epoch)
        train_top1 = run_top1 / max(1, steps_per_epoch)
        gnorm_mean = gnorm_sum / max(1, steps_per_epoch)
        dt = time.time() - t0
        print(f"== epoch {epoch}: train_ce {train_ce:.4f} train_top1 {train_top1:.3f} "
              f"heldout_ce {val['val_ce']:.4f} heldout_top1 {val['val_top1']:.3f} "
              f"heldout_ent {val['val_entropy']:.3f} gnorm~{gnorm_mean:.2f} "
              f"({dt:.0f}s, {t_train / max(1, steps_per_epoch):.3f} s/step, peak {peak_gb:.1f} GB) ==")
        metrics_log.append({
            "epoch": epoch,
            # train (mean over the epoch)
            "train_ce": train_ce,
            "train_top1": train_top1,
            "train_ppl": float(np.exp(train_ce)),
            "grad_norm_mean": gnorm_mean,
            "grad_norm_max": gnorm_max,
            "lr": lr,
            # held-out sessions (zero-shot validation)
            "heldout_ce": val["val_ce"],
            "heldout_top1": val["val_top1"],
            "heldout_ppl": float(np.exp(val["val_ce"])),
            "heldout_entropy": val["val_entropy"],
            "heldout_top1_prob": val["val_top1_prob"],
            "time_s": dt,
            "s_per_step": t_train / max(1, steps_per_epoch),
            "peak_gpu_gb": peak_gb,
        })
        new_best = val["val_ce"] < best_val
        if new_best:
            best_val = val["val_ce"]
        if main_process:
            (out / "metrics.json").write_text(json.dumps(metrics_log, indent=2))
            save_checkpoint(latest_path, model, optimizer, epoch, global_step, best_val)
            if new_best:
                save_checkpoint(out / "best_model.pt", model, optimizer, epoch, global_step, best_val)
                print(f"  new best val_ce {best_val:.4f}")
            if args.snapshot_every and epoch % args.snapshot_every == 0:
                save_checkpoint(out / f"snapshot_e{epoch}.pt", model, optimizer, epoch, global_step, best_val)

    print(f"Done. best val_ce {best_val:.4f}")
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
