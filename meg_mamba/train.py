"""Train MEG-Mamba, or MEG-Mamba-2 (``--model meg-mamba-2``).

Next-token training with bf16 autocast and AdamW. The learning rate warms up linearly,
stays constant, then follows a cosine to zero over the last epoch. One GPU with
``python -m meg_mamba.train``; several GPUs on one node with
``torchrun --nproc_per_node=N -m meg_mamba.train --`` (data parallel; ``--batch-size`` is
the global batch, split evenly between the GPUs).

The data is a directory of token files (``data.py``). Sessions in the split's ``test``
list are never trained on or validated; each session in its ``validation`` list loses
one window, and those windows are the validation set. Without ``--split`` a random split
is drawn from ``--seed``.

Writes to ``--out``: ``model_config.json``, ``training_config.json`` (the arguments, the
sorted names of all the sessions and the split), ``metrics.json`` (one row per epoch),
``latest.pt`` and ``snapshot_e<N>.pt``. Rerun the same command to resume.

Example (the defaults are the released recipe):

    python -m meg_mamba.train --data tokens/ --out runs/meg-mamba
    python -m meg_mamba.train --model meg-mamba-2 --data tokens/ --out runs/meg-mamba-2
"""

import argparse
import builtins
import itertools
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

from .data import create_dataloaders, draw_split, list_sessions, load_split, load_tokens, rollout_window
from .model import MEGMamba, MEGMamba2
from .tokenizer import N_TOKENS

WEIGHT_DECAY = 0.01
BETAS = (0.9, 0.95)
GRAD_CLIP = 1.0
LOG_EVERY = 50
CHECKPOINT_EVERY = 500  # steps between saves of latest.pt within an epoch

# Defaults that differ between the models
DEFAULTS = {
    "meg-mamba": dict(d_model=256, d_private=None, d_emb=32, batch_size=512),
    "meg-mamba-2": dict(d_model=1024, d_private=256, d_emb=64, batch_size=32),
}


def get_lr(step, warmup_steps, max_lr, total_steps, decay_steps, min_lr=0.0):
    """Learning rate at ``step``: linear warmup over ``warmup_steps`` to ``max_lr``,
    constant until ``total_steps - decay_steps``, then a cosine to ``min_lr`` at
    ``total_steps``."""
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    start = max(warmup_steps, total_steps - decay_steps)
    if step < start:
        return max_lr
    progress = min(1.0, (step - start) / max(1, total_steps - start))
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def parameter_groups(model, weight_decay, weights_only):
    """AdamW parameter groups. With ``weights_only`` the weight decay is applied to the
    weight matrices only: not to embedding tables, to parameters with one dimension (biases,
    norm gains), to the Mamba-3 biases or to parameters that mamba_ssm marks
    ``_no_weight_decay``."""
    if not weights_only:
        return [{"params": list(model.parameters()), "weight_decay": weight_decay}]
    embeddings = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Embedding)}
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        exempt = (param.ndim < 2 or id(param) in embeddings or name.endswith("_bias")
                  or getattr(param, "_no_weight_decay", False))
        (no_decay if exempt else decay).append(param)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


class BatchLoss(torch.nn.Module):
    """Runs ``model.batch_loss`` as the forward pass, so DistributedDataParallel can wrap it."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch):
        return self.model.batch_loss(batch)


def save_checkpoint(path, model, optimizer, epoch, it, global_step, rng_state):
    """Write a training checkpoint to ``path`` via a temporary file, so an interrupted save
    leaves the previous checkpoint intact.

    ``epoch``: epochs completed; ``it``: steps taken of the next one; ``rng_state``: the
    state of torch's CPU generator at the start of that epoch, which sets its data order
    on one GPU."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "it": it,
            "global_step": global_step,
            "torch_rng_state": rng_state,
            "cuda_rng_state": torch.cuda.get_rng_state(),
        },
        tmp,
    )
    tmp.replace(path)


@torch.no_grad()
def evaluate(model, val_loader, device, distributed=False):
    """Mean loss and metrics over the validation windows."""
    model.eval()
    # Each batch's mean is weighted by its row count, so the final partial batch isn't
    # over-weighted. Every sequence is the same length, so this is the token-level mean.
    tot_ce, tot_top1, tot_ent, tot_conf, n = 0.0, 0.0, 0.0, 0.0, 0
    for batch in val_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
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
    # torchrun is given "-m meg_mamba.train -- <args>", so that its own parser leaves the
    # training options alone; drop the separator it passes on.
    if sys.argv[1:2] == ["--"]:
        del sys.argv[1]
    p = argparse.ArgumentParser(description="Train MEG-Mamba.")
    p.add_argument("--model", choices=list(DEFAULTS), default="meg-mamba")
    p.add_argument("--data", required=True, help="directory of <session>.npy token files")
    p.add_argument("--out", required=True, help="run directory to write to")
    p.add_argument("--split", default=None,
                   help="JSON file with the lists 'test' and 'validation' of session names "
                        "(default: 10%% of the sessions each, drawn from --seed)")
    p.add_argument("--window-len", type=int, default=16000,
                   help="tokens of the window held out of each validation session "
                        "(a 4 s prompt + 60 s at 250 Hz)")
    p.add_argument("--d-model", type=int, default=None,
                   help="width; for meg-mamba-2 of the latent stack (default: 256; meg-mamba-2: 1024)")
    p.add_argument("--d-private", type=int, default=None,
                   help="meg-mamba-2: width of the private path (default: 256)")
    p.add_argument("--private-layers", type=int, default=1,
                   help="meg-mamba-2: layers of the private path before the read-out, and after it")
    p.add_argument("--parcel-emb", action="store_true",
                   help="meg-mamba-2: MEG-Mamba's input in the private path (parcel and session embeddings "
                        "joined by an MLP)")
    p.add_argument("--d-emb", type=int, default=None,
                   help="length of the session embedding, and of meg-mamba's parcel embedding "
                        "(default: 32; meg-mamba-2: 64)")
    p.add_argument("--n-layers", type=int, default=4, help="layers; for meg-mamba-2 of the latent stack")
    p.add_argument("--seq-len", type=int, default=1000, help="tokens per training sequence (4 s at 250 Hz)")
    p.add_argument("--batch-size", type=int, default=None,
                   help="the global batch, split evenly between the GPUs: parcel-sequences per step "
                        "(default: 512), or for meg-mamba-2 windows of all the parcels (default: 32)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=0.0, help="learning rate at the end of the cosine")
    p.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    p.add_argument("--decay-weights-only", action="store_true",
                   help="apply the weight decay to weight matrices only, not to embeddings, biases or norm gains")
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=3, help="passes over the data")
    p.add_argument("--decay-epochs", type=int, default=1,
                   help="the learning rate follows its cosine over this many of the last passes")
    p.add_argument("--seed", type=int, default=42,
                   help="seed for the weight init and the data order. The Mamba-3 GPU kernels are "
                        "not bitwise deterministic, so runs repeat closely but not exactly.")
    args = p.parse_args()
    if args.model == "meg-mamba" and args.d_private is not None:
        p.error("--d-private is for --model meg-mamba-2")
    for name, value in DEFAULTS[args.model].items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    return args


def main():
    args = parse_args()
    args.data = str(Path(args.data).resolve())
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
        device = torch.device("cuda")
    main_process = rank == 0
    out = Path(args.out)
    if main_process:
        out.mkdir(parents=True, exist_ok=True)

    if args.seq_len % 8 != 0:
        raise SystemExit(f"--seq-len ({args.seq_len}) must be a multiple of 8 (Mamba-3 MIMO kernel).")
    if args.window_len <= args.seq_len:
        raise SystemExit(f"--window-len ({args.window_len}) must be greater than --seq-len ({args.seq_len}).")

    # Sessions and split
    names = list_sessions(args.data)
    index = {name: i for i, name in enumerate(names)}
    split = load_split(args.split, names) if args.split else draw_split(names, args.seed)
    held_out = {"sessions": names, "test": split["test"], "validation": split["validation"],
                "window_len": args.window_len}
    if (out / "latest.pt").exists():
        previous = json.loads((out / "training_config.json").read_text())
        changed = [k for k, v in held_out.items() if previous.get(k) != v]
        if changed:
            raise SystemExit(f"{out} was trained with a different {', '.join(changed)}: resume with "
                             f"the same data and split.")
    trained = [name for name in names if name not in set(split["test"])]
    tokens = load_tokens(args.data, trained)
    spans = {}
    for i, name in enumerate(trained):
        if name in set(split["validation"]):
            span = rollout_window(len(tokens[i]), args.window_len, index[name])
            if span is None:
                print(f"  {name}: shorter than --window-len, trained on in full")
            else:
                spans[i] = span
    if not spans:
        raise SystemExit(f"no validation session has {args.window_len} tokens.")

    train_loader, val_loader = create_dataloaders(
        tokens, spans, args.batch_size, args.seq_len,
        rank=rank, world_size=world_size, seed=args.seed, joint=args.model == "meg-mamba-2")

    # Model
    size = dict(n_sessions=len(trained), n_parcels=tokens[0].shape[1], vocab_size=N_TOKENS,
                d_model=args.d_model, d_emb=args.d_emb, n_layers=args.n_layers)
    if args.model == "meg-mamba-2":
        model = MEGMamba2(**size, d_private=args.d_private, n_private_in=args.private_layers,
                          n_private_out=args.private_layers, parcel_emb=args.parcel_emb).to(device)
    else:
        model = MEGMamba(**size).to(device)

    model_config = {"model": args.model, **model.config}
    if (out / "latest.pt").exists():
        previous = {"model": "meg-mamba", "parcel_emb": False, **json.loads((out / "model_config.json").read_text())}
        changed = [k for k, v in model_config.items() if previous.get(k) != v]
        if changed:
            raise SystemExit(f"{out} is a model with a different {', '.join(changed)}: resume with the "
                             f"same model arguments.")

    step_loss = BatchLoss(model)
    if distributed:
        step_loss = DistributedDataParallel(step_loss, device_ids=[device.index], broadcast_buffers=False)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model}: {n_params / 1e6:.2f}M params | {len(names)} sessions: {len(split['test'])} "
          f"test, {len(spans)} with a validation window | {world_size} GPU(s)")

    if main_process:
        (out / "model_config.json").write_text(json.dumps(model_config, indent=2))
        record = {**vars(args), **held_out,
                  "n_parameters": n_params, "world_size": world_size, "mamba_ssm": mamba_ssm.__version__}
        (out / "training_config.json").write_text(json.dumps(record, indent=2))

    optimizer = torch.optim.AdamW(parameter_groups(model, args.weight_decay, args.decay_weights_only),
                                  lr=args.lr, betas=BETAS)
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    decay_steps = min(args.decay_epochs, args.epochs) * steps_per_epoch

    # Resume
    start_epoch, start_it, global_step = 0, 0, 0
    metrics_log = []
    latest_path = out / "latest.pt"
    if latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"]  # epochs completed so far
        start_it = ckpt.get("it", 0)  # steps taken of the next epoch
        global_step = ckpt["global_step"]
        torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        torch.cuda.set_rng_state(ckpt["cuda_rng_state"].cpu())
        if (out / "metrics.json").exists():
            # Rows of completed epochs only: a crash between the metrics write and the
            # end-of-epoch checkpoint leaves a row for the epoch that is run again.
            metrics_log = json.loads((out / "metrics.json").read_text())[:start_epoch]
        print(f"Resuming at epoch {start_epoch + 1}, step {start_it} (global_step {global_step})")

    print(f"{steps_per_epoch} steps/epoch, {args.warmup_steps} warmup steps, LR {args.lr} (warmup → "
          f"constant, then cosine to {args.min_lr:g} from step "
          f"{max(args.warmup_steps, total_steps - decay_steps)} to {total_steps})")

    model.train()
    for epoch in range(start_epoch + 1, args.epochs + 1):  # epochs are 1-indexed
        t0 = time.time()
        rng_state = torch.get_rng_state()
        if distributed:
            train_loader.sampler.set_epoch(epoch)
        torch.cuda.reset_peak_memory_stats()
        run_ce, run_top1, gnorm_sum, gnorm_max = 0.0, 0.0, 0.0, 0.0
        t_log, last_log = time.time(), start_it
        lr = args.lr
        # A resumed epoch has the same data order: skip the steps already taken
        for it, batch in enumerate(itertools.islice(train_loader, start_it, None), start_it):
            lr = get_lr((epoch - 1) * steps_per_epoch + it, args.warmup_steps, args.lr, total_steps,
                        decay_steps, args.min_lr)
            for g in optimizer.param_groups:
                g["lr"] = lr

            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss, m = step_loss(batch)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP))
            optimizer.step()
            global_step += 1
            run_ce += m["ce"]
            run_top1 += m["top1_acc"]
            gnorm_sum += gnorm
            gnorm_max = max(gnorm_max, gnorm)

            if main_process and global_step % CHECKPOINT_EVERY == 0:
                save_checkpoint(latest_path, model, optimizer, epoch - 1, it + 1, global_step, rng_state)

            if it % LOG_EVERY == 0:
                now = time.time()
                s_step = (now - t_log) / max(1, it - last_log)
                t_log, last_log = now, it
                print(f"e{epoch} it{it}/{steps_per_epoch} ce {m['ce']:.4f} top1 {m['top1_acc']:.3f} "
                      f"lr {lr:.2e} gnorm {gnorm:.2f} {s_step:.3f} s/step "
                      f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

        n_steps = max(1, steps_per_epoch - start_it)  # in this job
        start_it = 0
        t_train = time.time() - t0
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        val = evaluate(model, val_loader, device, distributed)
        if distributed:
            sums = torch.tensor([run_ce, run_top1], dtype=torch.float64, device=device)
            dist.all_reduce(sums)
            run_ce, run_top1 = (sums / world_size).tolist()
        train_ce = run_ce / n_steps
        train_top1 = run_top1 / n_steps
        gnorm_mean = gnorm_sum / n_steps
        dt = time.time() - t0
        print(f"== epoch {epoch}: train_ce {train_ce:.4f} train_top1 {train_top1:.3f} "
              f"val_ce {val['val_ce']:.4f} val_top1 {val['val_top1']:.3f} "
              f"val_ent {val['val_entropy']:.3f} gnorm~{gnorm_mean:.2f} "
              f"({dt:.0f}s, {t_train / n_steps:.3f} s/step, peak {peak_gb:.1f} GB) ==")
        metrics_log.append({
            "epoch": epoch,
            "train_ce": train_ce,
            "train_top1": train_top1,
            "grad_norm_mean": gnorm_mean,
            "grad_norm_max": gnorm_max,
            "lr": lr,
            **val,
            "time_s": dt,
            "s_per_step": t_train / n_steps,
            "peak_gpu_gb": peak_gb,
        })
        if main_process:
            (out / "metrics.json").write_text(json.dumps(metrics_log, indent=2))
            for path in (latest_path, out / f"snapshot_e{epoch}.pt"):
                save_checkpoint(path, model, optimizer, epoch, 0, global_step, torch.get_rng_state())

    print(f"Done — {out}")
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
