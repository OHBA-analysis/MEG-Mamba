"""Dataset and Data Loaders.

Each example is **one channel's** token window: ``__getitem__`` returns
``input_seq`` / ``target_seq`` of shape ``(seq_len,)`` int64 (next-token targets
are the input shifted by one), the integer ``channel_id``, and the integer
``session_id`` (the session index, for the model's session embedding).
"""

import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset

from .paths import tokens_path


def rollout_window(n_samples, length, index, seed=0):
    """``(start, stop)`` of the ``length``-token window of session ``index`` used for
    rollouts (``generate.py``), or None if the session is shorter than ``length``."""
    if n_samples < length:
        return None
    start = int(np.random.RandomState(seed + index).randint(0, n_samples - length + 1))
    return start, start + length


def load_inputs(inputs_dir):
    """Load a directory built by ``prepare.py``.

    Returns ``(manifest, holdout_sessions, features_path)``: the manifest dict,
    the list of held-out session indices, and the path of the session-feature table.
    """
    d = Path(inputs_dir)
    manifest = torch.load(d / "manifest.pt", weights_only=False)
    holdout = json.loads((d / "holdout_sessions.json").read_text())["sessions"]
    return manifest, holdout, d / "session_features.npz"


class TokenizedMEGDataset(Dataset):
    """Per-channel windowed dataset over tokenized ``.h5`` sessions.

    Example index ``i`` maps to ``(window, channel)`` via
    ``window, channel = divmod(i, n_parcels)``.
    """

    def __init__(self, entries, seq_len, *, token_store, only=None, exclude=None):
        """``only`` / ``exclude``: optional ``{entry position: (start, stop)}``. A listed
        entry's windows are taken from inside its span only (starting at ``start``), or
        are dropped if they touch its span."""
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {seq_len}")

        self.seq_len = seq_len
        self.n_parcels = token_store[0].shape[1]
        self.session_ids = [int(e["index"]) for e in entries]
        self.token_store = token_store

        # Window starts over the whole recording (non-overlapping; stride =
        # seq_len). A window needs seq_len + 1 tokens (the extra one is the final
        # next-token target).
        only, exclude = only or {}, exclude or {}
        self.windows = []
        for entry_idx, e in enumerate(entries):
            first, end = only.get(entry_idx, (0, e["n_samples"]))
            cut = exclude.get(entry_idx)
            for start in range(first, end - seq_len, seq_len):
                if cut is not None and start < cut[1] and start + seq_len + 1 > cut[0]:
                    continue
                self.windows.append((entry_idx, start))

    def __len__(self):
        return len(self.windows) * self.n_parcels

    def __getitem__(self, idx):
        window_idx, channel = divmod(idx, self.n_parcels)
        entry_idx, start = self.windows[window_idx]
        stop = start + self.seq_len + 1
        seq = _int64(self.token_store[entry_idx][start:stop, channel])
        return {
            "input_seq": seq[:-1],
            "target_seq": seq[1:],
            "channel_id": channel,
            "session_id": self.session_ids[entry_idx],
        }


def _int64(tokens):
    return torch.from_numpy(np.asarray(tokens, dtype=np.int64))


def _preload_token_store(entries):
    """Load every session's tokens fully into RAM as uint8 (one h5 read per file).

    Returns a list indexed by entry_idx of (n_samples, n_parcels) uint8 arrays.
    """
    store = []
    for i, e in enumerate(entries):
        with h5py.File(tokens_path(e), "r") as h:
            arr = h["tokens"][:]  # (T, n_parcels) uint8
        store.append(np.ascontiguousarray(arr, dtype=np.uint8))
        if (i + 1) % 1000 == 0:
            print(f"  preloaded {i + 1}/{len(entries)} sessions", flush=True)
    n_gb = sum(t.size for t in store) / 1e9
    print(f"Preloaded {len(store)} sessions into RAM ({n_gb:.1f} GB uint8)")
    return store


def create_dataloaders(
    manifest_path,
    holdout_sessions,
    batch_size=512,
    seq_len=1000,
    num_workers=0,
    rank=0,
    world_size=1,
    seed=0,
    holdout_window=None,
):
    """Build train + held-out DataLoaders from a manifest.

    By default the split is by session: ``holdout_sessions`` are fully removed from
    training; both sets window their whole recordings. The validation set is
    the held-out sessions.

    With ``holdout_window=(length, seed)`` the split is by time: every session is
    trained on, except each held-out session's rollout window
    (``rollout_window(n_samples, length, index, seed)``), which is the validation set.

    ``batch_size`` is the number of channel-sequences per step (= per-step kernel
    batch rows). With ``world_size > 1`` it is the global batch: each of the
    ``world_size`` processes gets ``batch_size / world_size`` examples per step from
    its own shard of a shuffled pass (``DistributedSampler``; call
    ``train_loader.sampler.set_epoch``), and the validation sessions' examples are
    split between the processes.

    Returns ``(train_loader, val_loader)``.
    """
    manifest = (
        torch.load(manifest_path, weights_only=False)
        if isinstance(manifest_path, (str, Path))
        else manifest_path
    )
    entries = manifest["entries"]

    def _idx(e):
        return int(e["index"])

    hold = {int(s) for s in holdout_sessions}
    train_entries = [e for e in entries if _idx(e) not in hold]
    hold_entries = [e for e in entries if _idx(e) in hold]
    if not hold_entries:
        raise ValueError("holdout_sessions matched no sessions in the manifest.")

    if holdout_window is None:
        train_store = _preload_token_store(train_entries)
        train_ds = TokenizedMEGDataset(train_entries, seq_len, token_store=train_store)
        val_store = _preload_token_store(hold_entries)
        val_ds = TokenizedMEGDataset(hold_entries, seq_len, token_store=val_store)
        split = (f"Train: {len(train_entries)} sessions (full time) | "
                 f"Val (held-out sessions): {len(hold_entries)}")
    else:
        length, window_seed = holdout_window
        store = _preload_token_store(entries)
        spans = {i: rollout_window(e["n_samples"], length, _idx(e), window_seed)
                 for i, e in enumerate(entries) if _idx(e) in hold}
        spans = {i: span for i, span in spans.items() if span is not None}
        if not spans:
            raise ValueError(f"no held-out session has {length} tokens.")
        train_ds = TokenizedMEGDataset(entries, seq_len, token_store=store, exclude=spans)
        val_ds = TokenizedMEGDataset(entries, seq_len, token_store=store,
                                     only={i: spans.get(i, (0, 0)) for i in range(len(entries))})
        split = (f"Train: {len(entries)} sessions, minus a {length}-token window of "
                 f"{len(spans)} | Val: those windows")

    print(
        f"{split} | "
        f"{len(train_ds)} train / {len(val_ds)} val channel-sequences "
        f"(seq_len={seq_len}, batch={batch_size})"
    )

    # Worker processes assemble batches in parallel (the preloaded token store is
    # shared copy-on-write after fork). The shuffle order comes from the main
    # process's sampler, so it doesn't depend on num_workers.
    workers = dict(num_workers=num_workers, persistent_workers=num_workers > 0)
    if world_size == 1:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            **workers,
        )
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **workers)
        return train_loader, val_loader

    if batch_size % world_size:
        raise ValueError(f"batch_size {batch_size} is not divisible by {world_size} processes")
    per_rank = batch_size // world_size
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True,
                                 seed=seed, drop_last=True)
    train_loader = DataLoader(train_ds, batch_size=per_rank, sampler=sampler, drop_last=True, **workers)
    val_shard = Subset(val_ds, range(rank, len(val_ds), world_size))
    val_loader = DataLoader(val_shard, batch_size=per_rank, shuffle=False, **workers)

    return train_loader, val_loader
