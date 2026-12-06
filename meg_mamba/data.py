"""Dataset and Data Loaders.

Two layouts (a model's ``data_layout``):

- ``"channel"``: each example is **one channel's** token window: ``input_seq`` /
  ``target_seq`` of shape ``(seq_len,)`` int64 (next-token targets are the input
  shifted by one), the integer ``channel_id`` and the integer ``session_id`` (the
  session index, for the model's session embedding).
- ``"joint"``: each example is **all channels'** window: ``input_seq`` /
  ``target_seq`` of shape ``(seq_len, n_parcels)`` int64 and ``session_id``.
"""

import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset

from .paths import tokens_path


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
    """Windowed dataset over tokenized ``.h5`` sessions.

    ``layout="channel"``: example index ``i`` maps to ``(window, channel)`` via
    ``window, channel = divmod(i, n_parcels)``. ``layout="joint"``: example ``i``
    is window ``i`` over all channels.
    """

    def __init__(self, entries, seq_len, *, token_store, layout="channel"):
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {seq_len}")
        if layout not in ("channel", "joint"):
            raise ValueError(f"unknown layout {layout!r}")

        self.seq_len = seq_len
        self.layout = layout
        self.n_parcels = token_store[0].shape[1]
        self.session_ids = [int(e["index"]) for e in entries]
        self.token_store = token_store

        # Window starts over the whole recording (non-overlapping; stride =
        # seq_len). A window needs seq_len + 1 tokens (the extra one is the final
        # next-token target).
        self.windows = []
        for entry_idx, e in enumerate(entries):
            max_start = e["n_samples"] - seq_len - 1
            for start in range(0, max_start + 1, seq_len):
                self.windows.append((entry_idx, start))

    def __len__(self):
        if self.layout == "joint":
            return len(self.windows)
        return len(self.windows) * self.n_parcels

    def __getitem__(self, idx):
        if self.layout == "joint":
            entry_idx, start = self.windows[idx]
            seq = _int64(self.token_store[entry_idx][start:start + self.seq_len + 1])
            return {
                "input_seq": seq[:-1],
                "target_seq": seq[1:],
                "session_id": self.session_ids[entry_idx],
            }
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


def _mapped_token_store(entries, token_file, n_parcels):
    """Views into the memory-mapped ``tokens.u8`` written by ``prepare --token-file``.

    Returns a list indexed by entry_idx of (n_samples, n_parcels) uint8 arrays. Processes
    on one node share the file's page cache, so the tokens are read once per node.
    """
    total = Path(token_file).stat().st_size // n_parcels
    mm = np.memmap(token_file, dtype=np.uint8, mode="r", shape=(total, n_parcels))
    return [mm[e["offset"]:e["offset"] + e["n_samples"]] for e in entries]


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
    layout="channel",
    token_file=None,
    rank=0,
    world_size=1,
    seed=0,
):
    """Build train + held-out-session DataLoaders from a manifest.

    The split is by session. ``holdout_sessions`` are fully removed from
    training; both sets window their whole recordings. The validation set is
    the held-out sessions.

    ``batch_size`` is the number of examples per step: channel-sequences for the
    channel layout, ``(seq_len, n_parcels)`` windows for the joint layout. With
    ``world_size > 1`` it is the global batch: each of the ``world_size`` processes gets
    ``batch_size / world_size`` examples per step from its own shard of a shuffled pass
    (``DistributedSampler``; call ``train_loader.sampler.set_epoch``), and the
    validation sessions' examples are split between the processes.

    ``token_file`` (``tokens.u8`` from ``prepare --token-file``) is memory-mapped
    instead of loading every session's ``.h5``.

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

    if token_file is not None:
        n_parcels = manifest["n_parcels"]
        train_store = _mapped_token_store(train_entries, token_file, n_parcels)
        val_store = _mapped_token_store(hold_entries, token_file, n_parcels)
    else:
        train_store = _preload_token_store(train_entries)
        val_store = _preload_token_store(hold_entries)
    train_ds = TokenizedMEGDataset(train_entries, seq_len, token_store=train_store, layout=layout)
    val_ds = TokenizedMEGDataset(hold_entries, seq_len, token_store=val_store, layout=layout)

    unit = "windows" if layout == "joint" else "channel-sequences"
    print(
        f"Train: {len(train_entries)} sessions (full time) | "
        f"Val (held-out sessions): {len(hold_entries)} | "
        f"{len(train_ds)} train / {len(val_ds)} val {unit} "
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
