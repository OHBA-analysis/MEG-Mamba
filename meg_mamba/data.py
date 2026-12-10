"""Dataset and Data Loaders.

Each example is **one channel's** token window: ``__getitem__`` returns
``input_seq`` / ``target_seq`` of shape ``(seq_len,)`` int64 (next-token targets
are the input shifted by one), the integer ``channel_id``, and the integer
``session_id`` (the session index, for the model's session embedding). With
``ref_len``, also ``session_ref``: ``(ref_len,)`` uint8 tokens of the same session and
channel from outside the window, for the session encoder.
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


def free_stretches(n_samples, length, blocked):
    """Where a ``length``-token stretch of a ``n_samples``-token recording can start
    without touching any ``(start, stop)`` span in ``blocked``.

    Returns ``[(first_start, n_starts), ...]``, one item per gap that fits a stretch.
    """
    out, pos = [], 0
    for a, b in sorted(blocked) + [(n_samples, n_samples)]:
        if a - pos >= length:
            out.append((pos, a - pos - length + 1))
        pos = max(pos, b)
    return out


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

    def __init__(self, entries, seq_len, *, token_store, only=None, exclude=None,
                 ref_len=0, ref_blocked=None, ref_random=True):
        """``only`` / ``exclude``: optional ``{entry position: (start, stop)}``. A listed
        entry's windows are taken from inside its span only (starting at ``start``), or
        are dropped if they touch its span.

        ``ref_len`` > 0 adds a reference stretch to each example: ``ref_len`` tokens of
        the same session and channel that touch neither the example's window nor the
        entry's span in ``ref_blocked`` (``{entry position: (start, stop)}``). Its
        position is drawn afresh at every access (``ref_random``) or fixed per example.
        Windows of a recording too short for one are dropped."""
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {seq_len}")

        self.seq_len = seq_len
        self.n_parcels = token_store[0].shape[1]
        self.session_ids = [int(e["index"]) for e in entries]
        self.token_store = token_store
        self.n_samples = [int(e["n_samples"]) for e in entries]
        self.ref_len = ref_len
        self.ref_blocked = ref_blocked or {}
        self.ref_random = ref_random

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
        if ref_len:
            n_all = len(self.windows)
            self.windows = [w for w in self.windows if self._ref_stretches(*w)]
            if len(self.windows) < n_all:
                print(f"  dropped {n_all - len(self.windows)} of {n_all} windows: no room for a "
                      f"{ref_len}-token reference stretch")

    def _ref_stretches(self, entry_idx, start):
        blocked = [(start, start + self.seq_len + 1)]
        if entry_idx in self.ref_blocked:
            blocked.append(self.ref_blocked[entry_idx])
        return free_stretches(self.n_samples[entry_idx], self.ref_len, blocked)

    def _reference(self, idx, entry_idx, start, channel):
        stretches = self._ref_stretches(entry_idx, start)
        total = sum(n for _, n in stretches)
        k = int(torch.randint(total, (1,))) if self.ref_random else (idx * 2654435761 + 12345) % total
        for first, n in stretches:
            if k < n:
                break
            k -= n
        ref = self.token_store[entry_idx][first + k:first + k + self.ref_len, channel]
        return torch.from_numpy(np.ascontiguousarray(ref))

    def __len__(self):
        return len(self.windows) * self.n_parcels

    def __getitem__(self, idx):
        window_idx, channel = divmod(idx, self.n_parcels)
        entry_idx, start = self.windows[window_idx]
        stop = start + self.seq_len + 1
        seq = _int64(self.token_store[entry_idx][start:stop, channel])
        item = {
            "input_seq": seq[:-1],
            "target_seq": seq[1:],
            "channel_id": channel,
            "session_id": self.session_ids[entry_idx],
        }
        if self.ref_len:
            item["session_ref"] = self._reference(idx, entry_idx, start, channel)
        return item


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
    ref_len=0,
    unseen_sessions=(),
):
    """Build train + held-out DataLoaders from a manifest.

    By default the split is by session: ``holdout_sessions`` are fully removed from
    training; both sets window their whole recordings. The validation set is
    the held-out sessions.

    With ``holdout_window=(length, seed)`` the split is by time: every session is
    trained on, except each held-out session's rollout window
    (``rollout_window(n_samples, length, index, seed)``), which is the validation set.

    ``unseen_sessions`` are dropped before the split: neither trained on nor validated.

    ``ref_len`` > 0 gives every example a ``session_ref`` reference stretch (see
    ``TokenizedMEGDataset``): at a new random position each time for training, fixed
    for validation, and never touching a held-out window.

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

    unseen = {int(s) for s in unseen_sessions}
    entries = [e for e in entries if _idx(e) not in unseen]
    hold = {int(s) for s in holdout_sessions}
    train_entries = [e for e in entries if _idx(e) not in hold]
    hold_entries = [e for e in entries if _idx(e) in hold]
    if not hold_entries:
        raise ValueError("holdout_sessions matched no sessions in the manifest.")

    if holdout_window is None:
        train_store = _preload_token_store(train_entries)
        train_ds = TokenizedMEGDataset(train_entries, seq_len, token_store=train_store, ref_len=ref_len)
        val_store = _preload_token_store(hold_entries)
        val_ds = TokenizedMEGDataset(hold_entries, seq_len, token_store=val_store, ref_len=ref_len,
                                     ref_random=False)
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
        train_ds = TokenizedMEGDataset(entries, seq_len, token_store=store, exclude=spans,
                                       ref_len=ref_len, ref_blocked=spans)
        val_ds = TokenizedMEGDataset(entries, seq_len, token_store=store,
                                     only={i: spans.get(i, (0, 0)) for i in range(len(entries))},
                                     ref_len=ref_len, ref_blocked=spans, ref_random=False)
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
