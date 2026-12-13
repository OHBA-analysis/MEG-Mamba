"""Token files, the session split and the training data loaders.

A dataset is a directory with one file of tokens per session, ``<session>.npy``:
``(n_samples, n_parcels)`` integers (``tokenizer.tokenize``). Sessions are numbered in the
order of their sorted names. The files are memory-mapped, so the processes of a multi-GPU
job share one copy in RAM.

The split names two groups of sessions:

- ``test``: never trained on or validated.
- ``validation``: trained on, except one window each (``rollout_window``). Those
  windows are the validation set.

Every other session is trained on in full.

The model has one learned session embedding per session it is trained on, so none for the
test sessions (``session_rows``).

Each training example is **one parcel's** token window: ``input_seq`` / ``target_seq``
of shape ``(seq_len,)`` int64 (next-token targets are the input shifted by one), the
integer ``channel_id`` and the integer ``session_id`` (``session_rows``). With ``joint``
(MEG-Mamba-2) it is the window of **all the parcels**: ``input_seq`` / ``target_seq`` of
shape ``(seq_len, n_parcels)`` and the ``session_id``.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset


def list_sessions(data_dir):
    """Sorted session names of a token directory."""
    names = sorted(f.stem for f in Path(data_dir).glob("*.npy"))
    if not names:
        raise SystemExit(f"no .npy token files in {data_dir}")
    return names


def read_tokens(data_dir, name):
    """Tokens of session ``name``, (n_samples, n_parcels), memory-mapped read-only."""
    return np.load(Path(data_dir) / f"{name}.npy", mmap_mode="r")


def load_tokens(data_dir, names):
    """Tokens of the sessions ``names``: a list of memory-mapped (n_samples, n_parcels)
    arrays. Each file is read through once, so that training finds it in the page cache."""
    store = []
    for name in names:
        with open(Path(data_dir) / f"{name}.npy", "rb") as f:
            while f.read(1 << 26):
                pass
        store.append(read_tokens(data_dir, name))
    for name, tokens in zip(names, store):
        if tokens.ndim != 2 or tokens.shape[1] != store[0].shape[-1]:
            raise SystemExit(f"{data_dir}: {name} has shape {tokens.shape}, expected "
                             f"(n_samples, {store[0].shape[-1]})")
    print(f"Loaded {len(store)} sessions ({sum(t.size for t in store) / 1e9:.1f} GB of tokens)")
    return store


def draw_split(names, seed=0, frac=0.1):
    """A random split: ``frac`` of the sessions for testing and as many for validation."""
    n = max(1, round(frac * len(names)))
    order = np.random.RandomState(seed).permutation(len(names))
    return {"test": sorted(names[i] for i in order[:n]),
            "validation": sorted(names[i] for i in order[n:2 * n])}


def load_split(path, names):
    """Read a split file: JSON with the lists ``test`` and ``validation`` of session names."""
    split = json.loads(Path(path).read_text())
    if set(split) != {"test", "validation"}:
        raise SystemExit(f"{path}: expected the lists 'test' and 'validation', found {sorted(split)}")
    split = {"test": sorted(split["test"]), "validation": sorted(split["validation"])}
    missing = sorted(set(split["test"] + split["validation"]) - set(names))
    if missing:
        raise SystemExit(f"{path}: sessions not in the data directory: {missing[:5]}")
    if set(split["test"]) & set(split["validation"]):
        raise SystemExit(f"{path}: a session is in both test and validation")
    return split


def session_rows(config, n_rows):
    """``{session name: row}`` of a run's learned session embeddings (``session_emb``).

    ``config``: the run's ``training_config.json``; ``n_rows``: the rows of ``session_emb``.
    The rows are the sessions trained on, in the order of their sorted names. Test sessions
    have no row, except in runs whose ``session_emb`` has a row for every session."""
    names = config["sessions"]
    if n_rows != len(names):
        test = set(config["test"])
        names = [name for name in names if name not in test]
        if n_rows != len(names):
            raise SystemExit(f"the model has {n_rows} session embeddings, but was trained on "
                             f"{len(names)} sessions.")
    return {name: row for row, name in enumerate(names)}


def rollout_window(n_samples, length, index):
    """``(start, stop)`` of the ``length``-token window of session ``index`` (its position
    in the sorted names of all the sessions) that is held out of training and rolled out,
    or None if the session is shorter than ``length``."""
    if n_samples < length:
        return None
    start = int(np.random.RandomState(index).randint(0, n_samples - length + 1))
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


class TokenDataset(Dataset):
    """Windows of ``seq_len`` tokens over a list of sessions, per parcel or (``joint``) of
    all the parcels together.

    Per parcel, example index ``i`` maps to ``(window, parcel)`` via
    ``window, parcel = divmod(i, n_parcels)``. With ``joint``, example ``i`` is window ``i``.
    """

    def __init__(self, tokens, seq_len, only=None, exclude=None, joint=False):
        """``tokens``: list of (n_samples, n_parcels) arrays, one per session; a session's
        ``session_id`` is its position in the list. ``only`` / ``exclude``: optional
        ``{session_id: (start, stop)}``. A listed session's windows are taken from inside its
        span only (starting at ``start``), or are dropped if they touch its span."""
        self.tokens = tokens
        self.seq_len = seq_len
        self.joint = joint
        self.n_parcels = tokens[0].shape[1]

        # Non-overlapping windows (stride = seq_len). A window needs seq_len + 1
        # tokens: the extra one is the final next-token target.
        only, exclude = only or {}, exclude or {}
        self.windows = []
        for i, t in enumerate(tokens):
            first, end = only.get(i, (0, len(t)))
            cut = exclude.get(i)
            for start in range(first, end - seq_len, seq_len):
                if cut is not None and start < cut[1] and start + seq_len + 1 > cut[0]:
                    continue
                self.windows.append((i, start))

    def __len__(self):
        return len(self.windows) * (1 if self.joint else self.n_parcels)

    def __getitem__(self, idx):
        if self.joint:
            i, start = self.windows[idx]
            seq = torch.from_numpy(np.asarray(self.tokens[i][start:start + self.seq_len + 1], dtype=np.int64))
            return {"input_seq": seq[:-1], "target_seq": seq[1:], "session_id": i}
        window_idx, channel = divmod(idx, self.n_parcels)
        i, start = self.windows[window_idx]
        seq = self.tokens[i][start:start + self.seq_len + 1, channel]
        seq = torch.from_numpy(np.asarray(seq, dtype=np.int64))
        return {
            "input_seq": seq[:-1],
            "target_seq": seq[1:],
            "channel_id": channel,
            "session_id": i,
        }


def create_dataloaders(tokens, spans, batch_size, seq_len, rank=0, world_size=1, seed=0,
                       joint=False):
    """Train and validation DataLoaders.

    ``tokens``: the sessions that are trained on, in ``session_rows`` order. ``spans``:
    ``{position in the list: (start, stop)}``, the validation window of each
    validation session: left out of training, and the validation set.

    ``batch_size`` is the number of examples per step: parcel-sequences, or windows of
    all the parcels with ``joint``. With ``world_size > 1``
    it is the global batch: each of the ``world_size`` processes gets
    ``batch_size / world_size`` examples per step from its own shard of a shuffled pass
    (``DistributedSampler``; call ``train_loader.sampler.set_epoch``), and the validation
    examples are split between the processes.

    Returns ``(train_loader, val_loader)``.
    """
    train_ds = TokenDataset(tokens, seq_len, exclude=spans, joint=joint)
    val_ds = TokenDataset(tokens, seq_len,
                          only={i: spans.get(i, (0, 0)) for i in range(len(tokens))}, joint=joint)
    print(f"Train: {len(tokens)} sessions, minus the validation window of {len(spans)} | Val: those "
          f"windows | {len(train_ds)} train / {len(val_ds)} val {'windows' if joint else 'parcel-sequences'} "
          f"(seq_len={seq_len}, batch={batch_size})")

    if world_size == 1:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        return train_loader, val_loader

    if batch_size % world_size:
        raise ValueError(f"batch_size {batch_size} is not divisible by {world_size} processes")
    per_rank = batch_size // world_size
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True,
                                 seed=seed, drop_last=True)
    train_loader = DataLoader(train_ds, batch_size=per_rank, sampler=sampler, drop_last=True)
    val_shard = Subset(val_ds, range(rank, len(val_ds), world_size))
    val_loader = DataLoader(val_shard, batch_size=per_rank, shuffle=False)
    return train_loader, val_loader
