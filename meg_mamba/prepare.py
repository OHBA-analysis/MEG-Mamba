"""Build the training inputs for one selection of a dataset release.

Reads ``<datasets>/<release>/manifest.csv`` (one row per session), selects
sessions by split / dataset / task, and writes ``<project>/inputs/<name>/``:

    manifest.pt                    sessions (index, id, metadata, tokens_file, length) + data dims
    holdout_sessions.json          frozen held-out set (the validation set; never trained on)
    session_features.npz           per-(session, parcel) feature table (features.py)
    session_feature_transform.npz  the frozen feature transform
    prepare_config.json            the arguments used + the repo commit
    tokens.u8                      (with --token-file) every session's tokens in one uint8 file,
                                   (total samples, n_parcels), each entry's rows starting at its "offset"

Each tokenization of a release has its own directory,
``<release>/<tokenization>/{model,tokenized}/``; a session's tokens are at
``<release>/<tokenization>/tokenized/<split>/<session>.h5``. ``tokens_file`` is
stored relative to the datasets root, so the same inputs work on any cluster. The
vocabulary size comes from the tokenizer's ``model/vocab.pkl`` (EphysTokenizer:
compacted ids ``0..max`` of ``label_map``; mu-law: the number of bins).

Examples (MEG-Mamba, CamCAN rest from v1):

    python -m meg_mamba.prepare --release v1 --tokenization etkn_causal --dataset camcan --task rest
    python -m meg_mamba.prepare --release v1 --tokenization mulaw --dataset camcan --task rest \
        --feature-bins 64

MEG-Mamba-2, all of v2 with the release's validation split held out:

    python -m meg_mamba.prepare --release v2 --tokenization mulaw --split train,val \
        --holdout-split val --feature-bins 64 --token-file --name v2-mulaw
"""

import argparse
import csv
import json
import pickle
from pathlib import Path

import h5py
import numpy as np
import torch

from .features import compute_session_features
from .paths import datasets_root, inputs_dir, tokens_path
from .utils import git_info

SFREQ = 250


def _matches(value, allowed):
    return allowed is None or value in allowed.split(",")


def select_sessions(manifest_csv, split, dataset, task):
    """Rows of manifest.csv matching split/dataset/task (comma lists), sorted by session id."""
    with open(manifest_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    sel = [r for r in rows
           if _matches(r["split"], split) and _matches(r["dataset"], dataset) and _matches(r["task"], task)]
    sel.sort(key=lambda r: r["session"])
    return sel


def tokenizer_vocab_size(tokenization_dir):
    """Number of token ids the tokenizer can emit: max compacted id + 1 (EphysTokenizer),
    or the number of bins (mu-law)."""
    with open(Path(tokenization_dir) / "model" / "vocab.pkl", "rb") as f:
        vocab = pickle.load(f)
    if "label_map" in vocab:
        return int(np.max(vocab["label_map"])) + 1
    return len(vocab["bins_average"])


def _age(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def tokens_file(release, tokenization, row):
    """Token .h5 of a manifest row, relative to the datasets root."""
    return f"{release}/{tokenization}/tokenized/{row['split']}/{row['session']}.h5"


def scan_sessions(rows, release, tokenization):
    """Per session: token length (read from the .h5 header, so windowing matches the bytes on disk)."""
    entries, n_parcels = [], None
    for idx, r in enumerate(rows):
        entry = {
            "index": idx,  # session_id: indexes the feature table
            "session": r["session"],
            "subject": r["subject"],
            "dataset": r["dataset"],
            "task": r["task"],
            "age": _age(r["age"]),
            "sex": r["sex"],
            "split": r["split"],
            "tokens_file": tokens_file(release, tokenization, r),
        }
        with h5py.File(tokens_path(entry), "r") as h:
            T, C = h["tokens"].shape
        if n_parcels is None:
            n_parcels = int(C)
        elif C != n_parcels:
            raise ValueError(f"{entry['tokens_file']}: {C} channels, expected {n_parcels}")
        entry["n_samples"] = int(T)
        entries.append(entry)
    return entries, n_parcels


def write_token_file(entries, n_parcels, path):
    """Concatenate every session's tokens into one uint8 file; sets each entry's ``offset``."""
    total = sum(e["n_samples"] for e in entries)
    tmp = Path(str(path) + ".tmp")
    mm = np.memmap(tmp, dtype=np.uint8, mode="w+", shape=(total, n_parcels))
    offset = 0
    for i, e in enumerate(entries):
        with h5py.File(tokens_path(e), "r") as h:
            mm[offset:offset + e["n_samples"]] = h["tokens"][:]
        e["offset"] = offset
        offset += e["n_samples"]
        if (i + 1) % 1000 == 0:
            print(f"  token file: {i + 1}/{len(entries)} sessions", flush=True)
    mm.flush()
    del mm
    tmp.replace(path)
    print(f"  token file: {path} ({total * n_parcels / 1e9:.1f} GB)")
    return total


def holdout_sessions(entries, by, frac, seed):
    """Frozen held-out set.

    by="session": a seeded random ``frac`` of sessions (the preprint's rule).
    by="subject": a seeded random ``frac`` of subjects, with all their sessions,
        so no held-out subject is seen in training (use when subjects have
        several sessions, e.g. rest + task).
    """
    rng = np.random.RandomState(seed)
    if by == "session":
        n = len(entries)
        return sorted(rng.choice(n, size=round(n * frac), replace=False).tolist())
    subjects = sorted({e["subject"] for e in entries})
    held = set(rng.choice(subjects, size=round(len(subjects) * frac), replace=False).tolist())
    return [e["index"] for e in entries if e["subject"] in held]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--release", required=True, help="dataset release under $MEG_MAMBA_DATASETS, e.g. v1")
    p.add_argument("--tokenization", required=True,
                   help="tokenization directory of the release, e.g. etkn_causal or mulaw")
    p.add_argument("--split", default="train", help="comma list of manifest splits")
    p.add_argument("--dataset", default=None, help="comma list of datasets (default: all)")
    p.add_argument("--task", default=None, help="comma list of tasks (default: all)")
    p.add_argument("--name", default=None,
                   help="inputs directory name (default: <release>-<tokenization>-<dataset>-<task>, "
                        "'all' for unset)")
    p.add_argument("--holdout-split", default=None,
                   help="comma list of manifest splits to hold out (e.g. val); replaces the random "
                        "--holdout-by/--holdout-frac selection")
    p.add_argument("--holdout-by", choices=["session", "subject"], default="session")
    p.add_argument("--holdout-frac", type=float, default=0.1)
    p.add_argument("--holdout-seed", type=int, default=42)
    p.add_argument("--bigram-pca", type=int, default=200)
    p.add_argument("--token-file", action="store_true",
                   help="also write tokens.u8 (all sessions' tokens in one file), which training "
                        "memory-maps instead of loading every .h5 into each process's RAM")
    p.add_argument("--feature-bins", type=int, default=None,
                   help="session features count token ids in this many contiguous groups "
                        "(default: the vocab size); for tokenizations whose ids are ordered "
                        "by amplitude, e.g. mulaw")
    args = p.parse_args()

    name = args.name or "-".join([args.release, args.tokenization, (args.dataset or "all").replace(",", "+"),
                                  (args.task or "all").replace(",", "+")])
    out = inputs_dir(name)
    release_dir = datasets_root() / args.release

    rows = select_sessions(release_dir / "manifest.csv", args.split, args.dataset, args.task)
    if not rows:
        raise SystemExit(f"No sessions match split={args.split!r} dataset={args.dataset!r} task={args.task!r}")
    print(f"Scanning {len(rows)} sessions of {args.release} ({args.tokenization}) …")
    entries, n_parcels = scan_sessions(rows, args.release, args.tokenization)
    vocab_size = tokenizer_vocab_size(release_dir / args.tokenization)

    lens = np.array([e["n_samples"] for e in entries])
    print(f"  sessions: {len(entries)} | subjects: {len({e['subject'] for e in entries})} | "
          f"n_parcels: {n_parcels} | vocab: {vocab_size}")
    print(f"  token length: min {lens.min()} median {int(np.median(lens))} max {lens.max()} "
          f"(total {lens.sum() / SFREQ / 3600:.1f} h)")

    manifest = {
        "entries": entries,
        "n_parcels": n_parcels,
        "sfreq": SFREQ,
        "vocab_size": vocab_size,
        "release": args.release,
        "tokenization": args.tokenization,
        "selection": {"split": args.split, "dataset": args.dataset, "task": args.task},
    }
    if args.holdout_split:
        splits = args.holdout_split.split(",")
        held = [e["index"] for e in entries if e["split"] in splits]
        if not held or len(held) == len(entries):
            raise SystemExit(f"--holdout-split {args.holdout_split!r} must select some but not all sessions")
        record = {"by": "split", "splits": splits}
        rule = f"split {args.holdout_split}"
    else:
        held = holdout_sessions(entries, args.holdout_by, args.holdout_frac, args.holdout_seed)
        record = {"by": args.holdout_by, "seed": args.holdout_seed, "frac": args.holdout_frac}
        rule = f"by {args.holdout_by}, seed {args.holdout_seed}"

    out.mkdir(parents=True, exist_ok=True)
    if args.token_file:
        write_token_file(entries, n_parcels, out / "tokens.u8")
        manifest["token_file"] = "tokens.u8"
    torch.save(manifest, out / "manifest.pt.tmp")
    (out / "manifest.pt.tmp").replace(out / "manifest.pt")
    (out / "holdout_sessions.json").write_text(json.dumps(
        {**record, "n_total": len(entries), "sessions": held}, indent=2))
    print(f"  held out: {len(held)}/{len(entries)} sessions ({rule})")

    compute_session_features(manifest, held, out, bigram_pca=args.bigram_pca,
                             feature_bins=args.feature_bins)
    (out / "prepare_config.json").write_text(json.dumps({**vars(args), "name": name, "git": git_info()}, indent=2))
    print(f"Done -> {out}")


if __name__ == "__main__":
    main()
