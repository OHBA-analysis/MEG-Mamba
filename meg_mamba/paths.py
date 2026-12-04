"""Root directories, read from environment variables.

``MEG_MAMBA_DATASETS``
    Dataset releases: ``<root>/<release>/manifest.csv`` and one directory per
    tokenization, ``<root>/<release>/<tokenization>/{model,tokenized}/``.
    ``tokens_file`` paths in an inputs manifest are relative to this root.
``MEG_MAMBA_PROJECT``
    Where this package writes. Laid out as::

        inputs/<name>/                derived inputs (prepare.py)
        runs/<model>/<run>/           training records + checkpoints (train.py)
        generated/<model>/<run>/<ckpt>/   rollouts (generate.py)

The Slurm scripts set both (``slurm/<cluster>/env.sh``). Any command-line
argument that contains a ``/`` is used as a path as-is instead.
"""

import os
from pathlib import Path


def _root(var):
    value = os.environ.get(var)
    if not value:
        raise SystemExit(f"${var} is not set (source slurm/<cluster>/env.sh, or export it).")
    return Path(value)


def datasets_root():
    return _root("MEG_MAMBA_DATASETS")


def project_root():
    return _root("MEG_MAMBA_PROJECT")


def _is_path(arg):
    return os.sep in str(arg)


def inputs_dir(name):
    """``name`` → ``$MEG_MAMBA_PROJECT/inputs/<name>`` (or ``name`` itself if it's a path)."""
    return Path(name) if _is_path(name) else project_root() / "inputs" / name


def run_dir(model, run):
    """``run`` → ``$MEG_MAMBA_PROJECT/runs/<model>/<run>`` (or ``run`` itself if it's a path)."""
    return Path(run) if _is_path(run) else project_root() / "runs" / model / run


def generated_dir(model, run, tag):
    """Rollout directory for checkpoint ``tag`` of a run."""
    return project_root() / "generated" / model / Path(run).name / tag


def tokens_path(entry, manifest=None):
    """Absolute path of a session's token ``.h5``.

    New manifests store ``tokens_file`` relative to the datasets root, so the same
    inputs work on any cluster. Older manifests store an absolute ``path``.
    """
    if "tokens_file" in entry:
        return datasets_root() / entry["tokens_file"]
    return Path(entry["path"])
