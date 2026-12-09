#!/bin/bash
# Runs `python -m meg_mamba.<MM_MODULE> <args>`. Submit with submit.sh, which sets
# MEG_MAMBA_REPO, MM_CLUSTER, MM_MODULE and the log path.
set -eo pipefail
source "$MEG_MAMBA_REPO/slurm/$MM_CLUSTER/env.sh"
activate_env
export PYTHONPATH="$MEG_MAMBA_REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
# nvcc (TileLang kernel JIT) writes temp files to $TMPDIR; fall back to /tmp if it
# isn't usable (on some Isambard nodes $TMPDIR=/local/user/<uid> can't be written)
if ! mkdir -p "${TMPDIR:-/tmp}" 2>/dev/null || [ ! -w "${TMPDIR:-/tmp}" ]; then export TMPDIR=/tmp; fi
cd "$MEG_MAMBA_REPO"

echo "Host: $(hostname) | job ${SLURM_JOB_ID:-} | env: ${CONDA_DEFAULT_ENV:-} | $(date)"
echo "Repo: $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "python -m meg_mamba.$MM_MODULE $*"
python -m "meg_mamba.$MM_MODULE" "$@"
