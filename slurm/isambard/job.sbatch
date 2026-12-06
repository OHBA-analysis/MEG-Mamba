#!/bin/bash
# Runs `python -m meg_mamba.<MM_MODULE> <args>`. Submit with submit.sh, which sets
# MEG_MAMBA_REPO, MM_CLUSTER, MM_MODULE and the log path.
set -eo pipefail
source "$MEG_MAMBA_REPO/slurm/$MM_CLUSTER/env.sh"
activate_env
export PYTHONPATH="$MEG_MAMBA_REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
# nvcc (TileLang kernel JIT) writes temp files to $TMPDIR. The inherited
# /local/user/<uid> became unwritable mid-job in training jobs, so each job gets a
# private directory under /tmp instead (removed at exit).
echo "inherited TMPDIR=${TMPDIR:-unset}: $(df -h --output=size,used,avail "${TMPDIR:-/tmp}" 2>&1 | tail -1)"
TMPDIR=$(mktemp -d "/tmp/meg-mamba-${SLURM_JOB_ID:-$$}-XXXX")
export TMPDIR
trap 'rm -rf "$TMPDIR"' EXIT
cd "$MEG_MAMBA_REPO"

echo "Host: $(hostname) | job ${SLURM_JOB_ID:-} | env: ${CONDA_DEFAULT_ENV:-} | $(date)"
echo "Repo: $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
NGPU=${SLURM_GPUS_ON_NODE:-1}
if [ "$MM_MODULE" = train ] && [ "$NGPU" -gt 1 ]; then
    echo "torchrun --nproc_per_node=$NGPU -m meg_mamba.$MM_MODULE -- $*"
    torchrun --standalone --nproc_per_node="$NGPU" -m "meg_mamba.$MM_MODULE" -- "$@"
else
    echo "python -m meg_mamba.$MM_MODULE $*"
    python -m "meg_mamba.$MM_MODULE" "$@"
fi
