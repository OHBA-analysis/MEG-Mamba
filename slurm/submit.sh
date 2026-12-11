#!/bin/bash
# Submit a MEG-Mamba job. Logs go next to the job's outputs.
#
#   slurm/submit.sh <cluster> prepare  <inputs-name> [prepare args]
#   slurm/submit.sh <cluster> train    <model> <run>  [train args]
#   slurm/submit.sh <cluster> generate <model> <run>  [generate args]
#   slurm/submit.sh <cluster> distill  <model> <run>  [distill args]
#
# <cluster> is isambard or bmrc (settings in slurm/<cluster>/env.sh). Examples:
#
#   slurm/submit.sh isambard prepare v1-mulaw-camcan-rest --release v1 --tokenization mulaw \
#       --dataset camcan --task rest
#   slurm/submit.sh isambard train meg-mamba mulaw --inputs v1-mulaw-camcan-rest
#   slurm/submit.sh isambard distill meg-mamba mulaw-encoder --teacher mulaw
#   slurm/submit.sh isambard generate meg-mamba mulaw-encoder --checkpoint distilled.pt --unseen
#
# Extra sbatch options (override the defaults): SBATCH_OPTS="--time=00:30:00" slurm/submit.sh ...
# Multi-GPU training on one Isambard node (torchrun; --batch-size is the global batch):
#   SBATCH_OPTS="--nodes=1 --gpus=2" slurm/submit.sh isambard train meg-mamba mulaw --inputs v1-mulaw-camcan-rest
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
usage() { sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
[ $# -ge 3 ] || usage
cluster=$1 kind=$2; shift 2
[ -f "$REPO/slurm/$cluster/env.sh" ] || usage
source "$REPO/slurm/$cluster/env.sh"

case $kind in
    prepare)  name=$1; shift
              logs=$MEG_MAMBA_PROJECT/inputs/$name/logs
              set -- --name "$name" "$@" ;;
    train|generate|distill)
              [ $# -ge 2 ] || usage
              model=$1 run=$2; shift 2
              [ "$kind" = generate ] && logs=$MEG_MAMBA_PROJECT/generated/$model/$run/logs \
                                     || logs=$MEG_MAMBA_PROJECT/runs/$model/$run/logs
              set -- --model "$model" --run "$run" "$@" ;;
    *) usage ;;
esac

mkdir -p "$logs"
# shellcheck disable=SC2046
sbatch --job-name="mm-$kind" --output="$logs/%x-%j.out" \
       --export=ALL,MEG_MAMBA_REPO="$REPO",MM_CLUSTER="$cluster",MM_MODULE="$kind" \
       $(job_resources "$kind") ${SBATCH_OPTS:-} \
       "$REPO/slurm/$cluster/job.sbatch" "$@"
