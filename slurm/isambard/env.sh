# Isambard-AI (GH200, aarch64) settings, sourced by submit.sh and job.sbatch.
export MEG_MAMBA_DATASETS=/projects/u6aeb/datasets              # dataset releases
export MEG_MAMBA_PROJECT=/projects/u6aeb/cgohil/meg-mamba       # inputs/ runs/ generated/

activate_env() {
    source ~/packages/miniforge3/bin/activate
    conda activate mamba3
}

# Default resources per job type: <sbatch options>
job_resources() {
    case $1 in
        prepare)  echo "--gpus=1 --time=02:00:00" ;;   # no CPU-only partition; 1 GPU brings 72 CPUs + ~115 GB
        train)    echo "--gpus=1 --time=24:00:00" ;;
        generate) echo "--gpus=1 --time=04:00:00" ;;
        distill)  echo "--gpus=1 --time=04:00:00" ;;
    esac
}
