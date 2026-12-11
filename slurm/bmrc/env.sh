# Oxford BMRC settings, sourced by submit.sh and job.sbatch.
export MEG_MAMBA_DATASETS=/well/win-camcan/projects/foundation_modelling/datasets
export MEG_MAMBA_PROJECT=/well/woolrich/users/wlo995/projects/meg-mamba

activate_env() {
    source /apps/eb/el8/2023a/skylake/software/Miniforge3/24.1.2-0/etc/profile.d/conda.sh
    conda activate mamba3
    export PATH="$CONDA_PREFIX/bin:$PATH"   # use the env's own nvcc for the TileLang JIT
}

# Default resources per job type: <sbatch options>
# The MIMO kernel needs sm_80+ (A100 or the L4 on compg047); V100s fail.
job_resources() {
    case $1 in
        prepare)  echo "--partition=short --account=woolrich.prj --cpus-per-task=4 --mem=32G --time=04:00:00" ;;
        train)    echo "--partition=gpu_a100_80gb --account=gpu_woolrich.prj --qos=gpu_bmrc_24hr --gres=gpu:1 --time=24:00:00" ;;
        distill)  echo "--partition=gpu_a100_80gb --account=gpu_woolrich.prj --qos=gpu_bmrc_4hr --gres=gpu:1 --time=04:00:00" ;;
        generate) echo "--partition=gpu_interactive --account=gpu_woolrich.prj --nodelist=compg047 --gres=gpu:l4-24gb:1 --mem-per-gpu=16G --time=06:00:00" ;;
    esac
}
