# Environment

MEG-Mamba runs in the `mamba3` conda env, built by [install_mamba3.sh](install_mamba3.sh) on a GPU node (about 20 min):

```bash
bash envs/install_mamba3.sh
conda activate mamba3
pip install -e .          # the meg_mamba package
```

| Package | Version |
|---|---|
| Python | 3.10 (CPython) |
| CUDA compiler (conda `cuda-nvcc`) | 12.8, with its own gcc 13 |
| PyTorch | 2.11.0+cu128 |
| [mamba_ssm](https://github.com/state-spaces/mamba/tree/e9594ce1c732d97440f0332fdc43170a2294dbfa) | 2.3.2.post1, commit e9594ce, compiled here |
| causal-conv1d | 1.7.0, compiled here |
| everything else | pinned in [mamba3_requirements.txt](mamba3_requirements.txt) |

The script installs every package with `pip --no-deps`. Don't let pip resolve dependencies in this env: it replaces torch with a CUDA 13 build and adds CUDA 13 libraries.

Works on Linux x86_64 and ARM (aarch64). Built for A100 (sm_80), L4 (sm_89) and GH200 (sm_90).

`training_config.json` records the mamba_ssm version a model was trained with, and `load_model` refuses a checkpoint trained with another version: Mamba-3's decay activation changed between versions, so the same weights give a different model.

## In Slurm jobs

`slurm/submit.sh` activates the env through `slurm/<cluster>/env.sh`. In your own job scripts:

```bash
# Oxford BMRC
source /apps/eb/el8/2023a/skylake/software/Miniforge3/24.1.2-0/etc/profile.d/conda.sh
conda activate mamba3
export PATH="$CONDA_PREFIX/bin:$PATH"   # the env's own nvcc for the TileLang JIT

# Isambard-AI
source ~/packages/miniforge3/bin/activate
conda activate mamba3
```

No `module load` is needed on either.
