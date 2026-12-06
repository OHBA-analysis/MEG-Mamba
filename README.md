# MEG-Mamba

An autoregressive foundation model for tokenized, parcellated MEG.

Preprint: [arXiv:2610.00746](https://arxiv.org/abs/2610.00746)

## Architecture

<div align="center">
    <img src="images/meg-mamba.jpg" width="75%">
</div>

- **Mamba-3 (complex-valued SSM).**
- **Conditioning: channel embedding + feature-derived session embedding.** Two terms are added to the token embedding at the input: a learned per-parcel channel embedding and a session embedding produced by a small MLP from precomputed per-(session, parcel) token features (unigram + bigram-PCA).

See [weights/meg-mamba](weights/meg-mamba/) for hyperparameters and pretrained model weights.

## Setup

The core environment is `mamba3` (PyTorch 2.11/cu128, `mamba_ssm` @ `316ed60`):

```bash
bash envs/install_mamba3.sh
conda activate mamba3
pip install -e .          # the meg_mamba package
```

The script works on Linux x86_64 and ARM (aarch64, e.g. GH200 on Isambard-AI). Build on a GPU node. Options are listed at the top of [install_mamba3.sh](envs/install_mamba3.sh).

## Loading the model

The released model is `weights/meg-mamba/weights.pt` plus its architecture in `weights/meg-mamba/model_config.json`:

```python
from meg_mamba.models import load_model

model = load_model("weights/meg-mamba/weights.pt")
```

`forward()` also needs a session-embedding feature table (a non-persistent buffer kept out of the checkpoint):

```python
model.set_session_features(torch.tensor(feat[None], dtype=torch.float32))  # (1, n_parcels, F)
```

## Calculating session features

For a session's tokens `(T, n_parcels)`, apply the released transform `weights/meg-mamba/session_feature_transform.npz`:

```python
import numpy as np
from meg_mamba.features import featurize_session

transform = np.load("weights/meg-mamba/session_feature_transform.npz")
feat = featurize_session(tokens, transform)   # (n_parcels, 292) float32
```

Pass `feat` to `model.set_session_features(...)`.

## Tokenizer

The model works on discrete tokens from the [EphysTokenizer](https://github.com/OHBA-analysis/EphysTokenizer) (causal variant): bundled in [weights/meg-mamba/tokenizer](weights/meg-mamba/tokenizer/).

## Data

The model is trained on [Cam-CAN](https://cam-can.mrc-cbu.cam.ac.uk/dataset/) resting-state only: 621 sessions, 96.6 hours at 250 Hz (median 9.3 min/session; 559 train = 87.0 h / 62 held out = 9.6 h). The raw (MaxFiltered) MEG data was preprocessed, source reconstructed, and parcellated onto [Schaefer100](https://osl-dynamics.readthedocs.io/en/latest/parcellations/schaefer100.html) with [osl-dynamics](https://github.com/OHBA-analysis/osl-dynamics) (see [tutorial](https://osl-dynamics.readthedocs.io/en/latest/tutorials_build/0-2_meg_batch_processing.html)), then tokenized (see [tokenizer](weights/meg-mamba/tokenizer/)).

To reproduce this pipeline on your own recordings, follow [Preparing your own data](weights/meg-mamba/tokenizer/README.md#preparing-your-own-data).

## Training and generation

Commands read two root directories from the environment:

| Variable | What |
|---|---|
| `MEG_MAMBA_DATASETS` | dataset releases: `<release>/manifest.csv`, `<release>/<tokenization>/{model,tokenized}/` |
| `MEG_MAMBA_PROJECT` | outputs: `inputs/<name>/`, `runs/<model>/<run>/`, `generated/<model>/<run>/<checkpoint>/` |

```bash
# 1. Inputs for a selection of a release: manifest, frozen held-out sessions, session features
python -m meg_mamba.prepare --release v1 --tokenization etkn_causal --dataset camcan --task rest --name v1-camcan-rest

# 2. Train (defaults are the released recipe); rerun the same command to resume
python -m meg_mamba.train --model meg-mamba --inputs v1-camcan-rest --run v1-rest

# 3. Generate rollouts for the held-out sessions
python -m meg_mamba.generate --model meg-mamba --run v1-rest --checkpoint snapshot_e3.pt
```

MEG-Mamba-2 (`--model meg-mamba-2`) trains on joint `(T, n_parcels)` windows; its defaults are a global batch
of 128 windows for 4 GPUs. `prepare --token-file` writes all tokens to one file that the training processes
memory-map. Multi-GPU training on one node:

```bash
python -m meg_mamba.prepare --release v2 --tokenization mulaw --split train,val --holdout-split val \
    --feature-bins 64 --token-file --name v2-mulaw
torchrun --standalone --nproc_per_node=4 -m meg_mamba.train -- --model meg-mamba-2 --inputs v2-mulaw --run v1 \
    --epochs 8 --max-steps-per-epoch 1730
```

The `--` stops torchrun reading the training options (it would take `--run` for its own `--run-path`).
`--batch-size` is the global batch, split evenly between the GPUs. With `--max-steps-per-epoch`, epochs are
consecutive chunks of back-to-back shuffled passes (here 8 quarter-pass epochs, one snapshot each).

For tokens that are ordered amplitude bins (mu-law), `--head dmol --n-mix 10` replaces the softmax over the
tokens with a discretized mixture of logistics ([dmol.py](meg_mamba/dmol.py)): the model predicts `n_mix`
logistic distributions over the amplitude axis and a token's probability is their mass over its bin. The loss
is still the cross-entropy over the same tokens, so it compares directly with the softmax head's.

`--no-session-embedding` builds MEG-Mamba without the session embedding, so it is conditioned on the context
alone; pair it with a longer `--seq-len` (e.g. 15000, 60 s). For such models, `generate --n-burn-in N` generates N
extra steps after the context and marks them for dropping, so the evaluated rollout has no real data within the
training window (e.g. `--n-context 15000 --n-burn-in 15000 --n-generate 15000`).

Each run records its arguments, inputs and the repo branch/commit (`training_config.json`, `launches.jsonl`).

On a Slurm cluster, `slurm/submit.sh <cluster> {prepare|train|generate} ...` sets the roots and resources from `slurm/<cluster>/env.sh` (Isambard-AI and Oxford BMRC are provided) and writes the job log next to the outputs. See the header of [submit.sh](slurm/submit.sh).

## Kernel constraints

Practical constraints for the Mamba-3 MIMO kernels (TileLang) on A100 (sm_80) and L4 (sm_89).

### Hardware

- Ampere+ required: The MIMO kernels run on A100 (sm_80) and L4 (sm_89).
- Needs nvcc >= 12.8 for the sm_89 JIT.

### Hard constraints

| Constraint | Value we use | Notes |
|---|---|---|
| seq_len % chunk_size == 0 | chunk_size=8 (MIMO), seq_len=1000 | non-MIMO uses 64 |
| mimo_rank >= 4 | 4 | valid ranks are 4/8/16 |
| (expand·d_model/headdim) % 4 == 0 | 2·256/64 = 8 | the "n_heads % 4" rule for the batched step kernel (generation, B>1); violating it mis-aligns state |
| headdim ∈ {32, 64, 128} | 64 | headdim=80 fails at compile (TileLang divide-by-zero) |
| A100 shared-mem ceiling 164 KB | — | mimo_rank=8 at chunk_size=8 exceeds it (needs H100 or chunk_size=4) |

## Project structure

```
meg_mamba/
  models/meg_mamba.py      # MEGMamba (+ its arguments and training defaults)
  models/meg_mamba_2.py    # MEGMamba2: private per-parcel path + shared latent stream
  models/__init__.py       # model registry, load_model()
  prepare.py               # build inputs: manifest, held-out sessions, session features
  features.py              # per-(session, parcel) token features; featurize_session()
  data.py                  # per-channel / joint datasets + dataloaders (optionally memory-mapped tokens)
  train.py                 # training on one or several GPUs (bf16 AMP, warmup → constant / cosine / WSD LR, resume)
  generate.py              # AR generation on held-out sessions
  peft.py                  # LoRA / freezing helpers for fine-tuning
  paths.py                 # the dataset and project roots
weights/meg-mamba/         # released model: weights.pt, configs, metrics, session-feature transform, tokenizer/
slurm/                     # submit.sh + per-cluster settings (isambard/, bmrc/)
envs/                      # install_mamba3.sh (mamba3)
```

## References

- Gu & Dao, "Mamba-3: Selective State Space Models with Complex-Valued State Updates", ICLR 2026. [arXiv:2603.15569](https://arxiv.org/abs/2603.15569)
- Huang et al., "MEG-GPT: A transformer-based foundation model for magnetoencephalography data", Imaging Neuroscience 2026. [arXiv:2510.18080](https://arxiv.org/abs/2510.18080)
