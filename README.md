# MEG-Mamba

An autoregressive foundation model for tokenized, parcellated MEG.

Preprint: [arXiv:2610.00746](https://arxiv.org/abs/2610.00746)

## Architecture

<div align="center">
    <img src="images/meg-mamba.jpg" width="75%">
</div>

- **Mamba-3 (complex-valued SSM).** Each parcel's token stream is modelled independently by a shared Mamba-3 backbone.
- **Conditioning: channel embedding + session embedding.** Two learned vectors are added to the token embedding at the input: one per parcel and one per session.
- **Two ways to get the session embedding.** In training it is a lookup: one learned vector per session. For sessions that were never trained on, a small Mamba-3 *session encoder* reads 60 s of the session's own tokens instead; it is distilled from the trained lookup with the rest of the model frozen.

```
Inputs   tokens (N, L)    channel_ids (N,)    session_ids (N,)
         N channel-sequences — one parcel's token stream each

Embed                                                  → (N, L, d_model)
         token_emb[tokens]                             token lookup
         + channel_emb[channel_ids]                    per-parcel lookup
         + session_emb[session_ids]                    per-session lookup (trained model)
           or session_proj(session_encoder(reference tokens (N, R)))       distilled model

Backbone   × N_layers, pre-norm residual               → (N, L, d_model)
           h = h + Mamba3-MIMO( RMSNorm(h) )           complex-valued SSM (mimo_rank)
           h = h + SwiGLU-FFN(  RMSNorm(h) )           gated FFN, d_ff ≈ 4·d_model/3

Head       logits = Linear( RMSNorm(h) )               → (N, L, V)
           loss   = next token cross-entropy
```

| Setting | Value |
|---|---|
| n_parcels / vocab | 100 (Schaefer100) / 256 |
| d_model / n_layers | 512 / 4 |
| parameters | 12.43 M |
| d_state / headdim / expand | 64 / 64 / 2 |
| mimo_rank | 4  (kernel requires ≥4) |
| seq_len / loss_start | 1000 (4 s) / 50 |
| channel emb | per-parcel lookup, added to token-emb at input |
| session emb | per-session lookup, added to token-emb at input |
| session encoder | Mamba-3, width 64, 1 layer, mean over time of a 60 s (15,000-token) reference of one parcel, then a linear layer |
| batch_size | channel-sequences/step (= kernel batch rows); 512 |
| precision | bf16 AMP |
| optimizer | AdamW (0.9, 0.95), weight_decay 0.01, grad_clip 1.0 |
| LR schedule | warmup 2000 steps → constant 1e-4 → cosine to zero over the last epoch |
| training | 3 epochs, ~4.3 h on 2× NVIDIA GH200; distillation ~1.9 h on 1× GH200 |

## Setup

The environment is `mamba3` (PyTorch 2.11/cu128, `mamba_ssm` 2.3.2.post1 @ `e9594ce`); see [envs/README.md](envs/README.md):

```bash
bash envs/install_mamba3.sh
conda activate mamba3
pip install -e .          # the meg_mamba package
```

Build on a GPU node. The script works on Linux x86_64 and ARM (aarch64, e.g. GH200 on Isambard-AI).

## Tokenizer

The model works on mu-law tokens. The tokenizer is fixed (nothing is trained): each channel is z-scored over the recording, mu-law companded (mu = 15) over ±5 standard deviations and binned into 256 tokens.

```python
import numpy as np
from meg_mamba import tokenize, detokenize

tokens = tokenize(data)                 # (n_samples, n_parcels) float → uint8
np.save("tokens/sub-01.npy", tokens)

data = detokenize(tokens)               # tokens → standard deviations (bin centres)
data = detokenize(tokens, sample=True)  # or a uniform draw within each bin
```

## Data

A dataset is a directory with one file of tokens per session, `(n_samples, n_parcels)`: either `<session>.npy`, or `<session>.h5` with the array in a dataset called `tokens`. Every session must have the same parcels in the same order.

The sessions are split three ways:

| Sessions | Use |
|---|---|
| unseen | never trained on or validated: the test set, rolled out with the session encoder |
| window | trained on, except one 64 s window each, which is the validation set and what the trained model is rolled out on |
| the rest | trained on in full |

By default 10% of the sessions are unseen and another 10% are window sessions, drawn at random from `--seed`. To choose them, pass `--split` a JSON file with the lists `unseen` and `window` of session names.

The released model is trained on [Cam-CAN](https://cam-can.mrc-cbu.cam.ac.uk/dataset/) resting-state: 621 sessions (one per subject), 96.6 hours at 250 Hz (median 9.3 min/session), with 62 unseen sessions and 62 window sessions. The raw (MaxFiltered) MEG data was preprocessed, source reconstructed, and parcellated onto [Schaefer100](https://osl-dynamics.readthedocs.io/en/latest/parcellations/schaefer100.html) with [osl-dynamics](https://github.com/OHBA-analysis/osl-dynamics) (see [tutorial](https://osl-dynamics.readthedocs.io/en/latest/tutorials_build/0-2_meg_batch_processing.html)), then tokenized.

## Training and generation

```bash
# 1. Train (the defaults are the released recipe); rerun the same command to resume
python -m meg_mamba.train --data tokens/ --out runs/meg-mamba

# 2. Distil the trained session embedding into a session encoder
python -m meg_mamba.distill --teacher runs/meg-mamba --out runs/meg-mamba-encoder

# 3. Generate rollouts: the trained model on its window sessions, the distilled model on the unseen sessions
python -m meg_mamba.generate --run runs/meg-mamba --checkpoint snapshot_e3.pt --out rollouts/trained
python -m meg_mamba.generate --run runs/meg-mamba-encoder --checkpoint distilled.pt --unseen --out rollouts/unseen
```

Multi-GPU training on one node (`--batch-size` is the global batch, split evenly between the GPUs):

```bash
torchrun --standalone --nproc_per_node=2 -m meg_mamba.train -- --data tokens/ --out runs/meg-mamba
```

A run directory holds `model_config.json`, `training_config.json` (the arguments, the session names and the split), `metrics.json` and the checkpoints. To use a model:

```python
from meg_mamba.model import load_model

model = load_model("runs/meg-mamba-encoder/distilled.pt", device="cuda")
```

Each rollout file `<session>_gen.npz` holds the `generated` and `real` tokens of the session's rollout window, `(16000, n_parcels)`: a 4 s prompt of real tokens followed by 60 s. `generated` starts with the prompt.

## Kernel constraints

Practical constraints for the Mamba-3 MIMO kernels (TileLang) on A100 (sm_80), L4 (sm_89) and GH200 (sm_90).

### Hardware

- Ampere+ required: The MIMO kernels run on A100 (sm_80), L4 (sm_89) and GH200 (sm_90).
- Needs nvcc >= 12.8 for the sm_89 JIT.

### Hard constraints

| Constraint | Value we use | Notes |
|---|---|---|
| seq_len % chunk_size == 0 | chunk_size=8 (MIMO), seq_len=1000 | non-MIMO uses 64 |
| mimo_rank >= 4 | 4 | valid ranks are 4/8/16 |
| (expand·d_model/headdim) % 4 == 0 | 2·512/64 = 16 | the "n_heads % 4" rule for the batched step kernel (generation, B>1); violating it mis-aligns state |
| headdim ∈ {32, 64, 128} | 64 | headdim=80 fails at compile (TileLang divide-by-zero) |
| A100 shared-mem ceiling 164 KB | — | mimo_rank=8 at chunk_size=8 exceeds it (needs H100 or chunk_size=4) |
| rows × (length/8) × expand·d_model × d_state < 2^31 per call | — | above it the kernel returns NaN gradients; the session encoder processes its rows in groups to stay under it |

## Project structure

```
meg_mamba/
  tokenizer.py             # mu-law tokenize / detokenize
  model.py                 # MEGMamba, load_model()
  data.py                  # token files, the session split, data loaders
  train.py                 # training on one or several GPUs
  distill.py               # distil the trained session embedding into a session encoder
  generate.py              # rollouts: window sessions, or unseen sessions with the session encoder
  peft.py                  # LoRA / freezing helpers for fine-tuning
envs/                      # install_mamba3.sh + mamba3_requirements.txt (mamba3)
```

## References

- Gu & Dao, "Mamba-3: Selective State Space Models with Complex-Valued State Updates", ICLR 2026. [arXiv:2603.15569](https://arxiv.org/abs/2603.15569)
- Huang et al., "MEG-GPT: A transformer-based foundation model for magnetoencephalography data", Imaging Neuroscience 2026. [arXiv:2510.18080](https://arxiv.org/abs/2510.18080)
