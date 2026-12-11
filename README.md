# MEG-Mamba

An autoregressive foundation model for tokenized, parcellated MEG.

Preprint: [arXiv:2610.00746](https://arxiv.org/abs/2610.00746)

## Architecture

<div align="center">
    <img src="images/meg-mamba.jpg" width="75%">
</div>

MEG-Mamba predicts the next token of one parcel's time course. Every parcel is modelled independently by the same network, a Mamba-3 (complex-valued state-space) stack. Two vectors added to the token embedding tell the network which parcel and which session it is looking at: a **channel embedding** and a **session embedding**.

```
Inputs   tokens (N, L)    channel_ids (N,)    session embedding (N, d_model)
         N channel-sequences — one parcel's token stream each

Embed                                                  → (N, L, d_model)
         token_emb[tokens]                             one vector per token
         + channel_emb[channel_ids]                    one learned vector per parcel
         + session embedding                           one vector per session

Backbone   × n_layers, pre-norm residual               → (N, L, d_model)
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
| batch_size | channel-sequences/step (= kernel batch rows); 512 |
| precision | bf16 AMP |
| optimizer | AdamW (0.9, 0.95), weight_decay 0.01, grad_clip 1.0 |
| LR schedule | warmup 2000 steps → constant 1e-4 → cosine to zero over the last epoch |
| training | 3 epochs, ~4.3 h on 2× NVIDIA GH200 |

### Session embedding

The session embedding is one `d_model` vector per session.

- **Sessions in the training data:** the vector is learned with the model (`session_emb`, one row per session).
- **Any other session:** a small **session encoder** computes the vector from the session's own data. It reads 60 s (15,000 tokens) of one parcel and returns the session embedding for that parcel's sequences. It is trained after the model, to reproduce the learned vectors of the training sessions; the model is not changed.

```
Session encoder   reference tokens (N, R) → session embedding (N, d_model)
                  token_emb → 1 × [ Mamba-3 + FFN ] (width 64) → RMSNorm → mean over time → Linear
```

| Setting | Value |
|---|---|
| width / n_layers / headdim | 64 / 1 / 32 |
| parameters | 0.13 M |
| reference | 15,000 tokens (60 s) of one parcel; several stretches of a session are averaged |
| training | mean squared error to the learned session embeddings, 15,000 steps of 256 (session, parcel) pairs, AdamW, LR 3e-4 with 500 warmup steps then cosine to zero, ~1.9 h on 1× GH200 |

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
from meg_mamba import tokenize, detokenize

tokens = tokenize(data)                 # (n_samples, n_parcels) float → uint8
data = detokenize(tokens)               # tokens → float, in standard deviations
```

## Data

### Format

A folder with one file per session, `<session>.h5`, holding the session's tokens in a dataset called `tokens` of shape `(n_samples, n_parcels)`:

```python
import h5py

with h5py.File("tokens/sub-01.h5", "w") as f:
    f.create_dataset("tokens", data=tokens)
```

Every session must have the same parcels in the same order.

### Train, validation and test

Two parts of the data are held out of training:

| Held out | How much | What it tests |
|---|---|---|
| **Test sessions**: whole sessions | 10% of the sessions | new sessions. The model has no learned session embedding for them, so it comes from the session encoder |
| **Validation windows**: one 64 s stretch from each of some other sessions | another 10% of the sessions | sessions in the training data. The rest of each of these sessions is trained on, so the model has a learned session embedding for it |

All other data is trained on. The validation loss during training is computed on the validation windows, and rollouts are generated for the validation windows and for a 64 s stretch of each test session.

The sessions are picked at random (`--seed`). To pick them yourself, pass `--split split.json`:

```json
{"test": ["sub-01", "sub-02"], "validation": ["sub-03", "sub-04"]}
```

### Released model

Trained on [Cam-CAN](https://cam-can.mrc-cbu.cam.ac.uk/dataset/) resting-state MEG: 621 sessions (one per subject), 96.6 hours at 250 Hz, of which 62 are test sessions and 62 have a validation window. The raw (MaxFiltered) data was preprocessed, source reconstructed and parcellated onto [Schaefer100](https://osl-dynamics.readthedocs.io/en/latest/parcellations/schaefer100.html) with [osl-dynamics](https://github.com/OHBA-analysis/osl-dynamics) (see [tutorial](https://osl-dynamics.readthedocs.io/en/latest/tutorials_build/0-2_meg_batch_processing.html)), then tokenized.

## Training and generation

```bash
# 1. Train the model (the defaults are the released recipe); rerun the same command to resume
python -m meg_mamba.train --data tokens/ --out runs/meg-mamba

# 2. Train its session encoder
python -m meg_mamba.distill --run runs/meg-mamba

# 3. Generate rollouts: of the validation windows, and of the test sessions
python -m meg_mamba.generate --run runs/meg-mamba --out rollouts/validation
python -m meg_mamba.generate --run runs/meg-mamba --test --out rollouts/test
```

Multi-GPU training on one node (`--batch-size` is the global batch, split evenly between the GPUs):

```bash
torchrun --standalone --nproc_per_node=2 -m meg_mamba.train -- --data tokens/ --out runs/meg-mamba
```

A run directory holds the model (`model_config.json`, `latest.pt` and one `snapshot_e<N>.pt` per epoch), its session encoder (`session_encoder_config.json`, `session_encoder.pt`), `training_config.json` (the arguments, the session names and the split) and the metrics. To use them:

```python
from meg_mamba.model import load_model, load_session_encoder

model = load_model("runs/meg-mamba/latest.pt", device="cuda")
encoder = load_session_encoder("runs/meg-mamba", device="cuda")

# A session from the training data: its index in the sorted session names
logits = model(tokens, channel_ids, session_ids)

# Any other session: reference (n_parcels, 15000) tokens of the session, one row per parcel
session_embedding = encoder(reference)                # (n_parcels, d_model)
logits = model(tokens, channel_ids, session_embedding=session_embedding[channel_ids])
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
  model.py                 # MEGMamba, SessionEncoder, load_model(), load_session_encoder()
  data.py                  # token files, the session split, data loaders
  train.py                 # training on one or several GPUs
  distill.py               # train the session encoder of a trained model
  generate.py              # rollouts: validation windows, or test sessions via the session encoder
  peft.py                  # LoRA / freezing helpers for fine-tuning
envs/                      # install_mamba3.sh + mamba3_requirements.txt (mamba3)
```

## References

- Gu & Dao, "Mamba-3: Selective State Space Models with Complex-Valued State Updates", ICLR 2026. [arXiv:2603.15569](https://arxiv.org/abs/2603.15569)
- Huang et al., "MEG-GPT: A transformer-based foundation model for magnetoencephalography data", Imaging Neuroscience 2026. [arXiv:2510.18080](https://arxiv.org/abs/2510.18080)
