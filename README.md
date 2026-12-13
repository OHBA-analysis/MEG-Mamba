# MEG-Mamba

An autoregressive foundation model for tokenized, parcellated MEG.

Preprint: [arXiv:2610.00746](https://arxiv.org/abs/2610.00746)

The model released here is an updated version of the one in the preprint.

## Architecture

<div align="center">
    <img src="images/meg-mamba.png" width="75%">
</div>

MEG-Mamba predicts the next token of one parcel's time course. Every parcel is modelled independently by the same network, a Mamba-3 (complex-valued state-space) stack. Two short vectors tell the network which parcel and which session it is looking at: a **parcel embedding** and a **session embedding**. An MLP combines them into one vector, which is added to the token embedding at every time step.

```
Inputs   tokens (N, L)    channel_ids (N,)    session embedding (N, d_emb)
         N parcel-sequences — one parcel's token stream each

Embed                                                  → (N, L, d_model)
         token_emb[tokens]                             one vector per token
         + MLP([ channel_emb[channel_ids],             one learned vector per parcel
                 session embedding ])                  one vector per session
                                                       (Linear → GELU → Linear)

Backbone   × n_layers, pre-norm residual               → (N, L, d_model)
           h = h + Mamba3-MIMO( RMSNorm(h) )           complex-valued SSM (mimo_rank)
           h = h + SwiGLU-FFN(  RMSNorm(h) )           gated FFN, d_ff ≈ 4·d_model/3

Head       logits = Linear( RMSNorm(h) )               → (N, L, V)
           loss   = next token cross-entropy
```

| Setting | Value |
|---|---|
| n_parcels / vocab | 100 (Schaefer100) / 256 |
| d_model / n_layers | 256 / 4 |
| d_emb (parcel and session embeddings) | 32 |
| parameters | 3.48 M |
| d_state / headdim / expand | 64 / 64 / 2 |
| mimo_rank | 4  (kernel requires ≥4) |
| seq_len / loss_start | 1000 (4 s) / 50 |
| batch_size | parcel-sequences/step (= kernel batch rows); 512 |
| precision | bf16 AMP |
| optimizer | AdamW (0.9, 0.95), weight_decay 0.01, grad_clip 1.0 |
| LR schedule | warmup 2000 steps → constant 1e-4 → cosine to zero over the last epoch |
| training | 3 epochs |

### Session embedding

The session embedding is one vector of 32 numbers (`d_emb`) per session.

- **Sessions in the training data:** the vector is learned with the model (`session_emb`, one row per session trained on; test sessions have no row).
- **Any other session:** a small convolutional **session encoder** computes the vector from the session's own data, reading all its parcels. It is trained after the model, to reproduce the learned vectors of the training sessions; the model is not changed.

```
Session encoder   reference tokens (S, P, R) → session embedding (S, d_emb)
                  token_emb + parcel embedding → 4 × [ LayerNorm, strided Conv1d, GELU ]
                  → LayerNorm → mean over time and parcels → Linear
```

| Setting | Value |
|---|---|
| width / kernel / strides | 64 / 9 / 4, 4, 2, 1 |
| parameters | 0.17 M |
| reference | stretches of 15,000 tokens (60 s) of all parcels, averaged over the session |
| training | mean squared error to the learned session embeddings, 5,000 steps of 32 sessions × 16 random parcels, AdamW, LR 3e-4 with 200 warmup steps then cosine to zero, ~10 min on 1× GH200 |

## MEG-Mamba-2

MEG-Mamba-2 (`--model meg-mamba-2`) models all the parcels of a session together, to generate data with realistic connectivity. The current version is MEG-Mamba-2.1, described here. It is work in progress: no trained model is released.

Two paths add up. The **private path** models each parcel from its own past, like MEG-Mamba, with the same weights for every parcel. The **coupling path** compresses the private features of all the parcels into one latent vector per time step, models the latent over time, and reads it out to every parcel as a residual.

```
Inputs       tokens (B, L, C)    session embedding s (B, d_emb)

Private in   h_c = token_emb[x_c] + P·s                         → (B·C, L, d_private)
             × n_private_in   [ Mamba-3 + FFN ]
Encoder      g = Σ_c E_c·RMSNorm(h_c) + Q·s                     → (B, L, d_model)
Latent       × n_layers       [ Mamba-3 + FFN ], RMSNorm
Read-out     r_c = W_c·( g ⊙ (1 + G·s) )                        → (B·C, L, d_private)
Private out  u_c = h_c + r_c
             × n_private_out  [ Mamba-3 + FFN ]
Head         logits = Linear( RMSNorm(u_c) )                    → (B, L, C, V)
```

There is no parcel embedding: only the encoder and read-out weights (`E_c`, `W_c`, one matrix per parcel) tell the parcels apart. `W` and `G` start at zero, so training starts from a model with no coupling. With `--parcel-emb` the private path has MEG-Mamba's input instead (`h_c = token_emb[x_c] + MLP(parcel_emb[c], s)`) and the session embedding does not enter the coupling path (`g = Σ_c E_c·RMSNorm(h_c)`, `r_c = W_c·g`), so training starts from MEG-Mamba; `--private-layers` sets `n_private_in` and `n_private_out`. Each time step samples one token per parcel, independently given the past of all the parcels.

| Setting | Value |
|---|---|
| n_parcels / vocab | 54 (DK54) / 256 |
| d_private / d_model | 256 / 1024 |
| n_private_in / n_layers / n_private_out | 1 / 4 / 1 |
| d_emb (session embedding) | 64 |
| parameters | 75.4 M with 6,196 sessions trained on |
| batch_size | 32 windows of all the parcels |

Everything else (context, optimizer, learning rate schedule, session encoder) is as for MEG-Mamba. `distill` and `generate` take a MEG-Mamba-2 run in the same way.

## Setup

The environment is `mamba3` (PyTorch 2.11/cu128, `mamba_ssm` 2.3.2.post1 @ `e9594ce`); see [envs/README.md](envs/README.md):

```bash
bash envs/install_mamba3.sh
conda activate mamba3
pip install -e .          # the meg_mamba package
```

Build on a GPU node. The script works on Linux x86_64 and ARM (aarch64, e.g. GH200 on Isambard-AI).

## Tokenizer

The model works on mu-law tokens. The tokenizer is fixed (nothing is trained): each parcel is z-scored over the recording, mu-law companded (mu = 15) over ±5 standard deviations and binned into 256 tokens.

```python
import numpy as np

from meg_mamba import tokenize, detokenize

tokens = tokenize(data)                 # (n_samples, n_parcels) float → uint8
data = detokenize(tokens)               # tokens → float, in standard deviations

np.save("tokens/sub-01.npy", tokens)    # one file per session
```

## Data

Training reads a folder of token files, one `<session>.npy` per session, `(n_samples, n_parcels)`. Every session must have the same parcels in the same order.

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

## Using the released model

The released model and its session encoder are in `weights/`. They work on any recording prepared in the same way: the 100 Schaefer100 parcels, in the atlas order, at 250 Hz. This gives the recording's session embedding and continues its first 4 s for 60 s:

```python
import torch

from meg_mamba import detokenize, tokenize
from meg_mamba.generate import encode_session, generate, reference_pieces
from meg_mamba.model import load_model, load_session_encoder

model = load_model("weights/model.pt", device="cuda")
encoder = load_session_encoder("weights", device="cuda")

tokens = tokenize(data)                                           # data: (n_samples, 100)

# Session embedding: the mean over the 60 s stretches of the recording
pieces = reference_pieces(len(tokens), None, 15000, encoder.receptive_field)
session_embedding = encode_session(encoder, tokens, pieces)       # (32,)

generated = generate(
    model,
    torch.from_numpy(tokens[:1000].T.copy()),                     # 4 s prompt, (100, 1000)
    torch.arange(100),
    n_generate=15000,
    session_embedding=session_embedding.expand(100, -1),
)                                                                 # (100, 16000), starts with the prompt
signal = detokenize(generated.T.cpu().numpy())                    # (16000, 100), in standard deviations
```

`weights/` does not include the learned session embeddings of the Cam-CAN participants, so the session embedding always comes from the session encoder.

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
import json

import torch

from meg_mamba.data import session_rows
from meg_mamba.model import load_model, load_session_encoder

model = load_model("runs/meg-mamba/latest.pt", device="cuda")
encoder = load_session_encoder("runs/meg-mamba", device="cuda")

# A session from the training data: its row of learned session embeddings
config = json.load(open("runs/meg-mamba/training_config.json"))
row = session_rows(config, model.session_emb.num_embeddings)["sub-03"]
session_ids = torch.full((len(tokens),), row, device="cuda")
logits = model(tokens, channel_ids, session_ids)

# Any other session: reference (1, n_parcels, 15000) tokens of the session
session_embedding = encoder(reference, torch.arange(n_parcels, device="cuda")[None])    # (1, d_emb)
logits = model(tokens, channel_ids, session_embedding=session_embedding.expand(len(tokens), -1))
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
| (expand·d_model/headdim) % 4 == 0 | 2·256/64 = 8 | the "n_heads % 4" rule for the batched step kernel (generation, B>1); violating it mis-aligns state |
| headdim ∈ {32, 64, 128} | 64 | headdim=80 fails at compile (TileLang divide-by-zero) |
| A100 shared-mem ceiling 164 KB | — | mimo_rank=8 at chunk_size=8 exceeds it (needs H100 or chunk_size=4) |
| rows × (length/8) × expand·d_model × d_state < 2^31 per call | — | above it the kernel returns NaN gradients |

## Project structure

```
meg_mamba/
  tokenizer.py             # mu-law tokenize / detokenize
  model.py                 # MEGMamba, MEGMamba2, SessionEncoder, load_model(), load_session_encoder()
  data.py                  # token files, the session split, data loaders
  train.py                 # training on one or several GPUs
  distill.py               # train the session encoder of a trained model
  generate.py              # rollouts: validation windows, or test sessions via the session encoder
  peft.py                  # LoRA / freezing helpers for fine-tuning
weights/                   # the released model and its session encoder
envs/                      # install_mamba3.sh + mamba3_requirements.txt (mamba3)
```

## References

- Gu & Dao, "Mamba-3: Selective State Space Models with Complex-Valued State Updates", ICLR 2026. [arXiv:2603.15569](https://arxiv.org/abs/2603.15569)
- Huang et al., "MEG-GPT: A transformer-based foundation model for magnetoencephalography data", Imaging Neuroscience 2026. [arXiv:2510.18080](https://arxiv.org/abs/2510.18080)
