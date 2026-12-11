# MEG-Mamba

An autoregressive foundation model for tokenized, parcellated MEG.

Preprint: [arXiv:2610.00746](https://arxiv.org/abs/2610.00746)

## Architecture

<div align="center">
    <img src="images/meg-mamba.jpg" width="75%">
</div>

- **Mamba-3 (complex-valued SSM).** Each parcel's token stream is modelled independently by a shared Mamba-3 backbone.
- **Conditioning: channel embedding + session embedding.** Two terms are added to the token embedding at the input: a learned per-parcel channel embedding and a session embedding produced by a small MLP.
- **Two ways to get the session embedding.** In training, the MLP reads a learned vector per session and a learned vector per parcel (a lookup). For sessions that were never trained on, a small Mamba-3 *session encoder* reads 60 s of the session's own tokens instead; it is distilled from the trained lookup with the rest of the model frozen.

```
Inputs   tokens (N, L)    channel_ids (N,)    session_ids (N,)
         N channel-sequences — one parcel's token stream each

Embed                                                  → (N, L, d_model)
         token_emb[tokens]                             token lookup
         + channel_emb[channel_ids]                    per-parcel lookup
         + sess_emb_mlp([session_table[sid], session_parcel_emb[cid]])     trained model
           or sess_emb_mlp(session_encoder(reference tokens (N, R)))       distilled model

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
| parameters | 12.26 M |
| d_state / headdim / expand | 64 / 64 / 2 |
| mimo_rank | 4  (kernel requires ≥4) |
| seq_len / loss_start | 1000 (4 s) / 50 |
| channel emb | per-parcel lookup, added to token-emb at input |
| session emb | MLP (hidden 128) over a 64-number session vector and a 64-number parcel vector, added to token-emb |
| session encoder | Mamba-3, width 64, 1 layer, mean over time of a 60 s (15,000-token) reference |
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

The model works on mu-law tokens: each parcel time course is z-scored over the session, clipped at 5 standard deviations, mu-law companded (mu = 15) and binned into 256 levels.

## Data

The model is trained on [Cam-CAN](https://cam-can.mrc-cbu.cam.ac.uk/dataset/) resting-state only: 621 sessions (one per subject), 96.6 hours at 250 Hz (median 9.3 min/session). The raw (MaxFiltered) MEG data was preprocessed, source reconstructed, and parcellated onto [Schaefer100](https://osl-dynamics.readthedocs.io/en/latest/parcellations/schaefer100.html) with [osl-dynamics](https://github.com/OHBA-analysis/osl-dynamics) (see [tutorial](https://osl-dynamics.readthedocs.io/en/latest/tutorials_build/0-2_meg_batch_processing.html)), then tokenized.

The sessions are split three ways:

| Sessions | Use |
|---|---|
| 62 held out (`holdout_sessions.json`) | never trained on or validated: the test set, rolled out with the session encoder |
| 62 window sessions | trained on, except one 64 s window each, which is the validation set and what the trained model is rolled out on |
| 497 others | trained on in full |

## Training and generation

Commands read two root directories from the environment:

| Variable | What |
|---|---|
| `MEG_MAMBA_DATASETS` | dataset releases: `<release>/manifest.csv`, `<release>/<tokenization>/{model,tokenized}/` |
| `MEG_MAMBA_PROJECT` | outputs: `inputs/<name>/`, `runs/<model>/<run>/`, `generated/<model>/<run>/<checkpoint>/` |

```bash
# 1. Inputs for a selection of a release: manifest and frozen held-out sessions
python -m meg_mamba.prepare --release v1 --tokenization mulaw --dataset camcan --task rest --name v1-mulaw-camcan-rest

# 2. Train (defaults are the released recipe); rerun the same command to resume
python -m meg_mamba.train --model meg-mamba --inputs v1-mulaw-camcan-rest --run mulaw

# 3. Distil the trained session embedding into a session encoder
python -m meg_mamba.distill --model meg-mamba --teacher mulaw --run mulaw-encoder

# 4. Generate rollouts: the trained model on its window sessions, the distilled model on the unseen sessions
python -m meg_mamba.generate --model meg-mamba --run mulaw --checkpoint snapshot_e3.pt
python -m meg_mamba.generate --model meg-mamba --run mulaw-encoder --checkpoint distilled.pt --unseen
```

Multi-GPU training on one node:

```bash
torchrun --standalone --nproc_per_node=2 -m meg_mamba.train -- --model meg-mamba --inputs v1-mulaw-camcan-rest \
    --run mulaw
```

The `--` stops torchrun reading the training options (it would take `--run` for its own `--run-path`).
`--batch-size` is the global batch, split evenly between the GPUs. With `--max-steps-per-epoch`, epochs are
consecutive chunks of back-to-back shuffled passes (e.g. 8 quarter-pass epochs, one snapshot each).

Each run records its arguments, inputs and the repo branch/commit (`training_config.json`, `launches.jsonl`).

On a Slurm cluster, `slurm/submit.sh <cluster> {prepare|train|generate|distill} ...` sets the roots and resources from `slurm/<cluster>/env.sh` (Isambard-AI and Oxford BMRC are provided) and writes the job log next to the outputs. See the header of [submit.sh](slurm/submit.sh).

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
  models/meg_mamba.py      # MEGMamba (+ its arguments and training defaults)
  models/__init__.py       # model registry, load_model()
  prepare.py               # build inputs: manifest, held-out sessions
  data.py                  # per-channel dataset + dataloaders
  train.py                 # training on one or several GPUs (bf16 AMP, warmup → constant / cosine / WSD LR, resume)
  distill.py               # distil the trained session embedding into a session encoder
  generate.py              # AR generation: window sessions, or unseen sessions with the session encoder
  peft.py                  # LoRA / freezing helpers for fine-tuning
  paths.py                 # the dataset and project roots
slurm/                     # submit.sh + per-cluster settings (isambard/, bmrc/)
envs/                      # install_mamba3.sh + mamba3_requirements.txt (mamba3)
```

## References

- Gu & Dao, "Mamba-3: Selective State Space Models with Complex-Valued State Updates", ICLR 2026. [arXiv:2603.15569](https://arxiv.org/abs/2603.15569)
- Huang et al., "MEG-GPT: A transformer-based foundation model for magnetoencephalography data", Imaging Neuroscience 2026. [arXiv:2510.18080](https://arxiv.org/abs/2510.18080)
