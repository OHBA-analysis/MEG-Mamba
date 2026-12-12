"""MEG-Mamba: an autoregressive model for tokenized MEG.

Each parcel is modelled independently by a shared Mamba-3 backbone. Two short vectors
of length ``d_emb`` tell it what it is looking at: a learned **parcel embedding** (one
per parcel) and a **session embedding** (one per session). An MLP combines the two into
one vector, which is added to the token embedding at every time step.

    tokens (N, L)  +  channel_ids (N,)  +  session embedding (N, d_emb)
      → token_emb[tokens] + MLP([channel_emb[channel_ids], session embedding])   (N, L, d_model)
      → [ Mamba-3 (MIMO) + SwiGLU FFN, RMSNorm, residual ] * n_layers      (N, L, d_model)
      → final RMSNorm → Linear head                                        (N, L, V) logits

The session embedding of a session the model was trained on is a learned vector
(``session_emb``, indexed by ``session_ids``). For any other session, ``SessionEncoder``
computes it from the session's own tokens; it is trained after the model
(``distill.py``) to give the learned vectors.

``load_model`` and ``load_session_encoder`` load the two from a run directory.
"""

import json
import math
from pathlib import Path

import mamba_ssm
import torch
import torch.nn as nn
import torch.nn.functional as F

from mamba_ssm import Mamba3
from mamba_ssm.ops.triton.layer_norm import RMSNorm

# Upstream Mamba3.step() expects 2D (B, D) input but forward() passes 3D
# (B, 1, D); patch it to squeeze/unsqueeze so single-step generation works.
_original_mamba3_step = Mamba3.step


def _patched_mamba3_step(self, u, *args, **kwargs):
    squeeze = u.dim() == 3
    if squeeze:
        u = u.squeeze(1)
    out = _original_mamba3_step(self, u, *args, **kwargs)
    if squeeze:
        out = (
            (out[0].unsqueeze(1),) + out[1:]
            if isinstance(out, tuple)
            else out.unsqueeze(1)
        )
    return out


Mamba3.step = _patched_mamba3_step


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward block (Llama/PaLM-style gated FFN).

    out = W_out( SiLU(a) * b ),  where (a, b) = W_gate(x).chunk(2).
    With d_ff ≈ 4·d_model/3, params match a standard 2·d_model GELU FFN.
    """

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w_gate = nn.Linear(d_model, 2 * d_ff)
        self.w_out = nn.Linear(d_ff, d_model)

    def forward(self, x):
        a, b = self.w_gate(x).chunk(2, dim=-1)
        return self.w_out(F.silu(a) * b)


class SessionEncoder(nn.Module):
    """Session embedding of a session from its own tokens, for sessions the model was
    not trained on: strided 1-D convolutions on each parcel, then a mean over time and
    parcels.

    tokens (S, P, R): R tokens of P parcels per session, channel_ids (S, P) → token
    embedding + parcel embedding → [LayerNorm, Conv1d, GELU] per entry of ``strides`` →
    LayerNorm → mean over time and parcels → Linear, plus ``offset`` → (S, d_emb).
    With the defaults each output position sees 425 tokens (1.7 s at 250 Hz) and there is
    one every 32 tokens. The convolutions have no padding.

    Args:
        d_emb: size of the session embedding (the model's ``d_emb``).
        width, kernel, strides: channels, kernel size and stride of each convolution.
    """

    def __init__(self, n_parcels=100, vocab_size=256, d_emb=32, width=64, kernel=9, strides=(4, 4, 2, 1)):
        super().__init__()
        self.config = dict(n_parcels=n_parcels, vocab_size=vocab_size, d_emb=d_emb, width=width,
                           kernel=kernel, strides=list(strides))
        self.token_emb = nn.Embedding(vocab_size, width)
        self.channel_emb = nn.Embedding(n_parcels, width)
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in strides])
        self.convs = nn.ModuleList([nn.Conv1d(width, width, kernel, stride=stride) for stride in strides])
        self.final_norm = nn.LayerNorm(width)
        self.proj = nn.Linear(width, d_emb)
        # Mean of the model's learned session embeddings (set by distill.py).
        self.register_buffer("offset", torch.zeros(d_emb))
        self.receptive_field, step = 1, 1  # in tokens
        for stride in strides:
            self.receptive_field += (kernel - 1) * step
            step *= stride
        with torch.no_grad():
            nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.channel_emb.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.proj.bias)

    def forward(self, tokens, channel_ids):
        """tokens (S, P, R) int, channel_ids (S, P) int → session embedding (S, d_emb).
        With several stretches of a session, average their embeddings."""
        S, P, R = tokens.shape
        if R < self.receptive_field:
            raise ValueError(f"reference length ({R}) must be >= {self.receptive_field}")
        h = self.token_emb(tokens.reshape(S * P, R).long()) + self.channel_emb(channel_ids.reshape(-1, 1))
        for norm, conv in zip(self.norms, self.convs):
            h = F.gelu(conv(norm(h).transpose(1, 2))).transpose(1, 2)
        summary = self.final_norm(h).mean(dim=1).reshape(S, P, -1).mean(dim=1)
        return self.proj(summary).float() + self.offset


class MEGMamba(nn.Module):
    """MEG-Mamba."""

    def __init__(
        self,
        n_sessions,
        n_parcels=100,
        vocab_size=256,
        d_model=256,
        d_emb=32,
        n_layers=4,
        d_state=64,
        expand=2,
        headdim=64,
        mimo_rank=4,
        is_outproj_norm=True,
        loss_start=50,
    ):
        super().__init__()
        self.config = dict(
            n_sessions=n_sessions, n_parcels=n_parcels, vocab_size=vocab_size, d_model=d_model,
            d_emb=d_emb, n_layers=n_layers, d_state=d_state, expand=expand, headdim=headdim,
            mimo_rank=mimo_rank, is_outproj_norm=is_outproj_norm, loss_start=loss_start)
        self.n_parcels = n_parcels
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_emb = d_emb
        self.n_layers = n_layers
        self.loss_start = loss_start

        # Embeddings
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.channel_emb = nn.Embedding(n_parcels, d_emb)
        self.session_emb = nn.Embedding(n_sessions, d_emb)
        self.emb_mlp = nn.Sequential(nn.Linear(2 * d_emb, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        # Backbone: Mamba-3 (MIMO) + SwiGLU FFN, pre-norm residual
        self.mamba_norms = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.mamba_blocks = nn.ModuleList(
            [
                Mamba3(
                    d_model=d_model,
                    d_state=d_state,
                    headdim=headdim,
                    expand=expand,
                    is_mimo=True,
                    mimo_rank=mimo_rank,
                    is_outproj_norm=is_outproj_norm,
                    chunk_size=8,  # for MIMO kernel, see README "Kernel constraints"
                    layer_idx=i,
                    n_layer=n_layers,
                )
                for i in range(n_layers)
            ]
        )
        self.ffn_norms = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        d_ff = ((4 * d_model // 3) + 7) // 8 * 8
        self.ffns = nn.ModuleList([SwiGLUFFN(d_model, d_ff=d_ff) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model)

        # Output head
        self.head = nn.Linear(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self):
        # GPT-2-style residual scaling: each layer contributes 2 residual adds
        # (Mamba + FFN), so scale every residual-branch exit by 1/sqrt(2·N) to
        # keep the residual-stream variance bounded at init across depth. The
        # token/parcel/session embeddings init std 0.02.
        scale = 1.0 / math.sqrt(2.0 * self.n_layers)
        with torch.no_grad():
            for ffn in self.ffns:
                ffn.w_out.weight.mul_(scale)
            for mamba in self.mamba_blocks:
                mamba.out_proj.weight.mul_(scale)

            nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.channel_emb.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.session_emb.weight, mean=0.0, std=0.02)
            for layer in (self.emb_mlp[0], self.emb_mlp[2]):
                nn.init.zeros_(layer.bias)

            # Small head init so initial predictions are near-uniform (CE ≈ logV).
            self.head.weight.mul_(scale)
            self.head.bias.zero_()

    @classmethod
    def from_pretrained(cls, model_dir, checkpoint, allow_new=(), device=None, **overrides):
        """Build from <model_dir>/model_config.json and load <model_dir>/<checkpoint>
        (e.g. ``snapshot_e3.pt`` of a training run directory).

        Parameters introduced by a subclass (e.g. a conditioning adapter) are allowed
        only if their qualified name contains one of ``allow_new``; any other missing
        or unexpected key is a hard error.
        ``overrides`` supply extra __init__ args a subclass needs (e.g. n_stim). The
        loaded config dict is stashed on the model as ``.pretrained_config``.
        """
        cfg = json.loads(Path(model_dir, "model_config.json").read_text())
        model = cls(**{**cfg, **overrides})
        state = torch.load(
            Path(model_dir, checkpoint), map_location="cpu", weights_only=True
        )
        sd = state["model"] if isinstance(state, dict) and "model" in state else state
        missing, unexpected = model.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not any(a in k for a in allow_new)]
        assert not bad, f"missing non-adapter keys: {bad}"
        assert not unexpected, f"unexpected checkpoint keys: {unexpected}"
        model.pretrained_config = cfg
        return model.to(device) if device is not None else model

    def embed(self, tokens, channel_ids, session_ids=None, session_embedding=None, **cond):
        """Token embedding + MLP(parcel embedding, session embedding) → (N, L, d_model).

        Subclasses override to inject extra additive INPUT conditioning (e.g. a
        time-varying stimulus term). Unknown ``**cond`` kwargs are ignored here so
        forward() can thread them through uniformly.
        """
        if session_embedding is None:
            if session_ids is None:
                raise ValueError("give session_ids or session_embedding")
            session_embedding = self.session_emb(session_ids)
        conditioning = self.emb_mlp(torch.cat([self.channel_emb(channel_ids), session_embedding], dim=-1))
        return self.token_emb(tokens) + conditioning.unsqueeze(1)

    def backbone(self, h, inference_params=None):
        """Mamba-3 (MIMO) + SwiGLU FFN stack, pre-norm residual → (N, L, d_model)."""
        for m_norm, mamba, f_norm, ffn in zip(self.mamba_norms, self.mamba_blocks, self.ffn_norms, self.ffns):
            h = h + mamba(m_norm(h), inference_params=inference_params)
            h = h + ffn(f_norm(h))
        return h

    def readout(self, h, **cond):
        """final RMSNorm → shared head → (N, L, V).

        Subclasses override to inject OUTPUT-side conditioning before the head
        (kernel-safe; no gradient through the scan). ``**cond`` ignored here.
        """
        return self.head(self.final_norm(h))

    def forward(self, tokens, channel_ids, session_ids=None, session_embedding=None,
                inference_params=None, **cond):
        """
        Args:
            tokens: (N, L) int tokens in [0, vocab_size) — N parcel-sequences.
            channel_ids: (N,) int parcel index of each sequence.
            session_ids: (N,) int session index of each sequence, for a session the
                model was trained on.
            session_embedding: (N, d_emb) session embedding of each sequence, used
                instead of ``session_ids`` (e.g. from ``SessionEncoder``).
            inference_params: optional mamba_ssm InferenceParams for O(1)-per-step
                AR generation (each row caches its own conv/SSM state).
            **cond: extra conditioning inputs for subclasses, threaded to
                embed()/readout().

        Returns:
            logits: (N, L, V) next-step token logits.
        """
        h = self.embed(tokens, channel_ids, session_ids, session_embedding, **cond)
        h = self.backbone(h, inference_params=inference_params)
        return self.readout(h, **cond)

    def loss_from_output(self, logits, target_tokens):
        """Cross-entropy next-token loss.

        The first ``loss_start`` positions are excluded so the SSM state can
        warm up from its zero initial condition.

        Args:
            logits:        (N, L, V) from ``forward``.
            target_tokens: (N, L) int64 next-step targets.

        Returns:
            (loss, metrics) — scalar loss and a dict of float metrics.
        """
        w = self.loss_start
        if target_tokens.shape[1] <= w:
            raise ValueError(
                f"seq_len ({target_tokens.shape[1]}) must be > loss_start "
                f"({w}); otherwise the loss slice is empty."
            )

        logits = logits[:, w:]  # (N, L', V)
        target = target_tokens[:, w:]  # (N, L')

        V = logits.shape[-1]
        flat_logits = logits.reshape(-1, V)
        flat_target = target.reshape(-1).long()

        loss = F.cross_entropy(flat_logits, flat_target, reduction="mean")

        with torch.no_grad():
            log_p = F.log_softmax(flat_logits.float(), dim=-1)
            p = log_p.exp()
            entropy = -(p * log_p).sum(dim=-1).mean()
            top1_prob = p.max(dim=-1).values.mean()
            preds = logits.argmax(dim=-1)  # (N, L')
            top1_acc = (preds == target).float().mean().item()

        metrics = {
            "ce": loss.item(),
            "top1_acc": top1_acc,
            "entropy": entropy.item(),
            "top1_prob": top1_prob.item(),
        }

        return loss, metrics

    def batch_loss(self, batch):
        """Loss and metrics for a device batch from the data loader."""
        logits = self(batch["input_seq"], batch["channel_id"], batch["session_id"])
        return self.loss_from_output(logits, batch["target_seq"])


def load_model(checkpoint, device="cpu"):
    """Build a model from ``model_config.json`` next to ``checkpoint`` and load its weights.

    ``checkpoint`` is a training checkpoint (``{"model": state_dict, ...}``) or a
    bare state dict. Raises if ``training_config.json`` next to the checkpoint records
    another mamba_ssm version.
    """
    checkpoint = Path(checkpoint)
    training_config = checkpoint.parent / "training_config.json"
    if training_config.exists():
        trained_with = json.loads(training_config.read_text()).get("mamba_ssm")
        if trained_with is not None and trained_with != mamba_ssm.__version__:
            raise RuntimeError(f"{checkpoint} was trained with mamba_ssm {trained_with}, "
                               f"but mamba_ssm {mamba_ssm.__version__} is installed")
    return MEGMamba.from_pretrained(checkpoint.parent, checkpoint=checkpoint.name, device=device).eval()


def load_session_encoder(run_dir, device="cpu"):
    """Load the session encoder of a run directory (``session_encoder.pt`` and
    ``session_encoder_config.json``, written by ``distill.py``)."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "session_encoder_config.json").read_text())
    encoder = SessionEncoder(**config["encoder"])
    encoder.load_state_dict(torch.load(run_dir / "session_encoder.pt", map_location="cpu", weights_only=True))
    return encoder.to(device).eval()
