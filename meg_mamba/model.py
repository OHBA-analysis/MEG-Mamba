"""MEG-Mamba: an autoregressive model for tokenized MEG.

Each channel is modelled independently by a shared Mamba-3 backbone.

Two terms are added to the token embedding at the input:
- a learned per-parcel **channel embedding**.
- a **session embedding**: either (``session_embedding="lookup"``) a learned vector
  per session, or (``session_embedding="encoder"``) a linear layer on the output of a
  small Mamba-3 **session encoder** that reads a long reference stretch of the same
  session and parcel and averages over time.

The lookup model is the one that is trained (``train.py``). The encoder model is
distilled from it (``distill.py``) and works on sessions that were never trained on.
``load_model`` loads either from a run directory.

Pipeline:

    tokens (N, L) int  +  channel_ids (N,)  +  session_ids (N,)
      → token_emb(x) + channel_emb[cid] + session_emb[sid]               (N, L, d_model)
        (encoder: session_proj(session_encoder(reference tokens (N, R))))
      → [ Mamba-3 (MIMO) + SwiGLU FFN, RMSNorm, residual ] * N_layers      (N, L, d_model)
      → final RMSNorm → shared Linear head  (N, L, V)

Shapes:
    input  tokens : (N, L) int64,   channel_ids/session_ids : (N,) int64
    output logits : (N, L, V) float
"""

import json
import math
import os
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


def _mamba_stack(d_model, n_layers, d_state, expand, headdim, mimo_rank, is_outproj_norm):
    """Modules of ``n_layers`` pre-norm residual [Mamba-3 (MIMO), SwiGLU FFN] layers:
    ``(mamba_norms, mamba_blocks, ffn_norms, ffns)``."""
    mamba_norms = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
    mamba_blocks = nn.ModuleList(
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
    ffn_norms = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
    d_ff = ((4 * d_model // 3) + 7) // 8 * 8
    ffns = nn.ModuleList([SwiGLUFFN(d_model, d_ff=d_ff) for _ in range(n_layers)])
    return mamba_norms, mamba_blocks, ffn_norms, ffns


def _run_stack(h, mamba_norms, mamba_blocks, ffn_norms, ffns, inference_params=None):
    for m_norm, mamba, f_norm, ffn in zip(mamba_norms, mamba_blocks, ffn_norms, ffns):
        h = h + mamba(m_norm(h), inference_params=inference_params)
        h = h + ffn(f_norm(h))
    return h


def _scale_residual_exits(mamba_blocks, ffns):
    """GPT-2-style residual scaling: multiply every residual-branch exit by 1/sqrt(2·N)."""
    assert hasattr(mamba_blocks[0], "out_proj"), (
        "Mamba3 has no `out_proj` — library API changed; residual init "
        "scaling would silently be a no-op."
    )
    scale = 1.0 / math.sqrt(2.0 * len(mamba_blocks))
    with torch.no_grad():
        for ffn in ffns:
            ffn.w_out.weight.mul_(scale)
        for m in mamba_blocks:
            m.out_proj.weight.mul_(scale)
    return scale


# The Mamba-3 MIMO kernel returns NaN gradients once rows x (length / 8) x (expand x d_model)
# x d_state of one call passes 2^31; SessionEncoder keeps each call under this.
_MAX_KERNEL_ELEMENTS = 2**30


class SessionEncoder(nn.Module):
    """Summary of a reference stretch of one channel's tokens.

    tokens (N, R) int → token embedding → Mamba-3 + FFN stack → final RMSNorm
    → mean over the positions after the first ``warmup`` → (N, d_model).
    The rows are processed in groups small enough for the kernel.
    """

    def __init__(self, vocab_size, d_model, n_layers, d_state, expand, headdim, mimo_rank,
                 is_outproj_norm, warmup):
        super().__init__()
        self.warmup = warmup
        self.elements_per_token = expand * d_model * d_state / 8
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.mamba_norms, self.mamba_blocks, self.ffn_norms, self.ffns = _mamba_stack(
            d_model, n_layers, d_state, expand, headdim, mimo_rank, is_outproj_norm)
        self.final_norm = RMSNorm(d_model)
        with torch.no_grad():
            nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        _scale_residual_exits(self.mamba_blocks, self.ffns)

    def forward(self, tokens):
        if tokens.shape[1] <= self.warmup:
            raise ValueError(f"reference length ({tokens.shape[1]}) must be > {self.warmup}")
        rows = max(1, int(_MAX_KERNEL_ELEMENTS // (tokens.shape[1] * self.elements_per_token)))
        return torch.cat([self._summary(t) for t in tokens.split(rows)])

    def _summary(self, tokens):
        h = self.token_emb(tokens.long())
        h = _run_stack(h, self.mamba_norms, self.mamba_blocks, self.ffn_norms, self.ffns)
        return self.final_norm(h)[:, self.warmup:].mean(dim=1)


class MEGMamba(nn.Module):
    """MEG-Mamba."""

    def __init__(
        self,
        n_parcels=100,
        vocab_size=256,
        d_model=512,
        n_layers=4,
        d_state=64,
        expand=2,
        headdim=64,
        mimo_rank=4,
        is_outproj_norm=True,
        loss_start=50,
        session_embedding="lookup",
        n_sessions=0,
        enc_d_model=64,
        enc_n_layers=1,
        enc_headdim=32,
    ):
        super().__init__()
        self.config = dict(
            n_parcels=n_parcels, vocab_size=vocab_size, d_model=d_model, n_layers=n_layers,
            d_state=d_state, expand=expand, headdim=headdim, mimo_rank=mimo_rank,
            is_outproj_norm=is_outproj_norm, loss_start=loss_start,
            session_embedding=session_embedding, n_sessions=n_sessions,
            enc_d_model=enc_d_model, enc_n_layers=enc_n_layers, enc_headdim=enc_headdim)
        self.n_parcels = n_parcels
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.loss_start = loss_start
        self.session_embedding = session_embedding

        if session_embedding == "lookup":
            if not n_sessions:
                raise ValueError("n_sessions must be > 0 for the lookup session embedding.")
            self.session_emb = nn.Embedding(n_sessions, d_model)
        elif session_embedding == "encoder":
            self.session_encoder = SessionEncoder(
                vocab_size, enc_d_model, enc_n_layers, d_state, expand, enc_headdim, mimo_rank,
                is_outproj_norm, warmup=loss_start)
            self.session_proj = nn.Linear(enc_d_model, d_model)
        else:
            raise ValueError(f"unknown session_embedding {session_embedding!r}")

        # Embeddings
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.channel_emb = nn.Embedding(n_parcels, d_model)

        # Backbone: Mamba-3 (MIMO) + SwiGLU FFN, pre-norm residual
        self.mamba_norms, self.mamba_blocks, self.ffn_norms, self.ffns = _mamba_stack(
            d_model, n_layers, d_state, expand, headdim, mimo_rank, is_outproj_norm)
        self.final_norm = RMSNorm(d_model)

        # Output head
        self.head = nn.Linear(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self):
        # GPT-2-style residual scaling: each layer contributes 2 residual adds
        # (Mamba + FFN), so scale every residual-branch exit by 1/sqrt(2·N) to
        # keep the residual-stream variance bounded at init across depth. The
        # token/channel/session embeddings init std 0.02 (added at the input).
        scale = _scale_residual_exits(self.mamba_blocks, self.ffns)

        with torch.no_grad():
            nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.channel_emb.weight, mean=0.0, std=0.02)

            if self.session_embedding == "lookup":
                nn.init.normal_(self.session_emb.weight, mean=0.0, std=0.02)
            else:
                nn.init.normal_(self.session_proj.weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.session_proj.bias)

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
        cfg = json.load(open(os.path.join(model_dir, "model_config.json")))
        model = cls(**{**cfg, **overrides})
        state = torch.load(
            os.path.join(model_dir, checkpoint), map_location="cpu", weights_only=True
        )
        sd = state["model"] if isinstance(state, dict) and "model" in state else state
        missing, unexpected = model.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not any(a in k for a in allow_new)]
        assert not bad, f"missing non-adapter keys: {bad}"
        assert not unexpected, f"unexpected checkpoint keys: {unexpected}"
        model.pretrained_config = cfg
        return model.to(device) if device is not None else model

    def embed(self, tokens, channel_ids, session_ids, **cond):
        """Token embedding + additive channel/session conditioning → (N, L, d_model).

        Subclasses override to inject extra additive INPUT conditioning (e.g. a
        time-varying stimulus term). Unknown ``**cond`` kwargs are ignored here so
        forward() can thread them through uniformly.
        """
        h = self.token_emb(tokens)  # (N, L, d_model)
        # Additive channel + session conditioning, broadcast over L.
        h = h + self.channel_emb(channel_ids).unsqueeze(1)
        if self.session_embedding == "encoder":
            term = cond.get("session_term")
            if term is None:
                term = self.session_term(self.session_encoder(cond["session_ref"]))
            return h + term.unsqueeze(1)
        return h + self.session_emb(session_ids).unsqueeze(1)

    def session_term(self, summary):
        """Session term (N, d_model) from session-encoder summaries (N, enc_d_model).

        The mean of the summaries of several reference stretches (``session_encoder``
        outputs) can be passed; give the result to forward() as ``session_term``.
        """
        return self.session_proj(summary)

    def backbone(self, h, inference_params=None):
        """Mamba-3 (MIMO) + SwiGLU FFN stack, pre-norm residual → (N, L, d_model)."""
        return _run_stack(h, self.mamba_norms, self.mamba_blocks, self.ffn_norms, self.ffns,
                          inference_params=inference_params)

    def readout(self, h, **cond):
        """final RMSNorm → shared head → (N, L, V).

        Subclasses override to inject OUTPUT-side conditioning before the head
        (kernel-safe; no gradient through the scan). ``**cond`` ignored here.
        """
        return self.head(self.final_norm(h))

    def forward(
        self,
        tokens,
        channel_ids,
        session_ids,
        inference_params=None,
        **cond,
    ):
        """
        Args:
            tokens: (N, L) int tokens in [0, vocab_size) — N channel-sequences.
            channel_ids: (N,) int parcel index for each sequence.
            session_ids: (N,) int session index for each sequence; indexes the
                session embedding (lookup; unused by the encoder).
            inference_params: optional mamba_ssm InferenceParams for O(1)-per-step
                AR generation (each row caches its own conv/SSM state).
            **cond: optional extra conditioning inputs, threaded to embed()/readout().
                Encoder session embedding: ``session_ref`` (N, R) int reference tokens
                of each row's session and parcel, or ``session_term`` (N, d_model)
                computed from them beforehand (``session_term()``). Subclasses
                consume others.

        Returns:
            logits: (N, L, V) next-step token logits.
        """
        h = self.embed(tokens, channel_ids, session_ids, **cond)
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
            ppl = loss.exp().item()

        metrics = {
            "ce": loss.item(),
            "perplexity": ppl,
            "top1_acc": top1_acc,
            "entropy": entropy.item(),
            "top1_prob": top1_prob.item(),
        }

        return loss, metrics

    def batch_loss(self, batch):
        """Loss and metrics for a device batch from the data loader."""
        cond = {"session_ref": batch["session_ref"]} if "session_ref" in batch else {}
        logits = self(batch["input_seq"], batch["channel_id"], session_ids=batch["session_id"], **cond)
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
