"""MEG-Mamba: an autoregressive model for tokenized MEG.

Each channel is modelled independently by a shared Mamba-3 backbone.

Two terms are added to the token embedding at the input:
- a learned per-parcel **channel embedding**.
- a **feature-derived session embedding** produced by a small MLP
  from precomputed per-(session,parcel) token features (unigram + bigram;
  see meg_mamba/features.py).

Pipeline:

    tokens (N, L) int  +  channel_ids (N,)  +  session_ids (N,)
      → token_emb(x) + channel_emb[cid] + session_MLP(session_features[sid, cid])  (N, L, d_model)
      → [ Mamba-3 (MIMO) + SwiGLU FFN, RMSNorm, residual ] * N_layers  (N, L, d_model)
      → final RMSNorm → shared Linear head  (N, L, V)

Shapes:
    input  tokens : (N, L) int64,   channel_ids/session_ids : (N,) int64
    output logits : (N, L, V) float
"""

import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from mamba_ssm import Mamba3
from mamba_ssm.ops.triton.layer_norm import RMSNorm

from .. import dmol

HEADS = ("softmax", "dmol")
DMOL_TRAIN_METRIC_POSITIONS = 32768  # positions per training batch used for the full-distribution metrics
DMOL_METRIC_CHUNK = 8192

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


class MEGMamba(nn.Module):
    """MEG-Mamba."""

    data_layout = "channel"

    def __init__(
        self,
        n_parcels=100,
        vocab_size=128,
        d_model=256,
        n_layers=4,
        d_state=64,
        expand=2,
        headdim=64,
        mimo_rank=4,
        is_outproj_norm=True,
        loss_start=50,
        sess_emb_feat_dim=0,
        sess_emb_hidden_dim=128,
        head="softmax",
        n_mix=10,
    ):
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"head must be one of {HEADS}, got {head!r}")
        if head == "dmol" and n_mix < 1:
            raise ValueError(f"n_mix must be >= 1, got {n_mix}")
        self.n_parcels = n_parcels
        self.vocab_size = vocab_size
        self.head_type = head
        self.n_mix = n_mix
        self.d_model = d_model
        self.n_layers = n_layers
        self.loss_start = loss_start
        self.sess_emb_feat_dim = sess_emb_feat_dim

        # Embeddings. sess_emb_feat_dim=0 builds the model without the session
        # embedding (conditioned on the context alone).
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.channel_emb = nn.Embedding(n_parcels, d_model)
        if sess_emb_feat_dim:
            self.sess_emb_mlp = nn.Sequential(
                nn.Linear(sess_emb_feat_dim, sess_emb_hidden_dim),
                nn.GELU(),
                nn.Linear(sess_emb_hidden_dim, sess_emb_hidden_dim),
                nn.GELU(),
                nn.Linear(sess_emb_hidden_dim, d_model),
            )
        else:
            self.sess_emb_mlp = None

        self.register_buffer("session_features", torch.zeros(0), persistent=False)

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
        self.ffns = nn.ModuleList(
            [SwiGLUFFN(d_model, d_ff=d_ff) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_model)

        # Output head: logits over the V tokens (softmax), or the parameters of a
        # discretized mixture of logistics over the ordered amplitude bins (dmol)
        if head == "dmol":
            self.head = nn.Linear(d_model, 3 * n_mix)
            self.register_buffer("bin_edges", dmol.bin_edges(vocab_size), persistent=False)
        else:
            self.head = nn.Linear(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self):
        # GPT-2-style residual scaling: each layer contributes 2 residual adds
        # (Mamba + FFN), so scale every residual-branch exit by 1/sqrt(2·N) to
        # keep the residual-stream variance bounded at init across depth. The
        # token/channel/session embeddings init std 0.02 (added at the input).
        assert hasattr(self.mamba_blocks[0], "out_proj"), (
            "Mamba3 has no `out_proj` — library API changed; residual init "
            "scaling would silently be a no-op."
        )
        scale = 1.0 / math.sqrt(2.0 * self.n_layers)

        with torch.no_grad():
            nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.channel_emb.weight, mean=0.0, std=0.02)

            # Start the embedding MLP near zero (mirrors the std=0.02 embedding init)
            # so the backbone warms up before the session term kicks in.
            if self.sess_emb_mlp is not None:
                nn.init.normal_(self.sess_emb_mlp[-1].weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.sess_emb_mlp[-1].bias)
            for ffn in self.ffns:
                ffn.w_out.weight.mul_(scale)
            for m in self.mamba_blocks:
                m.out_proj.weight.mul_(scale)

            # Small head init so initial predictions are broad: near-uniform for
            # softmax (CE ≈ logV); for dmol, equal weights, centres spread over
            # [-0.6, 0.6] and scale 0.2 (in mu-law units).
            self.head.weight.mul_(scale)
            self.head.bias.zero_()
            if self.head_type == "dmol":
                K = self.n_mix
                self.head.bias[K:2 * K] = torch.linspace(-0.6, 0.6, K)
                self.head.bias[2 * K:] = math.log(0.2)

    def set_session_features(self, table):
        """Install the per-(session, parcel) feature table for feature conditioning.

        table: (n_sessions, n_parcels, sess_emb_feat_dim) float — indexed by
        (session_ids, channel_ids) in forward(). Stored as a non-persistent buffer
        (kept out of the checkpoint; built by ``python -m meg_mamba.prepare``).
        """
        dev = next(self.parameters()).device
        self.session_features = table.to(dev, dtype=torch.float32)

    @classmethod
    def from_pretrained(cls, model_dir, allow_new=(), device=None, checkpoint="weights.pt", **overrides):
        """Build from <model_dir>/model_config.json and load <model_dir>/<checkpoint>.

        ``checkpoint`` is ``weights.pt`` for a released model; for a training run
        directory (runs/<model>/<run>/) pass e.g. ``snapshot_e3.pt``.

        Parameters introduced by a subclass (e.g. a conditioning adapter) are allowed
        only if their qualified name contains one of ``allow_new``; any other missing
        or unexpected key is a hard error.
        ``overrides`` supply extra __init__ args a subclass needs (e.g. n_stim). The
        loaded config dict is stashed on the model as ``.pretrained_config``.
        """
        cfg = json.load(open(os.path.join(model_dir, "model_config.json")))
        cfg.pop("model", None)  # registry name, not an __init__ arg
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
        h = h + self.channel_emb(channel_ids).unsqueeze(1)
        if self.sess_emb_mlp is None:
            return h
        if self.session_features.numel() == 0:
            raise RuntimeError(
                "session feature table is empty — call set_session_features(table) "
                "after constructing/loading the model (it is a non-persistent "
                "buffer, so it is not restored from the checkpoint)."
            )
        # Additive feature-derived session conditioning, broadcast over L.
        feats = self.session_features[
            session_ids, channel_ids
        ]  # (N, sess_emb_feat_dim)
        h = h + self.sess_emb_mlp(feats).unsqueeze(1)
        return h

    def backbone(self, h, inference_params=None):
        """Mamba-3 (MIMO) + SwiGLU FFN stack, pre-norm residual → (N, L, d_model)."""
        for m_norm, mamba, f_norm, ffn in zip(
            self.mamba_norms, self.mamba_blocks, self.ffn_norms, self.ffns
        ):
            h = h + mamba(m_norm(h), inference_params=inference_params)
            h = h + ffn(f_norm(h))
        return h

    def readout(self, h, **cond):
        """final RMSNorm → shared head → (N, L, V) logits, or (N, L, 3·n_mix) for dmol.

        The dmol head runs in float32 (bf16 resolves only about one bin width
        near ±1). Subclasses override to inject OUTPUT-side conditioning before the
        head (kernel-safe; no gradient through the scan). ``**cond`` ignored here.
        """
        h = self.final_norm(h)
        if self.head_type == "dmol":
            with torch.autocast(device_type=h.device.type, enabled=False):
                return self.head(h.float())
        return self.head(h)

    def output_logits(self, out):
        """Sampling logits (..., V) from the model output: the logits themselves, or
        the dmol log-probabilities of the V bins."""
        if self.head_type == "dmol":
            return dmol.log_probs(out, self.bin_edges, self.n_mix)
        return out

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
                per-(session,parcel) feature table (session_features[sid, cid]).
            inference_params: optional mamba_ssm InferenceParams for O(1)-per-step
                AR generation (each row caches its own conv/SSM state).
            **cond: optional extra conditioning inputs, threaded to embed()/readout()
                (base model ignores them; subclasses consume them).

        Returns:
            (N, L, V) next-step token logits; for the dmol head, (N, L, 3·n_mix)
            mixture parameters (``output_logits`` turns them into (N, L, V)).
        """
        h = self.embed(tokens, channel_ids, session_ids, **cond)
        h = self.backbone(h, inference_params=inference_params)
        return self.readout(h, **cond)

    def loss_from_output(self, logits, target_tokens):
        """Cross-entropy next-token loss.

        The first ``loss_start`` positions are excluded so the SSM state can
        warm up from its zero initial condition.

        Args:
            logits:        (N, L, V) from ``forward`` ((N, L, 3·n_mix) for dmol).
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
        if self.head_type == "dmol":
            return self._dmol_loss(logits, target)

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

    def _dmol_loss(self, out, target):
        """loss_from_output for the dmol head: out (N, L', 3·n_mix), target (N, L').

        ``ce`` uses every position. entropy / top1 need the full V-bin distribution,
        so in training mode they use an evenly strided subset of at most
        DMOL_TRAIN_METRIC_POSITIONS positions; in eval mode, every position.
        """
        flat = out.reshape(-1, out.shape[-1])
        tgt = target.reshape(-1).long()
        loss = -dmol.target_log_prob(flat, tgt, self.bin_edges, self.n_mix).mean()

        with torch.no_grad():
            idx = torch.arange(flat.shape[0], device=flat.device)
            if self.training and len(idx) > DMOL_TRAIN_METRIC_POSITIONS:
                idx = idx[:: math.ceil(len(idx) / DMOL_TRAIN_METRIC_POSITIONS)]
            ent = conf = acc = 0.0
            for c in idx.split(DMOL_METRIC_CHUNK):
                log_p = dmol.log_probs(flat[c], self.bin_edges, self.n_mix)
                p = log_p.exp()
                ent += -(p * log_p).sum().item()
                conf += p.max(dim=-1).values.sum().item()
                acc += (log_p.argmax(dim=-1) == tgt[c]).sum().item()
            n = len(idx)

        metrics = {
            "ce": loss.item(),
            "perplexity": loss.exp().item(),
            "top1_acc": acc / n,
            "entropy": ent / n,
            "top1_prob": conf / n,
        }
        return loss, metrics

    def batch_loss(self, batch):
        """Loss and metrics for a device batch from the per-channel data layout."""
        logits = self(batch["input_seq"], batch["channel_id"], session_ids=batch["session_id"])
        return self.loss_from_output(logits, batch["target_seq"])


# ---- Registry hooks (meg_mamba.models) ---------------------------------------

MODEL_CLASS = MEGMamba

# The released recipe: 3 epochs, warmup 2000 steps → constant 1e-4, batch 512
# channel-sequences of 1000 tokens (4 s).
TRAIN_DEFAULTS = dict(seq_len=1000, batch_size=512, lr=1e-4, warmup_steps=2000, epochs=3)


def add_args(p):
    """Architecture arguments for train.py."""
    g = p.add_argument_group("MEG-Mamba architecture")
    g.add_argument("--d-model", type=int, default=256)
    g.add_argument("--n-layers", type=int, default=4)
    g.add_argument("--d-state", type=int, default=64)
    g.add_argument("--headdim", type=int, default=64)
    g.add_argument("--expand", type=int, default=2)
    g.add_argument("--mimo-rank", type=int, default=4, help="kernel requires >= 4")
    g.add_argument("--loss-start", type=int, default=50)
    g.add_argument("--sess-emb-hidden-dim", type=int, default=128,
                   help="hidden width of the session-embedding MLP (features -> session emb)")
    g.add_argument("--head", choices=HEADS, default="softmax",
                   help="output head: softmax over the tokens, or dmol (discretized mixture of "
                        "logistics; needs ordered amplitude-bin tokens such as mu-law)")
    g.add_argument("--n-mix", type=int, default=10, help="mixture components of the dmol head")
    g.add_argument("--no-session-embedding", action="store_true",
                   help="no session embedding: condition on the context alone")


def model_kwargs(args, n_parcels, vocab_size, sess_emb_feat_dim):
    """__init__ kwargs from the parsed arguments and the data dimensions."""
    return dict(
        n_parcels=n_parcels,
        vocab_size=vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        d_state=args.d_state,
        expand=args.expand,
        headdim=args.headdim,
        mimo_rank=args.mimo_rank,
        is_outproj_norm=True,
        loss_start=args.loss_start,
        sess_emb_feat_dim=0 if args.no_session_embedding else sess_emb_feat_dim,
        sess_emb_hidden_dim=args.sess_emb_hidden_dim,
        head=args.head,
        n_mix=args.n_mix,
    )
