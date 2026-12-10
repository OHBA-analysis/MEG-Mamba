"""MEG-Mamba: an autoregressive model for tokenized MEG.

Each channel is modelled independently by a shared Mamba-3 backbone.

Two terms are added to the token embedding at the input:
- a learned per-parcel **channel embedding**.
- a **session embedding** produced by a small MLP. Its input is either
  (``session_embedding="features"``) the precomputed per-(session,parcel) token
  features (unigram + bigram; see meg_mamba/features.py),
  (``session_embedding="lookup"``) a learned vector per session concatenated with
  a learned vector per parcel, or (``session_embedding="encoder"``) the output of a
  small Mamba-3 **session encoder** that reads a long reference stretch of the same
  session and parcel and averages over time. ``session_embedding="none"`` leaves the
  term out.

With ``session_film=True`` (lookup or features), the session MLP's hidden output also
sets a per-layer FiLM: the normalised input of every Mamba-3 and FFN block is scaled
by (1 + gamma) and shifted by beta, one (gamma, beta) per block. It starts at identity.

Pipeline:

    tokens (N, L) int  +  channel_ids (N,)  +  session_ids (N,)
      → token_emb(x) + channel_emb[cid] + session_MLP(session_features[sid, cid])  (N, L, d_model)
        (lookup: session_MLP([session_table[sid], session_parcel_emb[cid]]);
         encoder: session_MLP(session_encoder(reference tokens (N, R))))
      → [ Mamba-3 (MIMO) + SwiGLU FFN, RMSNorm (+ session FiLM), residual ] * N_layers
                                                                          (N, L, d_model)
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


def _film(x, film, i):
    """x * (1 + gamma) + beta for block ``i``; ``film`` is (N, n_blocks, 2, d_model) or None."""
    if film is None:
        return x
    return x * (1 + film[:, i, 0].unsqueeze(1)) + film[:, i, 1].unsqueeze(1)


def _run_stack(h, mamba_norms, mamba_blocks, ffn_norms, ffns, inference_params=None, film=None):
    for i, (m_norm, mamba, f_norm, ffn) in enumerate(zip(mamba_norms, mamba_blocks, ffn_norms, ffns)):
        h = h + mamba(_film(m_norm(h), film, 2 * i), inference_params=inference_params)
        h = h + ffn(_film(f_norm(h), film, 2 * i + 1))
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
        session_embedding="features",
        n_sessions=0,
        sess_emb_dim=64,
        enc_d_model=128,
        enc_n_layers=2,
        enc_headdim=32,
        sess_table_init_std=None,
        session_film=False,
    ):
        super().__init__()
        self.n_parcels = n_parcels
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.loss_start = loss_start
        self.sess_emb_feat_dim = sess_emb_feat_dim
        self.session_embedding = session_embedding
        self.sess_table_init_std = sess_table_init_std
        if sess_table_init_std is not None and session_embedding != "lookup":
            raise ValueError("sess_table_init_std needs the lookup session embedding.")
        if session_film and session_embedding not in ("lookup", "features"):
            raise ValueError("session_film needs the lookup or features session embedding.")

        if session_embedding == "features":
            if not sess_emb_feat_dim:
                raise ValueError(
                    "sess_emb_feat_dim must be > 0 (precomputed-feature conditioning)."
                )
            mlp_in = sess_emb_feat_dim
        elif session_embedding == "lookup":
            if not n_sessions:
                raise ValueError("n_sessions must be > 0 for the lookup session embedding.")
            # One learned vector per session and one per parcel (nn.Embedding's N(0, 1) init,
            # or N(0, sess_table_init_std^2) set in _init_weights).
            self.session_table = nn.Embedding(n_sessions, sess_emb_dim)
            self.session_parcel_emb = nn.Embedding(n_parcels, sess_emb_dim)
            mlp_in = 2 * sess_emb_dim
        elif session_embedding == "encoder":
            self.session_encoder = SessionEncoder(
                vocab_size, enc_d_model, enc_n_layers, d_state, expand, enc_headdim, mimo_rank,
                is_outproj_norm, warmup=loss_start)
            mlp_in = enc_d_model
        elif session_embedding == "none":
            mlp_in = 0
        else:
            raise ValueError(f"unknown session_embedding {session_embedding!r}")

        # Embeddings
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.channel_emb = nn.Embedding(n_parcels, d_model)
        if mlp_in:
            self.sess_emb_mlp = nn.Sequential(
                nn.Linear(mlp_in, sess_emb_hidden_dim),
                nn.GELU(),
                nn.Linear(sess_emb_hidden_dim, sess_emb_hidden_dim),
                nn.GELU(),
                nn.Linear(sess_emb_hidden_dim, d_model),
            )

        self.register_buffer("session_features", torch.zeros(0), persistent=False)

        # Backbone: Mamba-3 (MIMO) + SwiGLU FFN, pre-norm residual
        self.mamba_norms, self.mamba_blocks, self.ffn_norms, self.ffns = _mamba_stack(
            d_model, n_layers, d_state, expand, headdim, mimo_rank, is_outproj_norm)
        self.final_norm = RMSNorm(d_model)

        # Output head
        self.head = nn.Linear(d_model, vocab_size)

        # (gamma, beta) for each Mamba-3 and FFN block, from the session MLP's hidden output
        # (zeroed in _init_weights). Built without drawing from the global random state, so
        # the other parameters start as they do without it.
        self.session_film = None
        if session_film:
            with torch.random.fork_rng(devices=[]):
                self.session_film = nn.Linear(sess_emb_hidden_dim, 2 * n_layers * 2 * d_model)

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

            # Start the embedding MLP near zero (mirrors the std=0.02 embedding init)
            # so the backbone warms up before the session term kicks in.
            if self.session_embedding != "none":
                nn.init.normal_(self.sess_emb_mlp[-1].weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.sess_emb_mlp[-1].bias)

            # Small head init so initial predictions are near-uniform (CE ≈ logV).
            self.head.weight.mul_(scale)
            self.head.bias.zero_()

            # Last, so every other parameter starts as it does without these options.
            if self.sess_table_init_std is not None:
                nn.init.normal_(self.session_table.weight, mean=0.0, std=self.sess_table_init_std)
                nn.init.normal_(self.session_parcel_emb.weight, mean=0.0,
                                std=self.sess_table_init_std)
            if self.session_film is not None:
                nn.init.zeros_(self.session_film.weight)
                nn.init.zeros_(self.session_film.bias)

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
        # Additive channel + session conditioning, broadcast over L.
        h = h + self.channel_emb(channel_ids).unsqueeze(1)
        if self.session_embedding == "none":
            return h
        if self.session_embedding == "encoder":
            term = cond.get("session_term")
            if term is None:
                term = self.session_term(self.session_encoder(cond["session_ref"]))
            return h + term.unsqueeze(1)
        h = h + self.sess_emb_mlp(self.session_mlp_input(channel_ids, session_ids)).unsqueeze(1)
        return h

    def session_mlp_input(self, channel_ids, session_ids):
        """Input of the session MLP for the lookup and features session embeddings."""
        if self.session_embedding == "lookup":
            return torch.cat(
                [self.session_table(session_ids), self.session_parcel_emb(channel_ids)], dim=-1
            )  # (N, 2 * sess_emb_dim)
        if self.session_features.numel() == 0:
            raise RuntimeError(
                "session feature table is empty — call set_session_features(table) "
                "after constructing/loading the model (it is a non-persistent "
                "buffer, so it is not restored from the checkpoint)."
            )
        return self.session_features[session_ids, channel_ids]  # (N, sess_emb_feat_dim)

    def film(self, channel_ids, session_ids):
        """Session FiLM (N, 2 * n_layers, 2, d_model) as (gamma, beta) per block, or None."""
        if self.session_film is None:
            return None
        hidden = self.sess_emb_mlp[:4](self.session_mlp_input(channel_ids, session_ids))
        return self.session_film(hidden).view(-1, 2 * self.n_layers, 2, self.d_model)

    def session_term(self, summary):
        """Session term (N, d_model) from session-encoder summaries (N, enc_d_model).

        The mean of the summaries of several reference stretches (``session_encoder``
        outputs) can be passed; give the result to forward() as ``session_term``.
        """
        return self.sess_emb_mlp(summary)

    def backbone(self, h, inference_params=None, film=None):
        """Mamba-3 (MIMO) + SwiGLU FFN stack, pre-norm residual → (N, L, d_model).

        ``film``: session FiLM from ``film()``, or None.
        """
        return _run_stack(h, self.mamba_norms, self.mamba_blocks, self.ffn_norms, self.ffns,
                          inference_params=inference_params, film=film)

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
                per-(session,parcel) feature table (session_features[sid, cid]),
                or the session table (lookup session embedding).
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
        h = self.backbone(h, inference_params=inference_params,
                          film=self.film(channel_ids, session_ids))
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
    g.add_argument("--session-embedding", choices=["features", "lookup", "encoder", "none"],
                   default="features",
                   help="input of the session-embedding MLP: the precomputed session features; "
                        "a learned vector per session (needs --holdout windows: a session's "
                        "vector is only learned if the session is trained on); or the summary a "
                        "session encoder makes of --ref-len tokens of the same session and "
                        "parcel; none: no session embedding")
    g.add_argument("--sess-emb-dim", type=int, default=64,
                   help="lookup: size of the learned per-session and per-parcel vectors")
    g.add_argument("--sess-table-init-std", type=float, default=None,
                   help="lookup: initial std of the per-session and per-parcel vectors "
                        "(default: nn.Embedding's N(0, 1))")
    g.add_argument("--session-film", action="store_true",
                   help="lookup or features: the session MLP also sets a FiLM (scale and shift) "
                        "of the normalised input of every Mamba-3 and FFN block")
    g.add_argument("--enc-d-model", type=int, default=128, help="encoder: width of the session encoder")
    g.add_argument("--enc-n-layers", type=int, default=2, help="encoder: layers of the session encoder")
    g.add_argument("--enc-headdim", type=int, default=32, help="encoder: head size of the session encoder")


def model_kwargs(args, n_parcels, vocab_size, sess_emb_feat_dim, n_sessions):
    """__init__ kwargs from the parsed arguments and the data dimensions."""
    if args.session_embedding == "lookup":
        session = dict(session_embedding="lookup", n_sessions=n_sessions, sess_emb_dim=args.sess_emb_dim)
        if args.sess_table_init_std is not None:
            session["sess_table_init_std"] = args.sess_table_init_std
    elif args.session_embedding == "encoder":
        session = dict(session_embedding="encoder", enc_d_model=args.enc_d_model,
                       enc_n_layers=args.enc_n_layers, enc_headdim=args.enc_headdim)
    elif args.session_embedding == "none":
        session = dict(session_embedding="none")
    else:
        session = dict(sess_emb_feat_dim=sess_emb_feat_dim)
    if args.session_film:
        session["session_film"] = True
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
        sess_emb_hidden_dim=args.sess_emb_hidden_dim,
        **session,
    )
