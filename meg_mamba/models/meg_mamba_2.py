"""MEG-Mamba-2: an autoregressive model for tokenized MEG with coupled channels.

Each example is a joint ``(T, C)`` window of tokens over all parcels. Every
parcel runs through a private per-parcel Mamba-3 path (as in MEG-Mamba); the
private features of all parcels at each timestep are compressed into one shared
latent vector, which a latent Mamba-3 stack models over time; a decoder reads the
latent back out to every parcel, scaled and shifted by the (session, parcel)
embedding, and the read-out is added to the parcel's private stream before
further private layers and the head.

::

    tokens (B, T, C)  +  session_ids (B,)
      private   token_emb + channel_emb[c] + session_MLP(features[sid, c])     (B·C, T, d_private)
                [ Mamba-3 + FFN ] × n_private_layers, RMSNorm                    f_c(t)
      encoder   Linear(C·d_private → d_model) on the C features of a timestep    g(t) (B, T, d_model)
      latent    [ Mamba-3 + FFN ] × n_layers, RMSNorm
      decoder   Linear(d_model → C·d_private), zero-init;  r_c·(1 + γ_c) + β_c    r_c(t) (B·C, T, d_private)
      head      u = h_c + r_c;  [ Mamba-3 + FFN ] × n_post_layers (or one FFN);  Linear(d_private → V)

The decoder starts at zero, so at initialisation the model is a channel-independent
MEG-Mamba and the coupling is learned on top. ``session_decoder=False`` drops the
session scale-and-shift (γ, β). ``sess_emb_feat_dim=0`` drops the session
embedding and with it the scale-and-shift, so the model is conditioned on the
context alone.

Shapes:
    input  tokens : (B, T, C) int64,   session_ids : (B,) int64
    output logits : (B, T, C, V) float
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mamba_ssm import Mamba3
from mamba_ssm.ops.triton.layer_norm import RMSNorm

from .meg_mamba import SwiGLUFFN  # importing meg_mamba also patches Mamba3.step


def _d_ff(d):
    return ((4 * d // 3) + 7) // 8 * 8


class MEGMamba2(nn.Module):
    """MEG-Mamba-2."""

    data_layout = "joint"

    def __init__(
        self,
        n_parcels=54,
        vocab_size=256,
        d_model=512,
        n_layers=4,
        d_private=128,
        n_private_layers=1,
        n_post_layers=1,
        session_decoder=True,
        d_state=64,
        expand=2,
        headdim=64,
        mimo_rank=4,
        is_outproj_norm=True,
        loss_start=50,
        sess_emb_feat_dim=0,
        sess_emb_hidden_dim=128,
    ):
        super().__init__()
        if not sess_emb_feat_dim:
            session_decoder = False
        if n_layers < 1 or n_private_layers < 1:
            raise ValueError("n_layers and n_private_layers must be >= 1.")
        for name, width in (("d_private", d_private), ("d_model", d_model)):
            if (expand * width // headdim) % 4:
                raise ValueError(
                    f"{name}={width}: expand·{name}/headdim must be a multiple of 4 "
                    "for the batched Mamba-3 step kernel."
                )
        self.n_parcels = n_parcels
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.d_private = d_private
        self.n_private_layers = n_private_layers
        self.n_post_layers = n_post_layers
        self.loss_start = loss_start
        self.sess_emb_feat_dim = sess_emb_feat_dim

        def mamba(d, i, n):
            return Mamba3(
                d_model=d, d_state=d_state, headdim=headdim, expand=expand,
                is_mimo=True, mimo_rank=mimo_rank, is_outproj_norm=is_outproj_norm,
                chunk_size=8, layer_idx=i, n_layer=n,
            )

        # Private per-parcel path.
        self.token_emb = nn.Embedding(vocab_size, d_private)
        self.channel_emb = nn.Embedding(n_parcels, d_private)
        if sess_emb_feat_dim:
            self.sess_emb_mlp = nn.Sequential(
                nn.Linear(sess_emb_feat_dim, sess_emb_hidden_dim),
                nn.GELU(),
                nn.Linear(sess_emb_hidden_dim, sess_emb_hidden_dim),
                nn.GELU(),
                nn.Linear(sess_emb_hidden_dim, d_private),
            )
        else:
            self.sess_emb_mlp = None
        self.register_buffer("session_features", torch.zeros(0), persistent=False)
        self.private_mamba_norms = nn.ModuleList([RMSNorm(d_private) for _ in range(n_private_layers)])
        # layer_idx keys the inference cache, so it is unique across the three stacks.
        self.private_mamba_blocks = nn.ModuleList(
            [mamba(d_private, i, n_private_layers) for i in range(n_private_layers)]
        )
        self.private_ffn_norms = nn.ModuleList([RMSNorm(d_private) for _ in range(n_private_layers)])
        self.private_ffns = nn.ModuleList([SwiGLUFFN(d_private, _d_ff(d_private)) for _ in range(n_private_layers)])
        self.private_norm = RMSNorm(d_private)

        # Encoder → latent stream → decoder.
        self.encoder = nn.Linear(n_parcels * d_private, d_model)
        self.latent_mamba_norms = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.latent_mamba_blocks = nn.ModuleList(
            [mamba(d_model, n_private_layers + i, n_layers) for i in range(n_layers)]
        )
        self.latent_ffn_norms = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.latent_ffns = nn.ModuleList([SwiGLUFFN(d_model, _d_ff(d_model)) for _ in range(n_layers)])
        self.latent_norm = RMSNorm(d_model)
        self.decoder = nn.Linear(d_model, n_parcels * d_private)
        self.film = nn.Linear(d_private, 2 * d_private) if session_decoder else None

        # Head: n_post_layers private Mamba-3 + FFN layers, or one FFN block.
        first_post = n_private_layers + n_layers
        self.post_mamba_norms = nn.ModuleList([RMSNorm(d_private) for _ in range(n_post_layers)])
        self.post_mamba_blocks = nn.ModuleList(
            [mamba(d_private, first_post + i, n_post_layers) for i in range(n_post_layers)]
        )
        self.post_ffn_norms = nn.ModuleList([RMSNorm(d_private) for _ in range(n_post_layers)])
        self.post_ffns = nn.ModuleList([SwiGLUFFN(d_private, _d_ff(d_private)) for _ in range(n_post_layers)])
        if not n_post_layers:
            self.out_ffn_norm = RMSNorm(d_private)
            self.out_ffn = SwiGLUFFN(d_private, _d_ff(d_private))
        self.final_norm = RMSNorm(d_private)
        self.head = nn.Linear(d_private, vocab_size)

        self._init_weights()

    def _init_weights(self):
        # Residual-branch exits scaled by 1/sqrt(number of residual adds) in each
        # stream: the private stream has 2 per private and post layer, 1 for the
        # decoder read-out and 1 for the output FFN if present; the latent stream
        # 2 per latent layer. The decoder and the session scale/shift start at zero.
        assert hasattr(self.latent_mamba_blocks[0], "out_proj"), "Mamba3 has no `out_proj` — library API changed."
        n_private_adds = 2 * (self.n_private_layers + self.n_post_layers) + 1 + (0 if self.n_post_layers else 1)
        private_scale = 1.0 / math.sqrt(n_private_adds)
        latent_scale = 1.0 / math.sqrt(2.0 * self.n_layers)
        with torch.no_grad():
            nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.channel_emb.weight, mean=0.0, std=0.02)
            if self.sess_emb_mlp is not None:
                nn.init.normal_(self.sess_emb_mlp[-1].weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.sess_emb_mlp[-1].bias)
            for m in (*self.private_mamba_blocks, *self.post_mamba_blocks):
                m.out_proj.weight.mul_(private_scale)
            out_ffns = () if self.n_post_layers else (self.out_ffn,)
            for ffn in (*self.private_ffns, *self.post_ffns, *out_ffns):
                ffn.w_out.weight.mul_(private_scale)
            for m in self.latent_mamba_blocks:
                m.out_proj.weight.mul_(latent_scale)
            for ffn in self.latent_ffns:
                ffn.w_out.weight.mul_(latent_scale)
            nn.init.zeros_(self.decoder.weight)
            nn.init.zeros_(self.decoder.bias)
            if self.film is not None:
                nn.init.zeros_(self.film.weight)
                nn.init.zeros_(self.film.bias)
            self.head.weight.mul_(private_scale)
            self.head.bias.zero_()

    def set_session_features(self, table):
        """Install the per-(session, parcel) feature table.

        table: (n_sessions, n_parcels, sess_emb_feat_dim) float, indexed by
        (session_ids, parcel) in forward(). A non-persistent buffer: not in the
        checkpoint (built by ``python -m meg_mamba.prepare``).
        """
        dev = next(self.parameters()).device
        self.session_features = table.to(dev, dtype=torch.float32)

    def _embed(self, tokens, session_ids):
        """(B, T, C) tokens → per-parcel rows (B·C, T, d_private), row = b·C + c,
        and each row's (B·C, d_private) session embedding (None without one)."""
        B, T, C = tokens.shape
        x = tokens.transpose(1, 2).reshape(B * C, T)
        cid = torch.arange(C, device=tokens.device).repeat(B)
        if self.sess_emb_mlp is None:
            return self.token_emb(x) + self.channel_emb(cid).unsqueeze(1), None
        if self.session_features.numel() == 0:
            raise RuntimeError(
                "session feature table is empty — call set_session_features(table) after "
                "constructing/loading the model (it is not restored from the checkpoint)."
            )
        sid = session_ids.repeat_interleave(C)
        sess = self.sess_emb_mlp(self.session_features[sid, cid])
        h = self.token_emb(x) + self.channel_emb(cid).unsqueeze(1) + sess.unsqueeze(1)
        return h, sess

    def forward(self, tokens, session_ids, inference_params=None, num_last_tokens=0):
        """
        Args:
            tokens: (B, T, C) int tokens in [0, vocab_size).
            session_ids: (B,) int session index per window.
            inference_params: optional mamba_ssm InferenceParams shared by all stacks
                (private and post layers cache B·C rows, latent layers B rows).
            num_last_tokens: if > 0, return logits for only the last that many positions.

        Returns:
            logits (B, T', C, V), T' = T or num_last_tokens.
        """
        B, T, C = tokens.shape
        h, sess = self._embed(tokens, session_ids)
        for m_norm, mamba, f_norm, ffn in zip(
            self.private_mamba_norms, self.private_mamba_blocks, self.private_ffn_norms, self.private_ffns
        ):
            h = h + mamba(m_norm(h), inference_params=inference_params)
            h = h + ffn(f_norm(h))
        f = self.private_norm(h)

        g = self.encoder(f.reshape(B, C, T, -1).transpose(1, 2).reshape(B, T, C * self.d_private))
        for m_norm, mamba, f_norm, ffn in zip(
            self.latent_mamba_norms, self.latent_mamba_blocks, self.latent_ffn_norms, self.latent_ffns
        ):
            g = g + mamba(m_norm(g), inference_params=inference_params)
            g = g + ffn(f_norm(g))
        g = self.latent_norm(g)

        r = self.decoder(g).view(B, T, C, -1).transpose(1, 2).reshape(B * C, T, -1)
        if self.film is not None:
            gamma, beta = self.film(sess).unsqueeze(1).chunk(2, dim=-1)
            r = r * (1.0 + gamma) + beta

        u = h + r
        if self.n_post_layers:
            for m_norm, mamba, f_norm, ffn in zip(
                self.post_mamba_norms, self.post_mamba_blocks, self.post_ffn_norms, self.post_ffns
            ):
                u = u + mamba(m_norm(u), inference_params=inference_params)
                u = u + ffn(f_norm(u))
        else:
            u = u + self.out_ffn(self.out_ffn_norm(u))
        u = self.final_norm(u)
        if num_last_tokens:
            u = u[:, -num_last_tokens:]
        logits = self.head(u)
        return logits.view(B, C, -1, self.vocab_size).transpose(1, 2)

    def loss_from_output(self, logits, target_tokens):
        """Next-token cross-entropy over all parcels, excluding the first
        ``loss_start`` positions.

        Args:
            logits:        (B, T, C, V) from ``forward``.
            target_tokens: (B, T, C) int64 next-step targets.

        Returns:
            (loss, metrics). Entropy and top-1 probability are included only in eval mode.
        """
        w = self.loss_start
        if target_tokens.shape[1] <= w:
            raise ValueError(f"seq_len ({target_tokens.shape[1]}) must be > loss_start ({w}).")
        logits = logits[:, w:]
        target = target_tokens[:, w:]
        flat_logits = logits.reshape(-1, self.vocab_size)
        loss = F.cross_entropy(flat_logits, target.reshape(-1))
        with torch.no_grad():
            metrics = {
                "ce": loss.item(),
                "perplexity": loss.exp().item(),
                "top1_acc": (logits.argmax(dim=-1) == target).float().mean().item(),
            }
            if not self.training:
                log_p = F.log_softmax(flat_logits.float(), dim=-1)
                p = log_p.exp()
                metrics["entropy"] = (-(p * log_p).sum(dim=-1)).mean().item()
                metrics["top1_prob"] = p.max(dim=-1).values.mean().item()
        return loss, metrics

    def batch_loss(self, batch):
        """Loss and metrics for a device batch from the joint data layout."""
        logits = self(batch["input_seq"], batch["session_id"])
        return self.loss_from_output(logits, batch["target_seq"])


# ---- Registry hooks (meg_mamba.models) ---------------------------------------

MODEL_CLASS = MEGMamba2

# MEG-Mamba-2 v1: global batch 128 windows of 4 s (32 per GPU on 4 GPUs), peak LR 2e-4 after a
# 1000-step warmup, cosine decay to 0.
TRAIN_DEFAULTS = dict(seq_len=1000, batch_size=128, lr=2e-4, warmup_steps=1000, epochs=1, schedule="cosine")


def add_args(p):
    """Architecture arguments for train.py."""
    g = p.add_argument_group("MEG-Mamba-2 architecture")
    g.add_argument("--d-model", type=int, default=1024, help="width of the shared latent stream")
    g.add_argument("--n-layers", type=int, default=4, help="Mamba-3 layers in the latent stream")
    g.add_argument("--d-private", type=int, default=256, help="width of the private per-parcel path")
    g.add_argument("--n-private-layers", type=int, default=1, help="private Mamba-3 layers before the encoder")
    g.add_argument("--n-post-layers", type=int, default=1,
                   help="private Mamba-3 layers after the read-out (0 = one FFN block)")
    g.add_argument("--no-session-decoder", action="store_true",
                   help="drop the session scale-and-shift on the decoder read-out")
    g.add_argument("--d-state", type=int, default=64)
    g.add_argument("--headdim", type=int, default=64)
    g.add_argument("--expand", type=int, default=2)
    g.add_argument("--mimo-rank", type=int, default=4, help="kernel requires >= 4")
    g.add_argument("--loss-start", type=int, default=50)
    g.add_argument("--sess-emb-hidden-dim", type=int, default=128,
                   help="hidden width of the session-embedding MLP (features -> session emb)")
    g.add_argument("--no-session-embedding", action="store_true",
                   help="no session embedding (and so no session scale-and-shift): condition on the context alone")


def model_kwargs(args, n_parcels, vocab_size, sess_emb_feat_dim):
    """__init__ kwargs from the parsed arguments and the data dimensions."""
    return dict(
        n_parcels=n_parcels,
        vocab_size=vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        d_private=args.d_private,
        n_private_layers=args.n_private_layers,
        n_post_layers=args.n_post_layers,
        session_decoder=not args.no_session_decoder,
        d_state=args.d_state,
        expand=args.expand,
        headdim=args.headdim,
        mimo_rank=args.mimo_rank,
        is_outproj_norm=True,
        loss_start=args.loss_start,
        sess_emb_feat_dim=0 if args.no_session_embedding else sess_emb_feat_dim,
        sess_emb_hidden_dim=args.sess_emb_hidden_dim,
    )
