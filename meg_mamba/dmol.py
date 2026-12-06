"""Discretized mixture of logistics (DMoL) over ordered amplitude bins.

Used by the ``dmol`` output head (``--head dmol``). The tokens must be ordered amplitude
bins on [-1, 1], as the mu-law tokenizer produces: token 0 holds values at or below -1,
token V-1 values at or above 1, and tokens 1..V-2 split (-1, 1) into equal-width bins
(edges ``linspace(-1, 1, V-1)``).

The head outputs ``3 * n_mix`` numbers per position: mixture logits, centres and log
scales of ``n_mix`` logistic distributions. The probability of a bin is the mixture's
mass over the bin; the two end bins take the tails out to -inf and +inf, so the V
probabilities sum to 1.

Reference: Salimans et al. (2017), PixelCNN++.
"""

import torch
import torch.nn.functional as F

LOG_SCALE_MIN = -7.0
LOG_SCALE_MAX = 3.0
OUTER_EDGE = 1e3  # stands in for +-inf at the ends; keeps the gradients finite


def bin_edges(vocab_size):
    """(V+1,) edges of the V bins: [-OUTER_EDGE, linspace(-1, 1, V-1), OUTER_EDGE]."""
    inner = torch.linspace(-1.0, 1.0, vocab_size - 1, dtype=torch.float32)
    outer = torch.tensor([OUTER_EDGE], dtype=torch.float32)
    return torch.cat([-outer, inner, outer])


def split_params(out, n_mix):
    """Head output (..., 3*n_mix) -> log mixture weights, centres, inverse scales (float32)."""
    out = out.float()
    log_w = F.log_softmax(out[..., :n_mix], dim=-1)
    mu = out[..., n_mix:2 * n_mix]
    log_s = out[..., 2 * n_mix:].clamp(LOG_SCALE_MIN, LOG_SCALE_MAX)
    return log_w, mu, torch.exp(-log_s)


def log_bin_mass(lo, hi, mu, inv_s):
    """log P(lo < x < hi) for x ~ Logistic(mu, 1/inv_s); arguments broadcast, hi > lo.

    Uses sigmoid(a) - sigmoid(b) = sigmoid(a) * sigmoid(-b) * (1 - exp(b - a)).
    """
    a = (hi - mu) * inv_s
    b = (lo - mu) * inv_s
    return F.logsigmoid(a) + F.logsigmoid(-b) + torch.log(-torch.expm1(b - a))


def target_log_prob(out, target, edges, n_mix):
    """log P(target bin): out (..., 3*n_mix), target (...) int -> (...)."""
    log_w, mu, inv_s = split_params(out, n_mix)
    target = target.long()
    lo = edges[target].unsqueeze(-1)
    hi = edges[target + 1].unsqueeze(-1)
    return torch.logsumexp(log_w + log_bin_mass(lo, hi, mu, inv_s), dim=-1)


def log_probs(out, edges, n_mix):
    """log P of every bin: out (..., 3*n_mix) -> (..., V). Memory scales with V * n_mix per position."""
    log_w, mu, inv_s = split_params(out, n_mix)
    lo = edges[:-1].unsqueeze(-1)  # (V, 1)
    hi = edges[1:].unsqueeze(-1)
    mass = log_bin_mass(lo, hi, mu.unsqueeze(-2), inv_s.unsqueeze(-2))  # (..., V, n_mix)
    return torch.logsumexp(log_w.unsqueeze(-2) + mass, dim=-1)
