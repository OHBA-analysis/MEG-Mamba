"""Mu-law tokenizer.

A fixed tokenizer: nothing is trained. Each channel is z-scored over the recording,
mu-law companded (mu = 15) over +/-5 standard deviations and binned into 256 tokens.
Tokens 1..254 are equal-width bins in companded space; tokens 0 and 255 hold values
below -5 and above +5.

    tokens = tokenize(data)          # (n_samples, n_channels) float -> uint8
    data = detokenize(tokens)        # uint8 -> float, in standard deviations
"""

import numpy as np

N_TOKENS = 256
MU = 15
CLIP = 5.0


def _expand(y):
    """Inverse mu-law: companded values in [-1, 1] to standard deviations."""
    return np.sign(y) * (np.expm1(np.abs(y) * np.log1p(MU)) / MU) * CLIP


def _companded_edges():
    y = np.linspace(-1, 1, N_TOKENS - 1)
    y[0] += 1e-10
    y[-1] -= 1e-10
    return y


_Y = _companded_edges()
BIN_EDGES = _expand(_Y)  # (N_TOKENS - 1,) edges between tokens, in standard deviations
BIN_CENTRES = _expand(np.concatenate([[-1.0], (_Y[:-1] + _Y[1:]) / 2, [1.0]]))  # (N_TOKENS,)


def tokenize(data, standardize=True):
    """Tokenize one continuous recording.

    Args:
        data: (n_samples, n_channels) float array.
        standardize: z-score each channel over time first. Pass False for data that is
            already in standard deviations.

    Returns:
        (n_samples, n_channels) uint8 tokens.
    """
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"data must be (n_samples, n_channels), got shape {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError("data has NaN or infinite values")
    if standardize:
        std = data.std(axis=0)
        data = (data - data.mean(axis=0)) / np.where(std == 0.0, 1.0, std)
    return np.digitize(data, BIN_EDGES).astype(np.uint8)


def detokenize(tokens, sample=True, seed=None):
    """Turn tokens back into a continuous recording, in standard deviations.

    Args:
        tokens: integer array of tokens, any shape.
        sample: draw each value uniformly within its token's bin. If False, use the
            bin centre. Tokens 0 and 255 give -5 and +5 either way.
        seed: seed for the draws.

    Returns:
        float64 array of the same shape.
    """
    tokens = np.asarray(tokens).astype(np.int64)
    if tokens.size and (tokens.min() < 0 or tokens.max() >= N_TOKENS):
        raise ValueError(f"tokens must be in 0..{N_TOKENS - 1}")
    if not sample:
        return BIN_CENTRES[tokens]
    lower = np.concatenate([[BIN_EDGES[0]], BIN_EDGES])
    upper = np.concatenate([BIN_EDGES, [BIN_EDGES[-1]]])
    u = np.random.default_rng(seed).random(tokens.shape)
    return lower[tokens] + u * (upper[tokens] - lower[tokens])
