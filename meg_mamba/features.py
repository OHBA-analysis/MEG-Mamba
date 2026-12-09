"""Per-(session, parcel) features for the session embedding.

Two kinds (``prepare.py --features``):

**tokens** (default). For each session s and parcel c, from the whole session, compute:
  - unigram: normalised token-frequency histogram          (feature_bins,)
  - bigram : normalised token-transition matrix, flattened  (feature_bins**2,)

``feature_bins`` defaults to the vocab size. If smaller, token ids are first mapped to
``feature_bins`` contiguous groups (``id * feature_bins // vocab``), which is meaningful
for tokenizations whose ids are ordered by amplitude (mu-law).

Each is ``sqrt``-transformed (variance-stabilising for the skewed compositional
counts), then a **frozen feature-wise standardisation** is applied — mean/std fit
on the TRAIN sessions only (the held-out sessions do not contribute to the stats,
so there's no leakage), applied identically to everyone. The high-dim bigram block
is then PCA-reduced (PCA also fit on train) to keep it compact.

**psd**. For tokenizations whose tokens decode to an amplitude by a lookup
(``token_values``, mu-law's bin centres): the log relative power spectrum of each
parcel. The decoded signal is z-scored per parcel, its PSD estimated by Welch
(2 s Hann windows, 50 % overlap, 0.5 Hz bins) and the log power at 1-45 Hz kept
(89 values), then standardised per frequency with the TRAIN sessions' mean/std.

``compute_session_features`` / ``compute_psd_features`` write (called by ``prepare.py``):

  session_features.npz           feat (n_sessions, n_parcels, F) float32 plus the transform
                                 params; F = feature_bins + bigram_pca (tokens:
                                 [unigram_std | bigram_pca]) or the number of frequencies (psd)
  session_feature_transform.npz  the transform params only, so new sessions can be
                                 featurised identically (``featurize_session``)
"""

from pathlib import Path

import h5py
import numpy as np

from .paths import tokens_path

PSD_WINDOW_S = 2.0
PSD_FMIN, PSD_FMAX = 1.0, 45.0


def coarse_tokens(tokens, vocab, feature_bins):
    """Map token ids 0..vocab-1 to feature_bins contiguous groups."""
    tokens = np.asarray(tokens, np.int64)
    if feature_bins == vocab:
        return tokens
    return tokens * feature_bins // vocab


def _segments(tokens):
    """``tokens`` as a list of (T, C) arrays: one array, or several pieces of a session."""
    return list(tokens) if isinstance(tokens, (list, tuple)) else [tokens]


def per_parcel_counts(tokens, vocab):
    """tokens (T, C) int, or a list of such pieces -> unigram (C, vocab), bigram
    (C, vocab*vocab) frequencies. Bigrams are counted within each piece."""
    segments = _segments(tokens)
    C = segments[0].shape[1]
    uni = np.zeros((C, vocab), np.float64)
    bi = np.zeros((C, vocab * vocab), np.float64)
    for seg in segments:
        for c in range(C):
            col = seg[:, c]
            uni[c] += np.bincount(col, minlength=vocab)[:vocab]
            pair = col[:-1].astype(np.int64) * vocab + col[1:].astype(np.int64)
            bi[c] += np.bincount(pair, minlength=vocab * vocab)[:vocab * vocab]
    uni /= uni.sum(1, keepdims=True) + 1e-9
    bi /= bi.sum(1, keepdims=True) + 1e-9
    return uni, bi


def psd_frequencies(sfreq):
    """Frequencies (Hz) of the psd features."""
    f = np.fft.rfftfreq(int(round(PSD_WINDOW_S * sfreq)), 1.0 / sfreq)
    return f[(f >= PSD_FMIN) & (f <= PSD_FMAX)]


def per_parcel_log_psd(tokens, token_values, sfreq):
    """tokens (T, C) int, or a list of such pieces -> log relative PSD (C, n_freqs).

    Each parcel's decoded signal is z-scored over all pieces; the Welch windows of every
    piece are averaged. Pieces shorter than one window are skipped.
    """
    from scipy.signal import welch

    token_values = np.asarray(token_values, np.float64)
    nperseg = int(round(PSD_WINDOW_S * sfreq))
    segments = [token_values[np.asarray(seg, np.int64)] for seg in _segments(tokens)]
    segments = [x for x in segments if x.shape[0] >= nperseg]
    if not segments:
        raise ValueError(f"no piece has {nperseg} samples, the length of one PSD window")
    x = np.concatenate(segments)
    mu, sd = x.mean(0), x.std(0) + 1e-12
    psd, n_windows = 0.0, 0
    for seg in segments:
        f, p = welch((seg - mu) / sd, fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2, axis=0)
        n = 1 + (seg.shape[0] - nperseg) // (nperseg - nperseg // 2)
        psd, n_windows = psd + n * p, n_windows + n
    keep = (f >= PSD_FMIN) & (f <= PSD_FMAX)
    return np.log(psd[keep] / n_windows).T


def featurize_session(tokens, transform):
    """Apply the frozen feature transform to one session's tokens.

    For zero-shot use of a released model on a new recording: turns a session's
    tokens into the per-parcel feature vectors the session-embedding MLP expects,
    using the released ``session_feature_transform.npz`` params.

    tokens:    (T, n_parcels) int, or a list of such pieces of one session.
    transform: the loaded ``session_feature_transform.npz``. Token features: ``vocab,
               u_mu, u_sd, b_mu, b_sd, pca_components, pca_mean`` and optionally
               ``feature_bins``, default ``vocab``. PSD features (``kind == "psd"``):
               ``token_values, sfreq, p_mu, p_sd``.
    Returns (n_parcels, F) float32 — wrap in ``[None]`` and pass to
    ``model.set_session_features`` to condition generation on this single session.
    """
    if "kind" in transform and str(transform["kind"]) == "psd":
        log_psd = per_parcel_log_psd(tokens, transform["token_values"], float(transform["sfreq"]))
        return ((log_psd - transform["p_mu"]) / transform["p_sd"]).astype(np.float32)
    vocab = int(transform["vocab"])
    nb = int(transform["feature_bins"]) if "feature_bins" in transform else vocab
    uni, bi = per_parcel_counts([coarse_tokens(seg, vocab, nb) for seg in _segments(tokens)], nb)
    u = (np.sqrt(uni) - transform["u_mu"]) / transform["u_sd"]            # (C, nb)
    b = (np.sqrt(bi) - transform["b_mu"]) / transform["b_sd"]             # (C, nb^2)
    b_pca = (b - transform["pca_mean"]) @ transform["pca_components"].T   # (C, bigram_pca)
    return np.concatenate([u, b_pca], axis=-1).astype(np.float32)


def compute_psd_features(manifest, holdout_sessions, output_dir, token_values):
    """Build the psd feature table for every session in ``manifest`` and fit the transform.

    ``token_values[i]`` is the amplitude token ``i`` decodes to. The standardisation is
    fit on the non-held-out sessions only.
    """
    entries = manifest["entries"]
    n_parcels = manifest["n_parcels"]
    vocab = int(manifest["vocab_size"])
    sfreq = float(manifest["sfreq"])
    token_values = np.asarray(token_values, np.float64)
    if token_values.shape != (vocab,):
        raise ValueError(f"token_values has shape {token_values.shape}, expected ({vocab},)")
    freqs = psd_frequencies(sfreq)
    n_sessions = max(int(e["index"]) for e in entries) + 1

    P = np.zeros((n_sessions, n_parcels, len(freqs)), np.float32)
    present = []
    for i, e in enumerate(entries):
        s = int(e["index"])
        with h5py.File(tokens_path(e), "r") as h:
            seg = np.asarray(h["tokens"][:], dtype=np.int64)    # whole session
        if seg.max() >= vocab:
            raise ValueError(f"{e['session']}: token id {seg.max()} >= vocab_size {vocab}")
        P[s] = per_parcel_log_psd(seg, token_values, sfreq)
        present.append(s)
        if (i + 1) % 50 == 0 or i + 1 == len(entries):
            print(f"  features {i+1}/{len(entries)}", flush=True)

    holdout = set(int(s) for s in holdout_sessions)
    train_s = np.array([s for s in present if s not in holdout])
    print(f"Fitting the standardisation on {len(train_s)} train sessions "
          f"({len(holdout & set(present))} held out of stats).")
    p_mu = P[train_s].reshape(-1, len(freqs)).mean(0)
    p_sd = P[train_s].reshape(-1, len(freqs)).std(0) + 1e-6
    feat = ((P - p_mu) / p_sd).astype(np.float32)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    transform = dict(kind="psd", vocab=vocab, n_parcels=n_parcels, sfreq=sfreq,
                     token_values=token_values, freqs=freqs, p_mu=p_mu, p_sd=p_sd)
    np.savez(out / "session_features.npz", feat=feat, train_sessions=train_s,
             present=np.array(present), **transform)
    np.savez(out / "session_feature_transform.npz", **transform)
    print(f"feat {feat.shape} (log PSD, {freqs[0]:g}-{freqs[-1]:g} Hz) -> {out}")


def compute_session_features(manifest, holdout_sessions, output_dir, bigram_pca=200,
                             feature_bins=None):
    """Build the token feature table for every session in ``manifest`` and fit the transform.

    The standardisation and PCA are fit on the non-held-out sessions only.
    ``feature_bins`` (default: the vocab size) is the number of token groups counted.
    """
    from sklearn.decomposition import PCA

    entries = manifest["entries"]
    n_parcels = manifest["n_parcels"]
    vocab = int(manifest["vocab_size"])
    nb = int(feature_bins or vocab)
    if not 0 < nb <= vocab:
        raise ValueError(f"feature_bins={nb} must be in 1..vocab_size={vocab}")
    n_sessions = max(int(e["index"]) for e in entries) + 1

    U = np.zeros((n_sessions, n_parcels, nb), np.float32)
    B = np.zeros((n_sessions, n_parcels, nb * nb), np.float32)
    present = []
    for i, e in enumerate(entries):
        s = int(e["index"])
        with h5py.File(tokens_path(e), "r") as h:
            seg = np.asarray(h["tokens"][:], dtype=np.int64)    # whole session
        if seg.max() >= vocab:
            raise ValueError(f"{e['session']}: token id {seg.max()} >= vocab_size {vocab}")
        U[s], B[s] = per_parcel_counts(coarse_tokens(seg, vocab, nb), nb)
        present.append(s)
        if (i + 1) % 50 == 0 or i + 1 == len(entries):
            print(f"  features {i+1}/{len(entries)}", flush=True)

    # sqrt transform (variance-stabilising for the compositional frequencies)
    U = np.sqrt(U)
    B = np.sqrt(B)

    # Frozen transforms fit on train sessions only, over (s, c) samples.
    holdout = set(int(s) for s in holdout_sessions)
    train_s = np.array([s for s in present if s not in holdout])
    print(f"Fitting transforms on {len(train_s)} train sessions "
          f"({len(holdout & set(present))} held out of stats).")

    # unigram: per-bin standardise
    u_mu = U[train_s].reshape(-1, nb).mean(0)
    u_sd = U[train_s].reshape(-1, nb).std(0) + 1e-6
    U_std = (U - u_mu) / u_sd

    # bigram: per-bin standardise, then PCA (both fit on train)
    Btr = B[train_s].reshape(-1, nb * nb)
    b_mu = Btr.mean(0)
    b_sd = Btr.std(0) + 1e-6
    Btr_std = (Btr - b_mu) / b_sd
    k = min(bigram_pca, Btr_std.shape[1], Btr_std.shape[0])
    pca = PCA(n_components=k, svd_solver="randomized", random_state=0).fit(Btr_std)
    del Btr, Btr_std
    B_pca = pca.transform((B.reshape(-1, nb * nb) - b_mu) / b_sd)
    B_pca = B_pca.reshape(n_sessions, n_parcels, k).astype(np.float32)
    print(f"bigram PCA: {k} comps explain "
          f"{pca.explained_variance_ratio_.sum()*100:.1f}% of (standardised) variance")

    feat = np.concatenate([U_std.astype(np.float32), B_pca], axis=-1)  # (S, P, nb+k)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    transform = dict(
        vocab=vocab, feature_bins=nb, n_parcels=n_parcels, bigram_pca=k,
        u_mu=u_mu, u_sd=u_sd, b_mu=b_mu, b_sd=b_sd,
        pca_components=pca.components_, pca_mean=pca.mean_,
    )
    np.savez(out / "session_features.npz", feat=feat, train_sessions=train_s,
             present=np.array(present), **transform)
    np.savez(out / "session_feature_transform.npz", **transform)
    print(f"feat {feat.shape} (unigram {nb} + bigram_pca {k}) -> {out}")
