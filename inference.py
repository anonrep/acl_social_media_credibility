"""Bootstrap intervals, multiplicity correction and weighted associations."""

import numpy as np
from scipy.stats import norm


def holm(frame, p="p", out="p_holm"):
    frame = frame.copy()
    v = frame[p].to_numpy(float)
    ok = np.flatnonzero(np.isfinite(v))
    idx = ok[np.argsort(v[ok])]
    adj = np.full(len(v), np.nan)
    adj[idx] = np.minimum(1, np.maximum.accumulate(v[idx] * (len(idx) - np.arange(len(idx)))))
    frame[out] = adj
    return frame


def interval(estimate, draws):
    draws = np.asarray(draws)
    finite = draws[np.isfinite(draws)]
    if len(finite) < 10:
        return dict(estimate=float(estimate), ci_low=np.nan, ci_high=np.nan, se=np.nan, p=np.nan)
    se = float(finite.std(ddof=1))
    lo, hi = np.quantile(finite, [0.025, 0.975])
    p = (
        float(2 * norm.sf(abs(estimate) / se))
        if se > 0
        else (1.0 if abs(estimate) < 1e-12 else 0.0)
    )
    return dict(estimate=float(estimate), ci_low=float(lo), ci_high=float(hi), se=se, p=p)


def bootstrap_weights(meta, B, seed):
    rng = np.random.default_rng(seed)
    n = len(meta)
    W = np.zeros((B, n), dtype=np.float32)
    for _, idx in meta.groupby(["language", "platform_family", "month"], sort=True).indices.items():
        W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=B)
    W *= meta.weight_to_dense_non_tiktok.to_numpy(dtype=np.float32)
    W /= W.sum(axis=1, keepdims=True)
    return W


def ph(x, y, w):
    w = np.asarray(w, float)
    w = w / w.sum(axis=-1, keepdims=True)
    px = w @ x
    py = w @ y
    return (w @ (x * y) - px * py) / np.sqrt(px * (1 - px) * py * (1 - py))


def values(X, Y, W, definition="false_rest"):
    n, m, k = X.shape
    x = X.reshape(n, m * k)
    mask = (
        np.ones_like(Y, float)
        if definition == "false_rest"
        else ((Y != 2) if definition == "exclude_unproven" else np.isin(Y, [0, 4])).astype(float)
    )
    y = (
        np.isin(Y, [3, 4]).astype(float)
        if definition != "false_true_only"
        else (Y == 4).astype(float)
    )
    z = np.column_stack(
        [
            mask,
            y,
            (x[:, :, None] * mask[:, None, :]).reshape(n, -1),
            (x[:, :, None] * y[:, None, :]).reshape(n, -1),
        ]
    ).astype(np.float32)
    v = np.atleast_2d(W @ z)
    mass = v[:, :3]
    py = v[:, 3:6] / mass
    px = v[:, 6 : 6 + m * k * 3].reshape(-1, m * k, 3) / mass[:, None, :]
    xy = v[:, 6 + m * k * 3 :].reshape(-1, m * k, 3) / mass[:, None, :]
    den = np.sqrt(np.maximum(px * (1 - px) * py[:, None, :] * (1 - py[:, None, :]), 0))
    return (
        np.divide(xy - px * py[:, None, :], den, out=np.full_like(den, np.nan), where=den > 1e-9)
        .reshape(-1, m, k, 3)
        .transpose(0, 2, 1, 3)
    )
