"""Evaluate one estimate per engine at the last visible cycle."""

import numpy as np


def score_rul(actual, predicted, cutoff=30):
    """Score RUL predictions in cycles. Error is predicted minus actual."""
    a, p, c = map(np.asarray, (actual, predicted, cutoff))
    if any(x.dtype.kind not in "iuf" for x in (a, p, c)):
        raise ValueError("inputs must be real numeric values")
    if a.ndim != 1 or a.size == 0 or p.shape != a.shape or c.ndim != 0:
        raise ValueError("need aligned nonempty 1-D arrays and a scalar cutoff")
    a, p, c = (x.astype(float) for x in (a, p, c))
    if not all(np.isfinite(x).all() for x in (a, p, c)):
        raise ValueError("inputs must be finite")

    with np.errstate(over="ignore"):
        e = p - a
        nasa = np.expm1(np.where(e < 0, -e / 13, e / 10)).sum()
    if not np.isfinite(nasa):
        raise OverflowError("NASA score exceeds floating-point range")

    near = e[a <= c]
    return {
        "n": int(e.size),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "nasa_score": float(nasa),
        "near_n": int(near.size),
        "near_rmse": float(np.sqrt(np.mean(near**2))) if near.size else None,
        "near_mae": float(np.mean(np.abs(near))) if near.size else None,
    }
