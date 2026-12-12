"""Shrinkage curve: volume against water content, with a two-line fit.
Above the breakpoint soil shrinks about in step with water loss; below it, volume levels off.
The breakpoint is an ESTIMATE of the shrinkage limit. Compare it with a lab test."""
import numpy as np


def fit(w, v):
    w, v = np.asarray(w, float), np.asarray(v, float)
    ok = np.isfinite(w) & np.isfinite(v)
    w, v = w[ok], v[ok]
    if len(w) < 6:
        raise ValueError("Need at least 6 measurements for a shrinkage curve.")
    order = np.argsort(w)
    w, v = w[order], v[order]
    best = None
    for k in range(3, len(w) - 2):  # at least 3 points each side
        bp = w[k]
        # continuous two-segment fit: flat below bp, sloped above
        X = np.c_[np.ones_like(w), np.maximum(w - bp, 0)]
        coef, *_ = np.linalg.lstsq(X, v, rcond=None)
        sse = float(((X @ coef - v) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, bp, coef)
    sse, bp, (v_min, slope) = best
    rmse = float(np.sqrt(sse / len(w)))
    ss_tot = float(((v - v.mean()) ** 2).sum()) or 1.0
    return {"shrinkage_limit_pct": float(bp), "final_volume": float(v_min), "slope": float(slope),
            "rmse": rmse, "r2": 1 - sse / ss_tot,
            "curve": lambda x: v_min + slope * np.maximum(np.asarray(x, float) - bp, 0)}
