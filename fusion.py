"""Label-wise rank fusion of the DL and ML branches (fixed-reference ECDF).

For every outer fold and every localization label, the validation predictions
of the DL branch and the ML branch define two fixed reference distributions.
A score x is mapped to its mid-rank empirical CDF value against the reference:

    F(x) = (#{r < x} + 0.5 * #{r == x}) / n_ref,   clipped to [0, 1]

The validation scores of both branches are transformed with the same fixed
references, and the mixing weight alpha of the DL branch is selected from the
grid {0.00, 0.05, ..., 1.00} to maximise validation AUPR (the first maximum in
grid order is kept; if the validation label has fewer than two classes or no
finite AUPR, alpha falls back to 0.5):

    fused = alpha * F_dl(dl_score) + (1 - alpha) * F_ml(ml_score)

Test predictions are transformed independently per sample, each using only its
own branch scores and the fixed validation-derived reference distributions.
No test-set ranking, pooled OOF ranking or test label is used to build the
references or select alpha.  The fused output is a rank-normalized score in
[0, 1], not a calibrated probability.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

CLASS_NAMES = [
    "Cytoplasm",
    "Exosome",
    "Nucleolus",
    "Nucleus",
    "Extracellular vesicle",
    "Microvesicle",
    "Mitochondrion",
]
ALPHAS = np.round(np.arange(21, dtype=np.float64) * 0.05, 2)
FALLBACK_ALPHA = 0.5
TIE_RULE = "first_max_strict_greater_in_grid_order"
FALLBACK_RULE = "fixed_alpha_0.5_equal_weight"


def _aupr(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def rank_ecdf_fixed(values: np.ndarray, ref_sorted: np.ndarray) -> np.ndarray:
    """Mid-rank empirical CDF evaluated at `values` against a fixed sorted reference."""
    values_arr = np.asarray(values, dtype=np.float64)
    shape = values_arr.shape
    flat = values_arr.ravel()
    ref = np.sort(np.asarray(ref_sorted, dtype=np.float64).ravel())
    if ref.size == 0:
        raise ValueError("Empty fixed reference distribution")
    if not np.isfinite(ref).all():
        raise ValueError("Fixed reference contains NaN/Inf")
    out = np.full(flat.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(flat)
    if finite.any():
        x = flat[finite]
        left = np.searchsorted(ref, x, side="left")
        right = np.searchsorted(ref, x, side="right")
        f = (left.astype(np.float64) + 0.5 * (right - left).astype(np.float64)) / float(ref.size)
        out[finite] = np.clip(f, 0.0, 1.0)
    return out.reshape(shape)


def fixed_references(val_prob: np.ndarray):
    """Per-label sorted finite validation scores."""
    val_prob = np.asarray(val_prob, dtype=np.float64)
    refs = []
    for c in range(val_prob.shape[1]):
        v = val_prob[:, c]
        v = v[np.isfinite(v)]
        if v.size == 0:
            raise ValueError(f"No finite validation predictions for label {CLASS_NAMES[c]}")
        refs.append(np.sort(v))
    return refs


def ecdf_transform(prob: np.ndarray, refs) -> np.ndarray:
    prob = np.asarray(prob, dtype=np.float64)
    out = np.empty_like(prob, dtype=np.float64)
    for c in range(prob.shape[1]):
        out[:, c] = rank_ecdf_fixed(prob[:, c], refs[c])
    return out


def select_alphas(y_val: np.ndarray, dl_scores: np.ndarray, ml_scores: np.ndarray, fold_no: int):
    """Choose the per-label DL mixing weight on validation data only."""
    y_val = np.asarray(y_val)
    dl_scores = np.asarray(dl_scores, dtype=np.float64)
    ml_scores = np.asarray(ml_scores, dtype=np.float64)
    n_labels = y_val.shape[1]
    selected = np.full(n_labels, np.nan, dtype=np.float64)
    best_alpr = np.full(n_labels, np.nan, dtype=np.float64)
    records = []
    for c in range(n_labels):
        label = CLASS_NAMES[c]
        yc = y_val[:, c].astype(int)
        detail = []
        if len(np.unique(yc)) < 2:
            alpha = FALLBACK_ALPHA
            best = float("nan")
            fallback = True
            reason = "validation_single_class"
        else:
            alpha = FALLBACK_ALPHA
            best_score = -np.inf
            for a in ALPHAS:
                pred_c = a * dl_scores[:, c] + (1.0 - a) * ml_scores[:, c]
                aupr = _aupr(yc, pred_c)
                detail.append((float(a), aupr))
                if np.isfinite(aupr) and aupr > best_score:
                    best_score = float(aupr)
                    alpha = float(a)
            if np.isfinite(best_score):
                best = best_score
                fallback = False
                reason = ""
            else:
                alpha = FALLBACK_ALPHA
                best = float("nan")
                fallback = True
                reason = "no_finite_validation_aupr"
        selected[c] = alpha
        best_alpr[c] = best
        records.append(
            {
                "fold": int(fold_no),
                "label": label,
                "n_val": int(len(yc)),
                "n_val_pos": int(yc.sum()),
                "alpha": float(alpha),
                "best_val_aupr": float(best) if np.isfinite(best) else None,
                "fallback_used": bool(fallback),
                "fallback_reason": reason,
                "grid": ";".join(f"{a:.2f}:{v:.6f}" if np.isfinite(v) else f"{a:.2f}:nan" for a, v in detail),
            }
        )
    return {
        "alphas": selected,
        "best_val_aupr": best_alpr,
        "records": records,
        "tie_rule": TIE_RULE,
        "fallback_rule": FALLBACK_RULE,
    }


def fit_fusion_fold(fold_no: int, y_val: np.ndarray, dl_val: np.ndarray, ml_val: np.ndarray) -> dict:
    """Fit fixed ECDF references and per-label mixing weights from validation data."""
    dl_val = np.asarray(dl_val, dtype=np.float64)
    ml_val = np.asarray(ml_val, dtype=np.float64)
    refs_dl = fixed_references(dl_val)
    refs_ml = fixed_references(ml_val)
    dl_val_ecdf = ecdf_transform(dl_val, refs_dl)
    ml_val_ecdf = ecdf_transform(ml_val, refs_ml)
    res = select_alphas(y_val, dl_val_ecdf, ml_val_ecdf, fold_no=fold_no)
    return {
        "fold": int(fold_no),
        "alphas": res["alphas"],
        "best_val_aupr": res["best_val_aupr"],
        "records": res["records"],
        "refs_dl": refs_dl,
        "refs_ml": refs_ml,
        "tie_rule": TIE_RULE,
        "fallback_rule": FALLBACK_RULE,
        "reference_formula": "F(x)=(#{r<x}+0.5*#{r==x})/n_ref clipped [0,1]",
    }


def apply_fusion_test(dl_test: np.ndarray, ml_test: np.ndarray, params: dict) -> np.ndarray:
    """Per-sample independent fusion of test predictions using fixed references."""
    alpha = np.asarray(params["alphas"], dtype=np.float64).reshape(1, -1)
    dl_e = ecdf_transform(dl_test, params["refs_dl"])
    ml_e = ecdf_transform(ml_test, params["refs_ml"])
    fused = alpha * dl_e + (1.0 - alpha) * ml_e
    return fused.astype(np.float32)
