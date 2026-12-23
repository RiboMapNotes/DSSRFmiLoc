#!/usr/bin/env python3
"""DSSRF-miLoc: end-to-end 10-fold cross-validation.

One command trains and evaluates the full model from the feature inputs:

    python main.py

The terminal prints plain line-by-line logs (no progress bars or in-place
updates): a start banner, one block per fold with concise stage lines, one
line per TensorFlow epoch via a custom callback (no step counts or timings),
the fold AUC/AUPR, and finally the mean +/- standard deviation of AUC and AUPR
together with the total runtime.  All logs are written in English with plain
print statements and flushed immediately.

``--smoke`` runs fold 1 only with 2 DL epochs and 20 LightGBM trees as a quick
installation check; smoke results are NOT formal model results.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

# Silence TensorFlow C++ info/warning banners before TensorFlow is imported.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.utils import shuffle as sk_shuffle

import features
import fusion
import model

ROOT = Path(__file__).resolve().parent

N_SAMPLES = features.N_SAMPLES
N_SPLITS = 10
SPLIT_SEED = 42
N_CLASSES = len(model.CLASS_NAMES)
BETA_DL_BRANCH = 0.075  # dl_final = (1 - beta) * dl_main + beta * dl_rna
EV_LABEL = "Extracellular vesicle"
NUC_LABEL = "Nucleolus"

# Backward-compatible alias; feature loading itself lives in features.py.
read_labels = features.read_labels


def build_folds(n_samples: int = N_SAMPLES, n_splits: int = N_SPLITS, seed: int = SPLIT_SEED):
    """Fixed shuffled 10-fold split with a validation slice carved from training data.

    For fold i: test = shuffled[i*104:(i+1)*104] (104 rows);
    validation = first 93 rows of the remaining 937; train = other 844 rows.
    The sample at index 860 is never part of any test fold.
    """
    shuffled = sk_shuffle(np.arange(n_samples), random_state=seed)
    fold_size = n_samples // n_splits
    folds = []
    for i in range(n_splits):
        test_start = i * fold_size
        test_end = (i + 1) * fold_size
        test_idx = shuffled[test_start:test_end]
        train_idx = np.concatenate([shuffled[:test_start], shuffled[test_end:]])
        val_size = max(1, len(train_idx) // n_splits)
        val_idx = train_idx[:val_size]
        train_idx = train_idx[val_size:]
        folds.append(
            {
                "fold": i + 1,
                "train_indices": train_idx.astype(int).tolist(),
                "validation_indices": val_idx.astype(int).tolist(),
                "test_indices": test_idx.astype(int).tolist(),
            }
        )
    return folds


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def metric_1d(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(y_true, y_score)), float(average_precision_score(y_true, y_score))


def macro_metrics(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    aucs, auprs = [], []
    for c in range(y_true.shape[1]):
        auc, aupr = metric_1d(y_true[:, c], y_score[:, c])
        if np.isfinite(auc):
            aucs.append(auc)
        if np.isfinite(aupr):
            auprs.append(aupr)
    if not aucs:
        return float("nan"), float("nan")
    return float(np.mean(aucs)), float(np.mean(auprs))


def _mean_std(values):
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std(ddof=0))


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (ROOT / path)


def run(args) -> int:
    data_dir = _resolve(args.data_dir)
    feature_dir = _resolve(args.feature_dir)
    out_dir = _resolve(args.output_dir) if args.output_dir else ROOT / (
        "outputs_smoke" if args.smoke else "outputs"
    )
    smoke = bool(args.smoke)
    t_total = time.time()

    print("=" * 50, flush=True)
    print("DSSRF-miLoc", flush=True)
    if smoke:
        print("SMOKE TEST - 1 fold, 2 DL epochs, 20 LightGBM trees", flush=True)
    else:
        print("10-Fold Cross-Validation", flush=True)
    print("=" * 50, flush=True)

    ids = features.read_ids(data_dir)
    labels, _ = features.read_labels(data_dir)
    folds = build_folds(len(ids), N_SPLITS, SPLIT_SEED)
    if str(args.folds).strip().lower() == "all":
        folds_run = [int(f["fold"]) for f in folds]
    else:
        folds_run = [int(x) for x in str(args.folds).replace(" ", ",").split(",") if x.strip()]
    if smoke:
        folds_run = [1]
    folds_run = sorted(set(folds_run))

    # All feature loading, validation, alignment and concatenation is delegated
    # to features.py; no feature names, dimensions or paths are printed.
    feat = features.load_features(data_dir, feature_dir, ids)
    arrays = features.build_dl_inputs(feat)
    dl_epochs = 2 if smoke else None
    lgb_trees = 20 if smoke else None

    fold_aucs, fold_auprs = [], []
    fold_rows = []

    for fold in folds:
        fold_no = int(fold["fold"])
        if fold_no not in folds_run:
            continue
        t_fold = time.time()
        train_idx = np.asarray(fold["train_indices"], dtype=int)
        val_idx = np.asarray(fold["validation_indices"], dtype=int)
        test_idx = np.asarray(fold["test_indices"], dtype=int)

        print(f"Fold {fold_no:02d}/{len(folds_run):02d}", flush=True)
        print("-" * 50, flush=True)

        # 1) fold-wise RNA-FM preprocessing (fit on training fold only)
        rna_fold, _ = features.build_fold_rna_features(feat, train_idx)

        # 2) DL main branch (self-attention)
        print("Self-Attention Training", flush=True)
        dl_main = model.train_dl_main_fold(
            arrays, labels, fold, epochs=dl_epochs,
        )

        # 3) DL RNA-FM residual branch
        print("RNA Semantic Training", flush=True)
        dl_rna = model.train_dl_rna_fold(
            rna_fold, labels, fold, epochs=dl_epochs,
        )

        # 4) LightGBM branches (9 classifiers: 7 baseline + 2 label-specific)
        print("LightGBM Training", flush=True)
        x_baseline = features.build_ml_inputs(feat, rna_fold)
        ml_base = model.train_lgb_baseline_fold(
            x_baseline, labels, fold, n_estimators=lgb_trees,
        )
        x_ev = features.build_label_inputs(feat, rna_fold, EV_LABEL)
        x_nuc = features.build_label_inputs(feat, rna_fold, NUC_LABEL)
        ml_ev = model.train_lgb_label_specific_fold(
            x_ev, labels[:, model.LABEL_SPECIFIC_CONFIGS[EV_LABEL]["label_idx"]],
            fold, EV_LABEL, fold_no, n_estimators=lgb_trees,
        )
        ml_nuc = model.train_lgb_label_specific_fold(
            x_nuc, labels[:, model.LABEL_SPECIFIC_CONFIGS[NUC_LABEL]["label_idx"]],
            fold, NUC_LABEL, fold_no, n_estimators=lgb_trees,
        )

        # 5) branch-level combining + label-wise rank fusion (fit on validation only)
        dl_val = (1.0 - BETA_DL_BRANCH) * dl_main["val_pred"] + BETA_DL_BRANCH * dl_rna["val_pred"]
        ml_val = ml_base["val_pred"].copy()
        ml_val[:, model.LABEL_SPECIFIC_CONFIGS[EV_LABEL]["label_idx"]] = ml_ev["val_pred"]
        ml_val[:, model.LABEL_SPECIFIC_CONFIGS[NUC_LABEL]["label_idx"]] = ml_nuc["val_pred"]
        params = fusion.fit_fusion_fold(fold_no, labels[val_idx], dl_val, ml_val)

        dl_test = (1.0 - BETA_DL_BRANCH) * dl_main["test_pred"] + BETA_DL_BRANCH * dl_rna["test_pred"]
        ml_test = ml_base["test_pred"].copy()
        ml_test[:, model.LABEL_SPECIFIC_CONFIGS[EV_LABEL]["label_idx"]] = ml_ev["test_pred"]
        ml_test[:, model.LABEL_SPECIFIC_CONFIGS[NUC_LABEL]["label_idx"]] = ml_nuc["test_pred"]
        fused_test = fusion.apply_fusion_test(dl_test, ml_test, params)
        if not np.isfinite(fused_test).all():
            raise ValueError(f"Non-finite fused predictions at fold {fold_no}")

        # Per-fold test predictions and true labels are evaluated in memory;
        # no cross-fold prediction matrix or OOF artifact is persisted.
        y_test = labels[test_idx]
        fold_auc, fold_aupr = macro_metrics(y_test, fused_test)
        fold_aucs.append(fold_auc)
        fold_auprs.append(fold_aupr)
        fold_rows.append(
            {
                "fold": fold_no,
                "auc": fold_auc,
                "aupr": fold_aupr,
                "test_size": int(len(test_idx)),
                "seconds": time.time() - t_fold,
            }
        )
        print("Training completed.", flush=True)
        print(
            f"Fold {fold_no:02d}/{len(folds_run):02d} | AUC: {fold_auc:.4f} | AUPR: {fold_aupr:.4f}",
            flush=True,
        )

    auc_mean, auc_std = _mean_std(fold_aucs)
    aupr_mean, aupr_std = _mean_std(fold_auprs)

    # Only a compact result file is written: per-fold primary metrics and the
    # final mean +/- standard deviation. No OOF/auxiliary artifacts.
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "evaluation_results.txt"
    lines = ["DSSRF-miLoc evaluation results", ""]
    for r in fold_rows:
        lines.append(f"Fold {r['fold']:02d}/{len(folds_run):02d} | AUC={r['auc']:.4f} | AUPR={r['aupr']:.4f}")
    lines += [
        "",
        f"AUC  {auc_mean:.4f} +/- {auc_std:.4f}",
        f"AUPR {aupr_mean:.4f} +/- {aupr_std:.4f}",
    ]
    result_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("=" * 50, flush=True)
    print("Final Results" + (" (SMOKE TEST)" if smoke else ""), flush=True)
    print("=" * 50, flush=True)
    print(f"AUC   {auc_mean:.4f} ± {auc_std:.4f}", flush=True)
    print(f"AUPR  {aupr_mean:.4f} ± {aupr_std:.4f}", flush=True)
    print("=" * 50, flush=True)
    total_seconds = int(round(time.time() - t_total))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"Total time: {hours:02d}:{minutes:02d}:{seconds:02d}", flush=True)
    if args.verbose:
        _print_fold_table(fold_rows)
    return 0


def _print_fold_table(fold_rows) -> None:
    print("-" * 50, flush=True)
    for r in fold_rows:
        print(
            f"Fold {r['fold']:02d} | AUC={r['auc']:.4f} | AUPR={r['aupr']:.4f} "
            f"| n_test={r['test_size']} | {r['seconds']:.1f}s",
            flush=True,
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data", help="directory with dataset and raw feature inputs")
    parser.add_argument("--feature-dir", default="feature", help="directory with Node2Vec initial embeddings")
    parser.add_argument("--output-dir", default=None, help="output directory (default: outputs, or outputs_smoke)")
    parser.add_argument("--folds", default="all", help="'all' or comma-separated fold numbers")
    parser.add_argument("--smoke", action="store_true", help="quick 1-fold sanity check with reduced epochs/trees")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="also print the per-fold timing table",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
