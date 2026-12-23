"""Unified feature loading, validation, alignment and matrix assembly.

This module is the single entry point for all feature inputs consumed by
DSSRF-miLoc. It keeps the original feature names, block order, dtypes and
data sources traceable while leaving ``main.py`` focused on cross-validation,
training, prediction, decision fusion and evaluation.

Public interface
----------------
* ``load_features(data_dir, feature_dir, ids=None)``: load and validate every
  input block once, aligned to the 1041-miRNA row axis.
* ``build_dl_inputs(features)``: ordered 6-array input list for the DL main
  branch (four encoded structural views + CoLoc + Seq64).
* ``build_fold_rna_features(features, train_idx)``: fold-wise RNA-FM
  StandardScaler + PCA (fitted on the training fold only, never outside it).
* ``build_ml_inputs(features, rna_fold, components=None)``: concatenate
  feature blocks in the exact order used by the LightGBM branches.
* ``build_label_inputs(features, rna_fold, label_name)``: label-specific
  concatenation validated against the corresponding model configuration.

All preprocessing with a fitted state (RNA-FM scaler/PCA, per-branch
StandardScaler inside ``model.py``) remains strictly fold-wise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import model
from feature_extraction import graph_views, rnafm

N_SAMPLES = 1041
N_CLASSES = len(model.CLASS_NAMES)

# Ordered component names for the released model; changing these orders changes
# the model inputs and is therefore forbidden.
DL_INPUT_COMPONENTS = tuple(model.STRUCT_VIEWS) + ("coloc", "seq64")
ML_BASELINE_COMPONENTS = (
    "disease", "drug", "mrna", "target", "coloc", "seq64", "rnafm"
)

# Static provenance record (documentation only; never printed during a run).
FEATURE_SOURCES: Dict[str, object] = {
    "ids": "data/miRNA_ID_1041.txt",
    "labels": "data/miRNA_localization.csv",
    "structural_views": {
        view: (
            f"data/{raw}",
            f"feature/init_node2vec_{view}_256d.csv",
        )
        for view, raw in (
            ("disease", "miRNA_disease.csv"),
            ("drug", "miRNA_drug_ncRNAdrug_binary.npy"),
            ("mrna", "miRNA_mRNA_matrix.txt"),
            ("target", "miRNA_target_mapping.csv"),
        )
    },
    "ml_views": {
        view: f"feature/ml_views/edgegcn_{view}_256d.csv"
        for view in model.STRUCT_VIEWS
    },
    "coloc": "data/miRNA_mRNA_co-localization_feature.csv",
    "seq64": "data/miRNA_seq_feature_64.csv",
    "rnafm": "data/" + rnafm.RAW_NPZ_NAME,
}


def read_ids(data_dir: Path) -> list:
    """Return the 1041 miRNA identifiers defining the row axis."""
    return graph_views.read_ids(Path(data_dir))


def read_labels(data_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Return (labels float32 (1041, 7), labeled_mask bool (1041,))."""
    path = Path(data_dir) / "miRNA_localization.csv"
    labels = pd.read_csv(path, header=None).values.astype(np.float32)
    if labels.shape != (N_SAMPLES, N_CLASSES):
        raise ValueError(f"{path}: shape {labels.shape}, expected {(N_SAMPLES, N_CLASSES)}")
    labeled_mask = labels.sum(axis=1) > 0
    return labels, labeled_mask


def _require_rows(arr: np.ndarray, n_rows: int, name: str) -> None:
    if arr.shape[0] != n_rows:
        raise ValueError(f"{name}: {arr.shape[0]} rows, expected {n_rows}")


def check_alignment(features: dict, n_samples: Optional[int] = None) -> None:
    """Verify that every feature block is aligned to the same sample axis."""
    n = len(features["ids"]) if n_samples is None else int(n_samples)
    if n != N_SAMPLES:
        raise ValueError(f"Expected {N_SAMPLES} samples, got {n}")
    for name, arr in features["structural_views"].items():
        if arr.shape != (n, graph_views.VIEW_DIM) or arr.dtype != np.float32:
            raise ValueError(f"Encoded structural view '{name}' has shape/dtype {arr.shape}/{arr.dtype}")
    for name, arr in features["ml_views"].items():
        if arr.shape != (n, graph_views.VIEW_DIM) or arr.dtype != np.float32:
            raise ValueError(f"ML structural block '{name}' has shape/dtype {arr.shape}/{arr.dtype}")
    for name, expected_dim in (
        ("coloc", model.DL_MAIN_CONFIG["coloc_dim"]),
        ("seq64", model.DL_MAIN_CONFIG["seq_dim"]),
    ):
        arr = features[name]
        if arr.shape != (n, expected_dim) or arr.dtype != np.float32:
            raise ValueError(f"{name} has shape/dtype {arr.shape}/{arr.dtype}, expected {(n, expected_dim)}/float32")
    raw_rna, valid_rna = features["raw_rna"], features["valid_rna"]
    if raw_rna.shape != (n, rnafm.RAW_DIM) or raw_rna.dtype != np.float32:
        raise ValueError(f"raw RNA-FM has shape/dtype {raw_rna.shape}/{raw_rna.dtype}")
    if valid_rna.shape != (n,) or valid_rna.dtype != np.bool_:
        raise ValueError(f"RNA-FM available mask has shape/dtype {valid_rna.shape}/{valid_rna.dtype}")


def load_features(data_dir: Path, feature_dir: Path, ids: Optional[Sequence[str]] = None) -> dict:
    """Load all feature blocks once and validate shape / dtype / sample alignment.

    The four DL structural views are computed from the raw matrices and the
    precomputed 256-d Node2Vec initial embeddings; the four ML structural blocks
    are the released precomputed EdgeGCN features. Both sets are label-free and
    constructed on the full 1041-node graph (transductive setting).
    """
    data_dir = Path(data_dir)
    feature_dir = Path(feature_dir)
    if ids is None:
        ids = read_ids(data_dir)
    else:
        ids = list(ids)
        if len(ids) != N_SAMPLES:
            raise ValueError(f"Expected {N_SAMPLES} miRNA IDs, got {len(ids)}")

    views = graph_views.build_structural_views(data_dir, feature_dir, ids)
    ml_views = graph_views.load_ml_views(feature_dir, ids)
    coloc = graph_views.load_coloc(data_dir, ids)
    seq64 = graph_views.load_seq64(data_dir, ids)
    raw_rna, valid_rna = rnafm.arm_aware_mean_pooling(data_dir / rnafm.RAW_NPZ_NAME, ids)

    features = {
        "ids": ids,
        "structural_views": views,
        "ml_views": ml_views,
        "coloc": coloc,
        "seq64": seq64,
        "raw_rna": raw_rna,
        "valid_rna": valid_rna,
        "components": {
            "dl": DL_INPUT_COMPONENTS,
            "ml_baseline": ML_BASELINE_COMPONENTS,
        },
        "sources": FEATURE_SOURCES,
    }
    check_alignment(features)
    return features


def build_dl_inputs(features: dict) -> list:
    """Return the exact ordered array list consumed by the DL main branch."""
    return [features["structural_views"][v] for v in model.STRUCT_VIEWS] + [
        features["coloc"],
        features["seq64"],
    ]


def build_fold_rna_features(
    features: dict,
    train_idx: np.ndarray,
    dim: int = rnafm.RNA_DIM,
    pca_seed: int = rnafm.PCA_SEED,
):
    """Fit StandardScaler + PCA on valid training-fold rows only, transform all rows.

    Must be called inside each cross-validation fold with that fold's training
    indices; fitting on all samples or on validation/test rows is forbidden.
    """
    return rnafm.foldwise_pca_features(
        features["raw_rna"],
        features["valid_rna"],
        train_idx,
        dim=dim,
        pca_seed=pca_seed,
    )


def build_ml_inputs(
    features: dict,
    rna_fold: np.ndarray,
    components: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Concatenate feature blocks in the exact order required by the ML branches."""
    if components is None:
        components = ML_BASELINE_COMPONENTS
    blocks = {
        "disease": features["ml_views"]["disease"],
        "drug": features["ml_views"]["drug"],
        "mrna": features["ml_views"]["mrna"],
        "target": features["ml_views"]["target"],
        "rnafm": rna_fold,
        "coloc": features["coloc"],
        "seq64": features["seq64"],
    }
    missing = [name for name in components if name not in blocks]
    if missing:
        raise ValueError(f"Unknown feature component(s): {missing}")
    n = len(features["ids"])
    for name in components:
        _require_rows(blocks[name], n, f"ML component '{name}'")
    x = np.concatenate([blocks[name] for name in components], axis=1).astype(np.float32)
    if components == ML_BASELINE_COMPONENTS and x.shape[1] != model.ML_BASELINE_CONFIG["feature_dim"]:
        raise ValueError(
            f"ML baseline matrix dim {x.shape[1]} != {model.ML_BASELINE_CONFIG['feature_dim']}"
        )
    return x


def build_label_inputs(features: dict, rna_fold: np.ndarray, label_name: str) -> np.ndarray:
    """Concatenate the feature subset configured for one label-specific model."""
    spec = model.LABEL_SPECIFIC_CONFIGS[label_name]
    x = build_ml_inputs(features, rna_fold, spec["components"])
    if x.shape[1] != spec["feature_dim"]:
        raise ValueError(
            f"Label-specific matrix for '{label_name}' dim {x.shape[1]} != {spec['feature_dim']}"
        )
    return x
