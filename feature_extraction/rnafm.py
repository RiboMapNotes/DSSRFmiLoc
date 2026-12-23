"""RNA-FM feature preprocessing for DSSRF-miLoc.

The RNA-FM branch consumes a 256-d RNA feature vector per miRNA that is built
*inside each cross-validation fold* to avoid information leakage:

    raw per-product RNA-FM tensor (1041 x 81 x 640, float16)
      -> arm-aware mean pooling over 5p / 3p / other products (1041 x 1920)
      -> StandardScaler fitted on valid matched rows of the training fold only
      -> PCA(n_components=256, random_state=42) fitted on the same rows
      -> unmatched miRNAs (no RNA-FM product) set to zero

The same fold-wise 256-d RNA features are shared by the RNA-FM residual MLP
branch (dl_rna), the generic LightGBM baseline (RNA block columns) and the two
label-specific LightGBM models.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ARM_NAMES = ("5p", "3p", "other")
PRODUCT_DIM = 640
RAW_DIM = 1920
RNA_DIM = 256
PCA_SEED = 42
RAW_NPZ_NAME = "rnafm_mature_products_1041_float16.npz"


def _masked_mean(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    denom = np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
    return (x * mask[:, :, None]).sum(axis=1) / denom


def arm_aware_mean_pooling(npz_path: Path, ids: list):
    """Rebuild the 1920-d arm-aware mean-pooled RNA-FM feature from the raw tensor.

    Returns (raw_1920 float32 (N, 1920), valid_mask bool (N,)).
    Rows without any matched RNA-FM product are set to exactly zero.
    """
    npz_path = Path(npz_path)
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Missing RNA-FM raw tensor: {npz_path}. See data/README.md for how to place it."
        )
    data = np.load(npz_path, allow_pickle=False)
    required = (
        "miRNA_ID",
        "product_embeddings",
        "arm_features",
        "product_mask",
        "product_counts",
        "available_mask",
    )
    missing = [k for k in required if k not in data.files]
    if missing:
        raise ValueError(f"{npz_path} missing keys: {missing}")

    npz_ids = data["miRNA_ID"].astype(str).tolist()
    if npz_ids != list(ids):
        raise ValueError("miRNA_ID order in raw RNA-FM tensor differs from dataset order")

    products = data["product_embeddings"].astype(np.float32)
    arm = data["arm_features"].astype(np.float32)
    mask = data["product_mask"].astype(np.float32)
    available = data["available_mask"].astype(np.float32) > 0
    product_counts = data["product_counts"].astype(np.int32)

    if products.ndim != 3 or products.shape[0] != len(ids) or products.shape[2] != PRODUCT_DIM:
        raise ValueError(f"Unexpected product tensor shape {products.shape}")
    if not np.isfinite(products).all():
        raise ValueError("Product tensor contains non-finite values")
    if not np.array_equal(mask.sum(axis=1).astype(np.int32), product_counts):
        raise ValueError("product_mask row sums do not match product_counts")

    pieces = []
    for arm_idx in range(len(ARM_NAMES)):
        arm_mask = ((arm[:, :, arm_idx] > 0) & (mask > 0)).astype(np.float32)
        pieces.append(_masked_mean(products, arm_mask))
    raw_1920 = np.concatenate(pieces, axis=1).astype(np.float32)
    raw_1920 = np.nan_to_num(raw_1920, nan=0.0, posinf=0.0, neginf=0.0)
    raw_1920[~available] = 0.0
    return raw_1920, available


def foldwise_pca_features(
    raw_1920: np.ndarray,
    valid_mask: np.ndarray,
    fit_rows: np.ndarray,
    dim: int = RNA_DIM,
    pca_seed: int = PCA_SEED,
):
    """Fit StandardScaler + PCA on valid training-fold rows, transform all rows.

    Parameters
    ----------
    raw_1920 : (N, 1920) float32 arm-aware mean-pooled RNA-FM features
    valid_mask : (N,) bool, True for miRNAs with matched RNA-FM products
    fit_rows : indices of the training fold (the only rows used for fitting)

    Returns
    -------
    scores : (N, dim) float32, unmatched rows are zero
    info : dict with fit diagnostics (n_fit_rows, n_fit_valid, explained variance)
    """
    raw = np.nan_to_num(np.asarray(raw_1920, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    valid = np.asarray(valid_mask, dtype=bool)
    if raw.shape[0] != len(valid) or raw.shape[1] != RAW_DIM:
        raise ValueError(f"raw RNA shape {raw.shape}, expected ({len(valid)}, {RAW_DIM})")

    fit_rows = np.unique(np.asarray(fit_rows, dtype=int))
    if fit_rows.size == 0:
        raise ValueError("fit_rows is empty")
    fit_valid = fit_rows[valid[fit_rows]]
    if fit_valid.size < dim:
        raise ValueError(
            f"Not enough valid training rows for {dim}-d PCA: {fit_valid.size} valid rows"
        )

    scaler = StandardScaler()
    scaler.fit(raw[fit_valid])
    scaled_fit = scaler.transform(raw[fit_valid])

    pca = PCA(n_components=dim, random_state=pca_seed)
    pca.fit(scaled_fit)
    if pca.n_components_ != dim:
        raise ValueError(f"PCA returned {pca.n_components_} components, expected {dim}")

    scores = pca.transform(scaler.transform(raw)).astype(np.float32)
    scores[~valid] = 0.0
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite values in fold-wise RNA features")
    info = {
        "fit_rows": int(fit_rows.size),
        "fit_valid_rows": int(fit_valid.size),
        "pca_explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_)),
    }
    return scores, info
