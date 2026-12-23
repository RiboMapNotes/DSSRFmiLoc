"""Structural view construction for the disease / drug / mRNA / target views.

For each view, starting from a binary miRNA-feature matrix on the 1041-miRNA
axis, the encoded 256-d view is computed as:

    raw matrix
      -> GIP similarity kernel (gamma = 1 / mean(row squared norm))
      -> symmetric top-k adjacency (k = 50), self-loop = 1, row-normalized
      -> edge-weighted adjacency with prior weight lambda = 0.05
      -> one graph propagation layer (adjacency @ Node2Vec initial embedding)
      -> row-wise LayerNorm (eps = 1e-6)

The 256-d Node2Vec initial embeddings (dim=256, top-k=20 graph, walk length 40,
20 walks, p=q=1, seed 42) are precomputed feature inputs; see
`node2vec_init.py` for the optional regeneration script.

No localization labels are used at any point.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STRUCT_VIEWS = ("disease", "drug", "mrna", "target")
VIEW_DIM = 256
GRAPH_TOPK = 50
EDGE_LAMBDA = 0.05
LAYERS = 1
LAYER_NORM_EPS = 1e-6
N_SAMPLES = 1041


def read_ids(data_dir: Path) -> list:
    path = Path(data_dir) / "miRNA_ID_1041.txt"
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(ids) != N_SAMPLES:
        raise ValueError(f"{path}: expected {N_SAMPLES} miRNA IDs, got {len(ids)}")
    return ids


def _nan_to_num(arr: np.ndarray) -> np.ndarray:
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def load_raw_matrix(data_dir: Path, view: str, ids: list) -> np.ndarray:
    """Load the raw binary/continuous miRNA-feature matrix for one view."""
    data_dir = Path(data_dir)
    if view == "disease":
        arr = pd.read_csv(data_dir / "miRNA_disease.csv", header=None).values.astype(np.float32)
    elif view == "drug":
        npy_path = data_dir / "miRNA_drug_ncRNAdrug_binary.npy"
        csv_path = data_dir / "miRNA_drug_ncRNAdrug_binary.csv"
        if npy_path.exists():
            arr = np.load(npy_path).astype(np.float32)
        elif csv_path.exists():
            df = pd.read_csv(csv_path)
            id_cols = [c for c in df.columns if str(c) in ("miRNA_ID", "miRNA", "Index")]
            if id_cols:
                if df[id_cols[0]].astype(str).tolist() != [str(x) for x in ids]:
                    raise ValueError(f"{csv_path}: row order differs from dataset miRNA order")
                arr = df.drop(columns=id_cols).values.astype(np.float32)
            else:
                arr = df.values.astype(np.float32)
        else:
            raise FileNotFoundError(
                f"Missing drug matrix: expected {npy_path} (1041 x 274 uint8 binary matrix)"
            )
    elif view == "mrna":
        arr = (
            pd.read_csv(data_dir / "miRNA_mRNA_matrix.txt", sep=None, engine="python", header=None)
            .values.astype(np.float32)
        )
    elif view == "target":
        df = pd.read_csv(data_dir / "miRNA_target_mapping.csv")
        id_to_row = {mi: i for i, mi in enumerate(ids)}
        genes = sorted(df["target_gene"].dropna().astype(str).unique())
        gene_to_col = {g: i for i, g in enumerate(genes)}
        arr = np.zeros((len(ids), len(genes)), dtype=np.float32)
        valid = df["miRNA"].notna() & df["target_gene"].notna()
        for mirna, gene in zip(df.loc[valid, "miRNA"].astype(str), df.loc[valid, "target_gene"].astype(str)):
            row = id_to_row.get(mirna)
            col = gene_to_col.get(gene)
            if row is not None and col is not None:
                arr[row, col] = 1.0
    else:
        raise ValueError(f"Unknown structural view: {view}")
    if arr.shape[0] != len(ids):
        raise ValueError(f"View {view}: expected {len(ids)} rows, got {arr.shape[0]}")
    return _nan_to_num(arr)


def gip_kernel(x: np.ndarray) -> np.ndarray:
    """Gaussian interaction profile similarity between nodes (rows)."""
    x = x.astype(np.float32, copy=False)
    sq = np.sum(x * x, axis=1)
    gamma = 1.0 / max(float(np.mean(sq)), 1e-8)
    dist2 = sq[:, None] + sq[None, :] - 2.0 * (x @ x.T)
    sim = np.exp(-gamma * np.maximum(dist2, 0.0)).astype(np.float32)
    np.fill_diagonal(sim, 1.0)
    return sim


def topk_adjacency(sim: np.ndarray, topk: int, symmetric: bool = True) -> np.ndarray:
    """Top-k row-wise similarity graph, symmetrized, self-loops = 1, row-normalized."""
    n = sim.shape[0]
    k = min(topk, n - 1)
    adj = np.zeros_like(sim, dtype=np.float32)
    for i in range(n):
        row = sim[i].copy()
        row[i] = -np.inf
        idx = np.argpartition(row, -k)[-k:]
        adj[i, idx] = sim[i, idx]
    if symmetric:
        adj = np.maximum(adj, adj.T)
    np.fill_diagonal(adj, 1.0)
    return (adj / np.maximum(adj.sum(axis=1, keepdims=True), 1e-8)).astype(np.float32)


def edge_weighted_adj(adj: np.ndarray, sim: np.ndarray, lam: float) -> np.ndarray:
    """Reweight edges with the similarity prior and re-normalize rows."""
    weighted = adj * ((1.0 - lam) + lam * sim)
    return (weighted / np.maximum(weighted.sum(axis=1, keepdims=True), 1e-8)).astype(np.float32)


def layer_norm_np(x: np.ndarray, eps: float = LAYER_NORM_EPS) -> np.ndarray:
    return (
        (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), eps)
    ).astype(np.float32)


def repeated_gcn_prop(x: np.ndarray, adj: np.ndarray, layers: int) -> np.ndarray:
    h = x.copy()
    for _ in range(max(1, layers)):
        h = adj @ h
    return h.astype(np.float32)


def load_node2vec_init(feature_dir: Path, view: str, ids: list) -> np.ndarray:
    """Load the precomputed 256-d Node2Vec initial embedding for one view."""
    feature_dir = Path(feature_dir)
    candidates = [
        feature_dir / f"init_node2vec_{view}_256d.csv",
        feature_dir / f"init_node2vec_{view}_256d_topk20_wl40_nw20_p1.0_q1.0_seed42.csv",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            f"Missing Node2Vec initial embedding for view '{view}'. Expected one of: "
            + ", ".join(str(p) for p in candidates)
        )
    with open(path, "r", encoding="utf-8") as fh:
        first_field = fh.readline().split(",", 1)[0].strip().strip('"')
    try:
        float(first_field)
        has_header = False
    except ValueError:
        has_header = True
    if has_header:
        df = pd.read_csv(path, index_col=0)
    else:
        df = pd.read_csv(path, header=None, index_col=0)
    arr = df.values.astype(np.float32)
    if arr.shape != (len(ids), VIEW_DIM):
        raise ValueError(f"{path}: shape {arr.shape}, expected {(len(ids), VIEW_DIM)}")
    index = df.index.astype(str).tolist()
    if index != [str(i) for i in range(len(ids))] and index != [str(x) for x in ids]:
        raise ValueError(f"{path}: row order does not match dataset miRNA order")
    if not np.isfinite(arr).all():
        raise ValueError(f"{path}: non-finite values")
    return arr


def encode_view(raw: np.ndarray, init_embedding: np.ndarray) -> np.ndarray:
    """Run the shared structural encoder for one view."""
    sim = gip_kernel(raw)
    adj = topk_adjacency(sim, GRAPH_TOPK)
    adj = edge_weighted_adj(adj, sim, EDGE_LAMBDA)
    return layer_norm_np(repeated_gcn_prop(init_embedding, adj, LAYERS))


def build_structural_views(data_dir: Path, feature_dir: Path, ids: list) -> dict:
    """Return {view: (1041, 256) float32} for disease, drug, mRNA and target."""
    views = {}
    for view in STRUCT_VIEWS:
        raw = load_raw_matrix(data_dir, view, ids)
        init = load_node2vec_init(feature_dir, view, ids)
        views[view] = encode_view(raw, init)
        if not np.isfinite(views[view]).all():
            raise ValueError(f"Non-finite values in encoded view '{view}'")
    return views


def load_ml_views(feature_dir: Path, ids: list) -> dict:
    """Load the precomputed 256-d structural feature blocks used by the ML branches.

    These files correspond to the released ML-ready view features
    (disease, drug, mRNA, target).  They are distinct from the views computed
    at run time for the DL main branch: the released protocol uses the
    precomputed ML-ready files for the LightGBM branches and the recomputed
    view features for the DL main branch.
    """
    feature_dir = Path(feature_dir)
    views = {}
    for view in STRUCT_VIEWS:
        path = feature_dir / "ml_views" / f"edgegcn_{view}_256d.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing precomputed ML structural feature: {path}")
        df = pd.read_csv(path, index_col=0)
        arr = df.values.astype(np.float32)
        if arr.shape != (len(ids), VIEW_DIM):
            raise ValueError(f"{path}: shape {arr.shape}, expected {(len(ids), VIEW_DIM)}")
        index = df.index.astype(str).tolist()
        if index != [str(x) for x in ids]:
            raise ValueError(f"{path}: row order differs from dataset miRNA order")
        if not np.isfinite(arr).all():
            raise ValueError(f"{path}: non-finite values")
        views[view] = arr
    return views


def load_coloc(data_dir: Path, ids: list) -> np.ndarray:
    """miRNA-mRNA co-localization channel (4-d per miRNA)."""
    path = Path(data_dir) / "miRNA_mRNA_co-localization_feature.csv"
    arr = pd.read_csv(path, header=None).values.astype(np.float32)
    if arr.shape[0] != len(ids):
        raise ValueError(f"{path}: rows={arr.shape[0]}, expected {len(ids)}")
    return _nan_to_num(arr)


def load_seq64(data_dir: Path, ids: list) -> np.ndarray:
    """miRNA sequence embedding (64-d per miRNA)."""
    path = Path(data_dir) / "miRNA_seq_feature_64.csv"
    arr = pd.read_csv(path, index_col="Index").values.astype(np.float32)
    if arr.shape[0] != len(ids):
        raise ValueError(f"{path}: rows={arr.shape[0]}, expected {len(ids)}")
    return _nan_to_num(arr)
