"""Optional regeneration of the 256-d Node2Vec initial embeddings.

The main pipeline only needs the four precomputed embedding files in `feature/`.
This script is provided for transparency and for rebuilding them from the raw
view matrices with the exact algorithm and hyper-parameters:

    GIP similarity -> symmetric top-k (k=20) weighted graph -> Node2Vec
    (dim=256, walk_length=40, num_walks=20, p=1.0, q=1.0, seed=42, workers=1,
    fit window=10, min_count=1, batch_words=128) -> row-wise StandardScaler

Requires the optional packages `node2vec`, `gensim` and `networkx`
(see requirements.txt, commented section).  Node2Vec walks are stochastic;
embeddings regenerated under a different library version can differ slightly
from the provided files, so the released feature files are the reference.

Usage:
    python -m feature_extraction.node2vec_init --view drug \
        --data-dir data --out feature/init_node2vec_drug_256d.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import graph_views

DIM = 256
SEED = 42
TOPK = 20
WALK_LENGTH = 40
NUM_WALKS = 20
P_PARAM = 1.0
Q_PARAM = 1.0
WORKERS = 1
WINDOW = 10
MIN_COUNT = 1
BATCH_WORDS = 128


def build_weighted_graph(sim: np.ndarray, topk: int = TOPK):
    """Undirected weighted graph; edge weight = max of directed top-k weights."""
    import networkx as nx

    n = sim.shape[0]
    k = min(topk, n - 1)
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for i in range(n):
        row = sim[i].copy()
        row[i] = -np.inf
        idx = np.argpartition(row, -k)[-k:]
        for j in idx:
            j = int(j)
            weight = float(sim[i, j])
            if weight <= 0:
                continue
            if graph.has_edge(i, j):
                graph[i][j]["weight"] = max(graph[i][j]["weight"], weight)
            else:
                graph.add_edge(i, j, weight=weight)
    return graph


def node2vec_embedding(graph, n_nodes: int) -> np.ndarray:
    """Fit Node2Vec and return StandardScaler-normalized (n_nodes, DIM) float32."""
    from node2vec import Node2Vec
    from sklearn.preprocessing import StandardScaler

    n2v = Node2Vec(
        graph,
        dimensions=DIM,
        walk_length=WALK_LENGTH,
        num_walks=NUM_WALKS,
        p=P_PARAM,
        q=Q_PARAM,
        weight_key="weight",
        workers=WORKERS,
        seed=SEED,
        quiet=True,
    )
    model = n2v.fit(window=WINDOW, min_count=MIN_COUNT, batch_words=BATCH_WORDS, seed=SEED)
    emb = np.zeros((n_nodes, DIM), dtype=np.float32)
    for i in range(n_nodes):
        key = str(i)
        if key in model.wv:
            emb[i] = model.wv[key]
    return StandardScaler(with_mean=True, with_std=True).fit_transform(emb).astype(np.float32)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", choices=list(graph_views.STRUCT_VIEWS), required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    ids = graph_views.read_ids(data_dir)
    raw = graph_views.load_raw_matrix(data_dir, args.view, ids)
    sim = graph_views.gip_kernel(raw)
    graph = build_weighted_graph(sim, TOPK)
    emb = node2vec_embedding(graph, len(ids))
    if emb.shape != (len(ids), DIM) or not np.isfinite(emb).all():
        raise ValueError(f"Invalid Node2Vec embedding: shape={emb.shape}")
    out = Path(args.out) if args.out else Path("feature") / f"init_node2vec_{args.view}_256d.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(emb, columns=[f"f{i}" for i in range(DIM)])
    df.index.name = "miRNA"
    df.to_csv(out)
    print(f"Saved {out} shape={emb.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
