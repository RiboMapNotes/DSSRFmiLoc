# `feature_extraction/` — feature construction

| Module | Role |
| --- | --- |
| `graph_views.py` | Loads the raw disease / drug / mRNA / target matrices and the CoLoc / Seq64 channels; computes the 256-d structural view features (GIP similarity, top-50 adjacency, edge-weighted adjacency, one-layer propagation over Node2Vec initial embeddings, LayerNorm). |
| `rnafm.py` | Rebuilds the 1920-d arm-aware mean-pooled RNA-FM feature from the raw per-product tensor and performs the fold-wise StandardScaler + PCA (256-d) preprocessing. |
| `node2vec_init.py` | Optional script that regenerates the 256-d Node2Vec initial embeddings in `feature/` (requires `node2vec`, `gensim`, `networkx`). |

## RNA-FM fold-wise preprocessing

The RNA-FM features are fitted inside each cross-validation fold:

1. For each of the three arms (5p, 3p, other), masked mean of the product
   embeddings over products belonging to that arm, giving 3 x 640 = 1920
   dimensions. Rows without a matched RNA-FM product are all zero.
2. On the valid matched rows of the fold's training indices only:
   `StandardScaler` then `PCA(n_components=256, random_state=42)`.
3. Transform all 1041 rows with the fitted scaler and PCA; unmatched rows are
   set to zero.

The resulting 256-d fold features are shared by the RNA-FM residual MLP
branch, the generic LightGBM baseline (RNA block columns) and both
label-specific LightGBM models. Test-fold rows never participate in the
scaler or PCA fit.

## Structural view encoding

For each view (disease, drug, mRNA, target):

1. `sim = exp(-gamma * max(||x_i - x_j||^2, 0))`, diagonal 1,
   `gamma = 1 / max(mean(sum(x^2, axis=1)), 1e-8)`.
2. Symmetric top-50 adjacency (`adj = max(adj, adj.T)`), self-loop 1,
   row-normalized.
3. Edge weighting `adj * ((1 - 0.05) + 0.05 * sim)`, row-normalized.
4. One propagation layer `H = adj @ Z` with the 256-d Node2Vec initial
   embedding `Z`.
5. Row-wise LayerNorm with `eps = 1e-6`.

The structural graphs are built once on all 1041 miRNAs without using any
localization label (transductive setting); the same encoded views are used
for every fold.
