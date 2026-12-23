# `feature/` — precomputed structural initial embeddings

The four structural views (disease, drug, mRNA, target) are encoded at run
time from the raw matrices in `data/` together with precomputed 256-d Node2Vec
initial embeddings. This directory contains the files required by
`python main.py` (only main-model inputs are included; ablation features are
not distributed):

| File | Shape | Description |
| --- | --- | --- |
| `init_node2vec_disease_256d.csv` | 1041 x 256 | Node2Vec initial embedding of the disease view graph |
| `init_node2vec_drug_256d.csv` | 1041 x 256 | Node2Vec initial embedding of the ncRNADrug drug view graph |
| `init_node2vec_mrna_256d.csv` | 1041 x 256 | Node2Vec initial embedding of the mRNA view graph |
| `init_node2vec_target_256d.csv` | 1041 x 256 | Node2Vec initial embedding of the target view graph |
| `ml_views/edgegcn_disease_256d.csv` | 1041 x 256 | precomputed structural feature block of the disease view used by the ML branches |
| `ml_views/edgegcn_drug_256d.csv` | 1041 x 256 | precomputed structural feature block of the ncRNADrug drug view used by the ML branches |
| `ml_views/edgegcn_mrna_256d.csv` | 1041 x 256 | precomputed structural feature block of the mRNA view used by the ML branches |
| `ml_views/edgegcn_target_256d.csv` | 1041 x 256 | precomputed structural feature block of the target view used by the ML branches |

Format: CSV with miRNA identifier or 0-based row index as the first column and
256 float values per row. A header line (`miRNA,f0,...,f255`) is accepted;
headerless files with an index column (the original release format) are also
accepted. Row order must match `data/miRNA_ID_1041.txt`.

## How the embeddings are defined

For each view, the raw binary matrix is converted to a GIP similarity matrix
(`gamma = 1 / max(mean(row squared norm), 1e-8)`), a symmetric top-20
similarity graph is built (edge weight = max of directed weights, positive
edges only), Node2Vec is fitted with `dim=256, walk_length=40, num_walks=20,
p=q=1.0, seed=42, workers=1, window=10, min_count=1, batch_words=128`, and
the resulting embeddings are row-wise standardized (StandardScaler).

`feature_extraction/node2vec_init.py` can regenerate these files from the raw
matrices in `data/` (requires the optional `node2vec`, `gensim`, `networkx`
packages). Because Node2Vec walks are stochastic and library-version
dependent, the released embedding files are the reference; regenerated files
may differ slightly.

Given these embeddings, `main.py` deterministically computes the 256-d view
features: GIP similarity -> symmetric top-50 row-normalized adjacency ->
edge-weighted adjacency with lambda = 0.05 -> one propagation layer -> row-wise
LayerNorm (eps = 1e-6). See `feature_extraction/graph_views.py`.

## ML structural feature blocks

The LightGBM branches read the four 256-d view blocks from `feature/ml_views/`
(first column `miRNA` with identifiers in dataset order). The drug block is the
encoded ncRNADrug drug view (identical to the view computed at run time from
the ncRNADrug matrix and its Node2Vec initial embedding). For the disease,
mRNA and target views the released ML-ready blocks differ slightly from a
re-encoding of the raw matrices: they are the feature version consumed by the
ML branches of the released protocol, while the DL main branch recomputes its
views from the raw matrices and the Node2Vec initial embeddings. Both are
kept as-is to reproduce the released model exactly.
