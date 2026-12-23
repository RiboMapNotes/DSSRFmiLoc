# DSSRF-miLoc

## Introduction

DSSRF-miLoc predicts miRNA subcellular localization by combining a deep-learning branch, a LightGBM branch and label-wise rank fusion. Four label-free structural views (disease, drug, mRNA, target) are encoded on the full miRNA graph and fed, together with auxiliary features, into a multi-head attention network; a RNA-FM semantic branch and a multi-view LightGBM branch are trained per fold; their predictions are combined per label using validation-derived rank references.

## Requirements

- Python 3.8+
- numpy, pandas, scipy, scikit-learn, tensorflow (2.11), lightgbm (4.x)

```bash
pip install -r requirements.txt
```

## Datasets

All files follow the row order of `data/miRNA_ID_1041.txt` (1041 miRNAs); sources are documented in `data/README.md` and `feature/README.md`.

| File | Content |
| --- | --- |
| `data/miRNA_ID_1041.txt` | 1041 miRNA identifiers defining the row axis |
| `data/miRNA_localization.csv` | 1041 x 7 binary localization labels (headerless) |
| `data/miRNA_disease.csv` | 1041 x 640 disease association matrix |
| `data/miRNA_drug_ncRNAdrug_binary.npy` | 1041 x 274 ncRNADrug binary association matrix |
| `data/miRNA_mRNA_matrix.txt` | 1041 x 2836 miRNA-mRNA interaction matrix |
| `data/miRNA_target_mapping.csv` | `miRNA,target_gene` pairs, converted in memory to a binary matrix |
| `data/miRNA_mRNA_co-localization_feature.csv` | 1041 x 4 co-localization channel (CoLoc) |
| `data/miRNA_seq_feature_64.csv` | 1041 x 64 sequence embedding (Seq64) |
| `data/rnafm_mature_products_1041_float16.npz` | raw per-product RNA-FM embeddings (1041 x 81 x 640) |
| `feature/init_node2vec_{disease,drug,mrna,target}_256d.csv` | 256-d Node2Vec initial embeddings for the four view graphs |
| `feature/ml_views/edgegcn_{disease,drug,mrna,target}_256d.csv` | 256-d precomputed structural blocks for the LightGBM branches |

## Features

`features.py` is the single entry point for feature loading, shape/dtype and sample-alignment checks, and concatenation (`load_features()`, `build_dl_inputs()`, `build_fold_rna_features()`, `build_ml_inputs()`, `build_label_inputs()`).

- **Structural features**: four raw association matrices plus Node2Vec initial embeddings yield 1041 x 256 encoded views (GIP similarity, weighted top-k adjacency, propagation, LayerNorm) for the DL main branch; the LightGBM branches use the released `feature/ml_views/edgegcn_*_256d.csv` blocks in disease, drug, mRNA, target order.
- **Sequence semantic features**: 64-d `Seq64` feeds the DL main branch and the generic LightGBM baseline; the raw RNA-FM tensor is arm-aware mean-pooled to 1920-d, then StandardScaler + PCA (256-d) is fitted on the valid rows of each training fold only and shared by the RNA semantic DL branch and all LightGBM branches.
- **Auxiliary features**: 4-d `CoLoc` feeds the DL main branch and all LightGBM branches.

The generic LightGBM matrix is 1348-d = disease|drug|mRNA|target (1024) + CoLoc (4) + Seq64 (64) + RNA-FM (256); label-specific models use configured subsets of the same blocks. All fitted preprocessing stays fold-wise; the outer test fold never participates in fitting.

## Code

- `features.py`: unified feature loading, validation, alignment and concatenation.
- `main.py`: 10-fold cross-validation, training, prediction, decision fusion and evaluation.
- `model.py`: DL branches, losses and LightGBM branches.
- `fusion.py`: label-wise rank fusion.
- `feature_extraction/`: structural view encoding, RNA-FM preprocessing and optional Node2Vec regeneration.

## Quick Start

```bash
python main.py                    # full 10-fold cross-validation -> outputs/evaluation_results.txt
python main.py --smoke            # fold 1, 2 DL epochs, 20 trees (installation check only)
python main.py --folds 1,2        # subset of folds (debugging only)
python main.py --output-dir DIR   # custom output directory
```

The terminal prints plain line-by-line logs in English: a start banner, one block per fold (`Fold 01/10`, stage lines, one concise line per TensorFlow epoch via a custom callback with `loss`/`val_loss` and no step timing), the fold AUC/AUPR, and finally the mean +/- standard deviation of AUC and AUPR with the total runtime. TensorFlow info/deprecation notices are suppressed while errors remain visible. No feature names, dimensions, file paths, classifier names, progress bars or auxiliary evaluation artifacts are printed or saved; `--smoke` output is marked `SMOKE TEST` and shows the actual epochs.
