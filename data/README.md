# `data/` — input datasets and raw feature inputs

This directory contains the dataset and raw feature inputs required by
`python main.py`. Only files needed to reproduce the main model are included;
no comparison or ablation experiment files are distributed. All row orders
follow `miRNA_ID_1041.txt` (1041 miRNAs).

| File | Shape / format | Description | Source |
| --- | --- | --- | --- |
| `miRNA_ID_1041.txt` | 1041 lines | miRNA identifiers, one per line (row axis order) | DSSRF-miLoc dataset |
| `miRNA_localization.csv` | 1041 x 7, headerless CSV | binary localization labels in order: Cytoplasm, Exosome, Nucleolus, Nucleus, Extracellular vesicle, Microvesicle, Mitochondrion | DSSRF-miLoc dataset |
| `miRNA_disease.csv` | 1041 x 640, headerless CSV | binary miRNA-disease association matrix (disease view) | DSSRF-miLoc dataset |
| `miRNA_drug_ncRNAdrug_binary.npy` | 1041 x 274, uint8 | binary miRNA-drug association matrix for the drug view (1 = recorded resistance/sensitivity association) | ncRNADrug, `DR_Curated.txt` (see notes) |
| `miRNA_mRNA_matrix.txt` | 1041 x 2836, tab-separated, headerless | binary miRNA-mRNA interaction matrix (mRNA view) | DSSRF-miLoc dataset |
| `miRNA_target_mapping.csv` | columns `miRNA,target_gene` | miRNA-target gene pairs (target view, converted to a binary matrix in memory) | DSSRF-miLoc dataset |
| `miRNA_mRNA_co-localization_feature.csv` | 1041 x 4, headerless CSV | co-localization / co-expression channel (CoLoc) | DSSRF-miLoc feature release |
| `miRNA_seq_feature_64.csv` | 1041 x 64, CSV with `Index` column | 64-d miRNA sequence embedding (Seq64) | DSSRF-miLoc feature release (precomputed) |
| `rnafm_mature_products_1041_float16.npz` | keys below | raw per-product RNA-FM embeddings (1041 x 81 x 640, float16) | RNA-FM (mature miRNA products), see notes |

The released file is `miRNA_drug_ncRNAdrug_binary.npy`. The loader also
accepts `miRNA_drug_ncRNAdrug_binary.csv` (1041 x 274, first column `miRNA_ID`
plus 274 drug columns) if it is supplied instead; the CSV is not distributed
to avoid duplicating the same matrix.

## RNA-FM raw tensor keys

`rnafm_mature_products_1041_float16.npz` contains:

- `miRNA_ID` (1041,)
- `product_ids`, `product_embeddings` (1041 x 81 x 640 float16)
- `arm_features` (1041 x 81 x 3; one-hot 5p / 3p / other arm indicator)
- `product_mask` (1041 x 81), `product_counts` (1041,)
- `available_mask` (1041,), `reliable_mask` (1041,)

Rows with `available_mask == 0` (miRNAs without a matched RNA-FM product) are
set to zero after fold-wise PCA. The arm-aware mean pooling (1920-d) and the
fold-wise StandardScaler + PCA (256-d) are implemented in
`feature_extraction/rnafm.py`.

## Notes on the drug view (ncRNADrug)

The drug view uses the ncRNADrug curated drug resistance/sensitivity
associations (`DR_Curated.txt`). The 1041 x 274 binary matrix is built by
strictly matching ncRNADrug miRNA/drug identifiers to the 1041-miRNA axis and
keeping deduplicated associations:
shape 1041 x 274, 6794 non-zero entries, 708 miRNAs with at least one
association, columns ordered by drug identity key. A value of 0 means no
recorded association, not confirmed absence. Localization labels are not used
during dataset or feature construction.

## Sources

- miRNA identifiers, localization labels, miRNA-disease / miRNA-mRNA /
  miRNA-target associations, CoLoc and Seq64: DSSRF-miLoc dataset and
  precomputed feature release.
- miRNA-drug associations: ncRNADrug (`DR_Curated.txt`), reduced to the
  1041 x 274 binary matrix described above.
- RNA-FM product embeddings: computed with the public RNA-FM model (MIT
  License) on mature miRNA products; the released tensor is the raw input to
  the fold-wise preprocessing in this repository.

If these files are used in derived work, please also cite the corresponding
source databases and the RNA-FM paper.
