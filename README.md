# rare-codon-placement

Code and results for the analysis of where rare codons are placed along genes and within protein secondary structure, across cellular life and viruses.

![Rare codons cluster at the starts of helices and strands (a); at the start of a gene they space ribosomes out (b) and make them pause (c)](Figure1.png)

```
dataset-generation/        builds the dataset and runs the statistics (SLURM)
data-analysis-and-figures/ notebook, analysed data and figures
```

## Dataset generation

Run from `dataset-generation/` on a SLURM cluster:

1. Set `CONDA_ENV` at the top of `master-batch.sh`. `NCBI_EMAIL` and `NCBI_API_KEY` are optional.
2. `bash master-batch.sh`

The master script fetches S4PRED and its weights on first run, then submits these stages, each waiting for the one before:

| Stage | Script | Output |
|---|---|---|
| 1 | `getcds.sh` (one job per organism group) | `<group>/<group>.csv` from NCBI RefSeq |
| 2 | `combinecds.sh` | `full-cds-dataset.parquet` |
| 3 | `checkstructure.sh` | compares the structure predictor with upstream S4PRED; stops the pipeline on failure |
| 4 | `getstructure.sh` | secondary structure per protein (S4PRED), in `ss_shards/` |
| 5 | `mergestructure.sh` | `rare-codon-placement.parquet` |
| 6 | `analyze.sh` | results tables, per-species effects and third-base (GC3) controls |

Stage 6 writes `codon_structure_results.csv`, `codon_structure_results_species_effects_annotated.parquet`, `gc3_positional_*`, `rare_within_gc3_*` and `structure_within_gc3_*`.

## Analysis and figures

The notebook `codon_figures.ipynb` reads the stage 6 files from `analyzed-data/` and writes the figures to `figures/`.

```
pip install -r requirements.txt
```

The NCBI taxonomy in `taxdump/` is downloaded on first run if missing.

## Third-party software

[S4PRED](https://github.com/psipred/s4pred) (GPL-3.0) predicts secondary structure. It is downloaded at run time and is not stored in this repository; `dataset-generation/s4pred/` holds only the custom batching code. If you use this pipeline, please cite:

Moffat L, Jones DT. Increasing the accuracy of single sequence prediction methods using a deep semi-supervised learning framework. *Bioinformatics* 37(21):3744–3751 (2021).
