# Reproducibility Guide

This guide maps every computational stage, manuscript figure, and table in **CAR-CellGemma** to its corresponding script and source table.

## 1. Environment Variables for Full-Pipeline Reproduction

The bundled figure scripts (`src/figures/`) run out of the box from `data/` with zero external paths. Full atlas harmonization, model training, and raw-matrix evaluation scripts default to portable workspace paths that can be configured via environment variables:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `CAR_CELLGEMMA_HOME` | `./workspace` | Root working directory containing harmonized corpora, caches, and checkpoints |
| `CELLGEMMA_MODEL_PATH` | `./models/cellgemma-e4b` | Local directory or Hugging Face ID for the base `CellGemma-E4B` model |
| `CAR_CELLGEMMA_FIG_OUT` | `./figures_out` | Output directory for regenerated figure PDFs and 350-DPI PNGs |

## 2. End-to-End Pipeline Execution Order

1. **102-Cohort Atlas Harmonization & Zero-Leakage Splits (`src/atlas/`)**
   - `02_harmonize_v3_1_new54.py`: Library-size normalization (`10^4` counts/cell), natural-log `log(1 + x)` transformation, and canonical 20,273 HGNC gene-vocabulary projection (`data/gene_vocab.json`).
   - `03_build_v3_1_corpus_and_vectors.py`: Generates 28,676 paired transitions, polarity-balanced training buckets, and zero-leakage Axis 1–3 splits.
   - `04_build_v3_1_mil_survival.py`: Builds 20,904 patient metacells across 632 baseline clinical patients and 249 immortal-time-guarded longitudinal pairs.
   - Unit checks: `pytest tests/test_v3_1_pipeline.py tests/test_v3_1_corpus_and_mil.py`.

2. **CAR-CellGemma Post-Training & Clinical Transfer (`src/training/`)**
   - `00_train_stage_a1_decoders_v3_1.py`: Domain-calibrated discrete decoding baseline.
   - `01_train_v3_1_dense_dual_head.py`: Cache-preserving shared-KV LoRA (258 safe targets, 0.446% trainable parameters) + bounded FiLM continuous residual head (`V3DenseResidualHead`).
   - `01b_calibrate_discrete_shrinkage_v3_1.py`: Rank-decayed magnitude shrinkage calibration.
   - `02_train_v3_1_tristream_survival.py`: Label-free 3-stream clinical outcome, survival, and landmark (Day-21 / Day-35) LOCO evaluation.
   - `03_train_v3_1_polarity_sft.py` & `04_train_v3_1_constrained_dpo.py`: Discrete LoRA-SFT and constrained DPO ablations.
   - `05_eval_car_cellgemma_v3_1_benchmark.py`: 288-transition multi-axis perturbation benchmark evaluation.
   - Orchestrator: `run_v3_1_full_chain.sh`.

3. **External 21-Arm Perturbation & 19-Arm Clinical Benchmarks (`src/benchmarks/`)**
   - `run_external_head2head_v3_1.py`: Runs Coexpr-SVD, Classical Ridge, GEARS, scGPT, Geneformer-V2, published CAR-T gene signatures, and tabular baselines under identical zero-leakage splits.

4. **Translational Screening, Ablations & Longitudinal Validation (`src/analysis/`)**
   - `02_run_v31_gene_cases_and_insilico_screen_gpu.py`: Gene-level showcase cases (Fig. 3) and 36-perturbation zero-shot *in silico* CAR-T engineering screen (Fig. 4).
   - `validation/products/`: 12 external infusion-product replication (`432` simulations, Fig. S5).
   - `validation/language/`: Inference-time knowledge-graph perturbation & token-budget visibility audit (`n = 54` edge-bearing Axis 1 transitions).
   - `validation/clinical_stress/`: Isolated-environment clinical feature-substitution and feature-addition stress tests.
   - `validation/paired/` & `validation/future_prediction/`: 107-patient / 461,690-T-cell external longitudinal trajectory verification and single-parameter (`0.466`) amplitude calibration (Fig. S7).

## 3. Manuscript Figure & Table Traceability

| Manuscript Item | Generating Script | Bundled Source Data |
| :--- | :--- | :--- |
| **Fig. 1** (Atlas & architecture) | `src/figures/03_generate_bioinformatics_figures_v31.py` | `data/main/fig1_atlas_umap_v31.csv`, `fig1_cohort_sample_summary_v31.csv` |
| **Fig. 2** (21-arm perturbation benchmark) | `src/figures/03_generate_bioinformatics_figures_v31.py` | `data/main/external_perturbation_*.csv`, `fig2_scaling_law_v31.csv` |
| **Fig. 3** (Gene & blind hospital fidelity) | `src/figures/03_generate_bioinformatics_figures_v31.py` | `data/main/fig3_*.csv`, `fig3_gene_level_cases_v31.npz` |
| **Fig. 4** (Zero-shot *in silico* screen) | `src/figures/03_generate_bioinformatics_figures_v31.py` | `data/main/fig4_insilico_screen_v31.csv` |
| **Fig. 5** (Clinical stratification & biomarkers) | `src/figures/03_generate_bioinformatics_figures_v31.py` | `data/main/external_clinical_*.csv`, `fig5_*.csv`, `data/validation/biomarkers/fig5_stream2_virtual_biomarkers_v31.csv` |
| **Figs. S1–S6** (QC, 21-arm, DPO, diagnostics, 12-product, calibration) | `src/figures/03_generate_bioinformatics_figures_v31.py` | `data/main/*`, `data/validation/products/*` |
| **Fig. S7** (107-patient paired longitudinal validation) | `src/figures/03b_generate_supp_s7_fixed.py` | `data/validation/paired/*.csv` |
| **Tables 1–3 & Table S1** | `src/analysis/01b_build_v31_tables_data.py` | `data/main/Table_1_*.csv`, `Table_S1_*.csv`, `Supplementary_Table_S1.xlsx`, `external_*_head2head_summary.csv` |
