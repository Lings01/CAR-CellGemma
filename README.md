# CAR-CellGemma

**CAR-CellGemma: continuous single-cell perturbation decoding links CAR-T engineering with clinical outcomes**

Rongsong Ling, Caihua Zhang, Guanghua Zhou, Gan Xiong, Kang Li, Demeng Chen*, Maosheng Cheng*, Ruoxin Zhou*  
*The First Affiliated Hospital, Sun Yat-sen University*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-Rongsong%2FCAR--CellGemma-FFD21E.svg)](https://huggingface.co/Rongsong/CAR-CellGemma)

---

## Overview

**CAR-CellGemma** unifies **102 harmonized human whole-transcriptome single-cell RNA-seq cohorts** (10,357,342 quality-controlled cells; 894 patients or donors; 28,676 paired transitions across 20,273 HGNC genes) with **single-pass language-conditioned continuous residual decoding**.

Instead of generating ranked gene tokens autoregressively, CAR-CellGemma pairs a **cache-preserving shared-KV LoRA-adapted CellGemma-E4B encoder** (258 safe projections, 0.446% trainable parameters, bit-exact hidden-state cosine `0.999999`) with a **bounded feature-wise linear modulation (FiLM) low-rank residual head**. The frozen model predicts whole-transcriptome continuous residuals in a single forward pass (**≈0.71 s per perturbation**, **21.75 GiB peak GPU VRAM** on a single NVIDIA RTX A6000).

### Key Benchmark Highlights

| Task / Evaluation Axis | Metric | CAR-CellGemma | Key Comparator(s) |
| :--- | :--- | :---: | :--- |
| **Axis 1:** Unseen genetic edits & CAR constructs (`n = 96`, 19 holdout cohorts) | Top-512 Spearman ρ | **0.415** | Coexpr-SVD `0.369` (*P* = 2.8 × 10⁻¹⁰, 81.2% wins); Ridge `0.338`; GEARS `0.264`; Geneformer-V2 `0.219`; scGPT `0.197` |
| **Axis 2:** Disjoint patient/donor states (`n = 96`) | Top-512 Spearman ρ | **0.491** | Coexpr-SVD `0.427`; Base CellGemma `0.138` |
| **Axis 3:** Blind clinical hospitals (`n = 96`, 11 unseen centers) | Top-512 Spearman ρ | **0.594** | Beats Base CellGemma & Classical Ridge in **11/11** blind hospitals |
| **Inference efficiency** vs. Base CellGemma autoregressive decoding | Macro ρ / Latency | **0.500 / 0.71 s** | Base CellGemma `0.128 / 13.5 s` (**3.9×** higher ρ, **≈19×** faster) |
| **Zero-shot *in silico* CAR-T engineering** (36 edits & constructs) | Multi-product replication | **11/12 & 12/12** | Separates metabolic–proliferative enhancers (*FOXO1*, *DNMT3A*, *PTPN2*, *RASA2*, *ZC3H12A*) while flagging TCR-knockout quiescence artifacts |
| **Axis 4:** Label-free clinical outcome stratification (632 baseline patients, 19 models) | Pooled Resp. / Blind CR / GBM PFS | **0.688 / 0.603 / 0.609** | **#1 of 19 models** on pooled response, blind CR (`0.635` B-cell/MM), and 4-disease survival; Day-35 blind landmark Harrell C = **0.812** |
| **Direct patient-paired longitudinal verification** (107 unseen patients, 461,690 T cells) | 5-program MAE matching | **Early *P* = 0.0443; Day 28 *P* = 0.0002** | Single-parameter (`0.466`) amplitude calibration reduces early RMSE to `0.1543`, beating carry-forward in **6/7** external study groups |

---

## Repository Structure

```text
CAR-CellGemma/
├── README.md
├── LICENSE
├── requirements.txt
├── docs/
│   └── REPRODUCIBILITY.md              # Figure-by-figure and pipeline reproduction guide
├── src/
│   ├── atlas/                          # 102-cohort harmonization, QC, 20,273-gene alignment & corpus/MIL builders
│   ├── training/                       # Shared-KV LoRA + bounded FiLM training, DPO/SFT, 3-stream MIL/Cox/GBDT & benchmark eval
│   ├── benchmarks/                     # 21-arm perturbation & 19-arm clinical comparators (Coexpr-SVD, Ridge, GEARS, scGPT, Geneformer-V2)
│   ├── inference/                      # Minimal single-GPU continuous perturbation prediction CLI
│   ├── analysis/                       # Gene-level cases, 36-edit in silico screen, 12-product replication, KG ablation & 107-patient validation
│   └── figures/                        # Self-contained scripts reproducing all 5 Main Figures & 7 Supplemental Figures
├── tests/                              # Pipeline and corpus integrity unit tests
└── data/
    ├── gene_vocab.json                 # Canonical 20,273 HGNC gene vocabulary
    ├── main/                           # Compact source tables for Tables 1–3, Table S1 (.xlsx/.csv), and Figures 1–5 & S1–S6
    └── validation/                     # Compact summary CSVs for 12-product replication, KG ablation, clinical stress, and 107-patient longitudinal verification (Fig. S7)
```

---

## Installation

```bash
git clone https://github.com/Lings01/CAR-CellGemma.git
cd CAR-CellGemma
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch 2.11 (CUDA 13.0 / NVIDIA RTX A6000 48 GB), Transformers 5.5, and PEFT 0.19. Figure reproduction runs on CPU in under 30 seconds.

---

## Quickstart

### 1. Reproduce All 12 Publication Figures (CPU, <30 s)

All compact source data tables required to regenerate **Figures 1–5** and **Supplementary Figures S1–S7** are bundled in `data/`:

```bash
python src/figures/03_generate_bioinformatics_figures_v31.py
python src/figures/03b_generate_supp_s7_fixed.py
```

Vector PDFs (TrueType `fonttype=42`, 180 mm double-column width) and 350-DPI PNGs are written to `figures_out/` (override with `CAR_CELLGEMMA_FIG_OUT=/path/to/dir`).

### 2. Run Single-Pass Continuous Perturbation Inference (Single GPU)

Pretrained CAR-CellGemma adapter weights (`lora_adapter/`, `dense_head.safetensors`, `dense_config.json`, ~307 MB) are prepared for Hugging Face at [`Rongsong/CAR-CellGemma`](https://huggingface.co/Rongsong/CAR-CellGemma) and load cleanly on top of [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b):

```bash
python src/inference/predict_perturbation.py \
  --base-model google/cellgemma-e4b \
  --checkpoint Rongsong/CAR-CellGemma \
  --perturbation "FOXO1 overexpression (CRISPRa/OE) in human CAR-T cells" \
  --x-ctrl path/to/baseline_log1p.npy \
  --x-base path/to/domain_prior_log1p.npy \
  --out predicted_foxo1_oe.npz
```

### 3. Full Atlas Harmonization, Training & Benchmarking

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the complete step-by-step execution order covering 102-cohort atlas construction, shared-KV LoRA + FiLM training, 21-arm perturbation benchmarking, 19-arm clinical LOCO/landmark modeling, and 107-patient longitudinal verification.

---

## Data Availability & Ethics

All 102 human single-cell RNA sequencing cohorts analyzed in this study are publicly available, de-identified datasets obtained from GEO, ArrayExpress, the Broad Single Cell Portal, and Zenodo. Complete accession numbers, disease domains, cell counts, and four-axis split assignments are cataloged in `data/main/Supplementary_Table_S1.xlsx` and `data/main/Table_S1_102_Cohorts_Catalog_v31.csv`. Raw third-party single-cell matrices are not redistributed in this repository; users should obtain them directly from their original accessions and run `src/atlas/`.

---

## Citation

If you use CAR-CellGemma or the 102-cohort pan-CAR benchmark in your research, please cite:

```bibtex
@article{ling2026carcellgemma,
  title   = {CAR-CellGemma: continuous single-cell perturbation decoding links CAR-T engineering with clinical outcomes},
  author  = {Ling, Rongsong and Zhang, Caihua and Zhou, Guanghua and Xiong, Gan and Li, Kang and Chen, Demeng and Cheng, Maosheng and Zhou, Ruoxin},
  year    = {2026},
  note    = {Preprint / Manuscript in preparation}
}
```

## License

Code in this repository is released under the [MIT License](LICENSE). Downstream use of the base `CellGemma-E4B` foundation weights remains subject to the upstream model license.
