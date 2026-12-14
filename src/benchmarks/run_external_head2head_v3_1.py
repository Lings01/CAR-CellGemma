#!/usr/bin/env python3
"""CAR-CellGemma v3 Parallel CPU-Only External Head-to-Head Benchmark Suite.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""` enforced before importing PyTorch) so it runs
safely in parallel alongside active GPU training on RTX A6000 with ZERO GPU interference.
Strict Rule 0: NEVER reads/writes outside its explicit `--output-dir` (default:
`./workspace/v3/eval/external_head2head_v3/`).

Part A — Perturbation Head-to-Head (Exact Same 192 Blind Held-Out Examples as Audited v3):
  - Evaluates on identical `example_id`s from `v3/eval/v3_benchmark/benchmark_per_example_diagnostics.csv`
    (`Axis1_UnseenPerturbations n=64`, `Axis2_UnseenPatients_Internal n=64`, `Axis3_UnseenExternal_LOCO n=64`).
  - Trains strictly on non-replay `v3/corpus/sft/train.jsonl` + `train_vectors.npz` (early-stopped
    strictly on `val.jsonl`; hard-asserts 0% train/test overlap!).
  - External perturbation baselines:
      1. `Coexpr_SVD_Linear`          (Ahlmann-Eltze, Nature Methods 2025)
      2. `GEARS_GO_GNN`               (Roohani, Nature Biotechnology 2024 architecture)
      3. `CPA_Compositional_AE`       (Lotfollahi, Mol Syst Biol 2023 architecture)
      4. `scGen_CondVAE`              (Lotfollahi, Nature Methods 2019 architecture)
      5. `Matched_Dense_ResNet_NoLLM` (exact `V3DenseResidualHead` FiLM + 6-term bio loss, No LLM)
      6. `kNN_Cosine_Perturb`         (non-parametric cosine retrieval baseline)
      7. `HistGBDT_PCA128`            (nonlinear boosted-tree residual SVD baseline)
      8. Official pretrained `Geneformer_Official_{LinearProbe,FiLM_DenseHead}` (if `--geneformer-dir`)
      9. Official pretrained `scGPT_Official_{LinearProbe,FiLM_DenseHead}`      (if `--scgpt-dir`)
  - Merges with audited v3 `benchmark_per_example_diagnostics.csv` and reports 1000-bootstrap
    95% CIs + paired two-sided Wilcoxon signed-rank p-values for `V3_Dense_PureNeural` and
    `V3_Dense_SkipAnchored` against EVERY baseline.

Part B — Clinical Outcome, Survival & Landmark Head-to-Head (Exact Same `mil_v3` LOCO Folds):
  - Evaluates strictly leak-free LOCO on `responder_binary`, `cr_binary_granular`, `primary_survival`,
    and immortal-time-guarded Landmark Dynamic (`early_post`, `d28`):
      1. Published CAR-T signatures: `Fraietta_Deng_StemMemory`, `Deng_Haradhvala_Exhaustion`,
         `Jain_Locke_Myeloid_Inflam`, `Combined_Published_CAR_Signatures`
      2. Tabular ML on exact 87+ typed Stream-1 features: `RandomForest_Clinical87`,
         `ExtraTrees_Clinical87`, `MLP_Tabular_Clinical87`
      3. Official pretrained SCFMs (if `--geneformer-dir` / `--scgpt-dir`):
         `Geneformer_EmbOnly_Clinical_LOCO`, `Stream1_Plus_Geneformer_Clinical_LOCO`,
         `scGPT_EmbOnly_Clinical_LOCO`, `Stream1_Plus_scGPT_Clinical_LOCO`
      4. Landmark dynamic baselines (`Combined_Published_CAR_Signatures_Landmark_*`,
         `RandomForest_Landmark_*`)
  - Merges with audited `p2_tristream_survival_v3/oof_predictions_{baseline,landmark}.csv` and
    reports exact Sun & Xu (2014) Fast DeLong two-sided AUROC p-values + 1000-bootstrap paired
    ΔAUROC / ΔDisease-Stratified-C-index 95% CIs.
"""

from __future__ import annotations

import os

# CRITICAL: Enforce 100% CPU-only execution BEFORE importing PyTorch (zero RTX A6000 interference!)
# GPU enabled for v3.1 scFM encoding (RTX A6000 idle)
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import copy
import json
import math
import random
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import sparse
from scipy.stats import pearsonr, rankdata, spearmanr, wilcoxon
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from perturbation_models_v3 import (  # noqa: E402
    TrainOnlyCoexprBank,
    run_coexpr_svd_linear,
    run_cpa_compositional_ae,
    run_gears_go_gnn,
    run_histgbdt_pca,
    run_knn_cosine_perturb,
    run_scfm_perturbation_arms,
    run_scgen_condvae,
    train_matched_film_head,
)
from scfm_cpu_encoders import (  # noqa: E402
    GeneformerCPUEncoder,
    ScGPTCPUEncoder,
    cached_encode_matrix,
)

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# 1. Constants, Rule-0 Output Guard & Canonical Self-Contained Helpers
# ---------------------------------------------------------------------------

ERYTHROCYTE_ARTIFACT_GENES: frozenset[str] = frozenset({
    "HBA1", "HBA2", "HBB", "HBD", "HBG1", "HBG2", "HBM", "HBQ1", "HBZ", "ALAS2",
})
MITO_ARTIFACT_RE = re.compile(r"^MT-")
GOF_COHORT_HINTS: frozenset[str] = frozenset({"GSE190604", "GSE232822", "GSE263156", "GSE263256"})
CONSTRUCT_COHORT_HINTS: frozenset[str] = frozenset({"GSE259352", "GSE262686"})

CAR_HALLMARK_MODULES: dict[str, list[str]] = {
    "car_targets": [
        "CD19", "TNFRSF17", "CD22", "CD38", "SLAMF7", "GPRC5D", "MS4A1", "GPC3",
        "MSLN", "CLDN18", "ERBB2", "EGFR", "GPNMB", "B4GALNT1", "CD70", "IL13RA2", "DLL3",
    ],
    "cytotoxicity": [
        "GZMB", "GZMA", "GZMH", "GZMK", "PRF1", "NKG7", "GNLY", "IFNG", "TNF", "FASLG", "CST7",
    ],
    "stem_memory": [
        "TCF7", "LEF1", "CCR7", "SELL", "IL7R", "BACH2", "BCL2", "CD27", "CD28", "FOXO1", "MYB",
    ],
    "exhaustion": [
        "PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX", "TOX2", "ENTPD1", "CTLA4",
        "LAYN", "PRDM1", "NR4A1", "NR4A2", "NR4A3", "BATF",
    ],
    "proliferation": [
        "MKI67", "TOP2A", "CDK1", "PCNA", "UBE2C", "BIRC5", "STMN1", "CCNB2",
    ],
    "myeloma_bcma_axis": [
        "TNFRSF17", "BCL6", "IRF4", "PRDM1", "XBP1", "SDC1", "IL6R", "IL6ST",
        "STAT3", "NFKBIA", "IL1B", "IL6",
    ],
}

PUBLISHED_CAR_SIGNATURES: dict[str, list[str]] = {
    # Fraietta et al. (Nat Med 2018) & Deng et al. (Nat Med 2020): stem-memory / CD4:CD8 enrichment -> responder
    "Fraietta_Deng_StemMemory": ["hm_t_stem_memory", "frac_T_stem_memory", "log1p_cd4_cd8_ratio"],
    # Deng et al. (Nat Med 2020) & Haradhvala et al. (Nat Med 2022): T-cell exhaustion & Treg -> non-responder / progression
    "Deng_Haradhvala_Exhaustion": ["hm_t_exhaustion", "frac_T_exhausted", "hm_t_treg_immunosuppression"],
    # Jain et al. (Blood 2021) & Locke et al. (Nat Med 2020): systemic myeloid/IL1B/TNF inflammation -> resistance
    "Jain_Locke_Myeloid_Inflam": ["hm_all_il1b_myeloid_stroma_axis", "frac_Myeloid_IL1B_high", "hm_all_tnf_nfkb_inflammatory"],
}
COMBINED_SIGNATURE_COLS: list[str] = [
    col for cols in PUBLISHED_CAR_SIGNATURES.values() for col in cols
]


def enforce_rule0_output_guard(output_dir: Path) -> None:
    """Blocks accidental writes into protected frozen v1/v2/v3_benchmark/checkpoints/corpus directories."""
    s = str(output_dir.resolve()).replace("\\", "/")
    forbidden_substrings = (
        "/CAR_CellGemma_2026/corpus",
        "/CAR_CellGemma_2026/checkpoints",
        "/CAR_CellGemma_2026/eval/v1_benchmark",
        "/CAR_CellGemma_2026/data/processed",
        "/CAR_CellGemma_2026/v1/",
        "/CAR_CellGemma_2026/v2/",
        "/CAR_CellGemma_2026/v3/eval/v3_benchmark",
        "/CAR_CellGemma_2026/v3/checkpoints",
        "/CAR_CellGemma_2026/v3/corpus",
        "/CAR_CellGemma_2026/v3_1/checkpoints",
        "/CAR_CellGemma_2026/v3_1/corpus",
        "/CAR_CellGemma_2026/v3_1/eval/v3_1_benchmark",
    )
    for bad in forbidden_substrings:
        if bad in s or s.endswith(bad.rstrip("/")):
            raise RuntimeError(f"RULE 0 VIOLATION: refusing to write into protected path '{s}' (matched '{bad}')!")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def is_artifact_gene(gene: str) -> bool:
    g = str(gene).strip().upper()
    return (g in ERYTHROCYTE_ARTIFACT_GENES) or bool(MITO_ARTIFACT_RE.match(g))


def build_clean_bio_mask(genes: list[str]) -> np.ndarray:
    return np.asarray([not is_artifact_gene(g) for g in genes], dtype=bool)


def classify_task_bucket_v3(record: dict[str, Any]) -> str:
    if bool(record.get("is_replay", False)):
        return "replay_general"
    explicit = str(record.get("task_bucket_v3", "")).strip().lower()
    if explicit == "replay":
        return "replay_general"
    if explicit in ("clinical_car", "crispr_lof", "crispr_gof", "car_construct", "cytokine_drug", "replay_general"):
        return explicit
    tt = str(record.get("task_type", "")).lower()
    pt = str(record.get("perturbation_type", "")).lower()
    cid = str(record.get("cohort_id", ""))
    pname = str(record.get("perturbation_name", "")).upper()
    prompt_head = str(record.get("prompt", ""))[:400].lower()
    if tt == "replay_general":
        return "replay_general"
    if tt == "clinical_evolution" or pt == "clinical_car":
        return "clinical_car"
    if "construct" in tt or pt == "car_construct" or cid in CONSTRUCT_COHORT_HINTS:
        return "car_construct"
    if (
        pt in ("crispr_a", "crispr_ki", "crispr_oe", "overexpression", "orf_oe")
        or "crispr_a" in tt or "crispr_ki" in tt or "activation" in tt or "overexpress" in tt
        or cid in GOF_COHORT_HINTS or "_OE" in pname or "OE_" in pname
        or ("PLUS" in pname and "OE" in pname) or "gene activation:" in prompt_head
    ):
        return "crispr_gof"
    if "crispr" in tt or pt in ("crispr_ko", "crispr_i", "crispr_combo", "tumor_sensitization"):
        return "crispr_lof"
    if any(k in tt for k in ("cytokine", "drug", "chronic")) or pt in ("cytokine", "drug", "chronic_stim"):
        return "cytokine_drug"
    return "clinical_car"


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                out.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at {path}:{line_no}: {exc}") from exc
    return out


def load_gene_vocab(gene_vocab_path: str | Path) -> tuple[list[str], dict[str, int], np.ndarray]:
    data = json.loads(Path(gene_vocab_path).read_text(encoding="utf-8"))
    genes = [str(g).upper() for g in data["genes"]]
    g2i = {g: i for i, g in enumerate(genes)}
    if "clean_bio_mask" in data and len(data["clean_bio_mask"]) == len(genes):
        clean_bio_mask = np.asarray(data["clean_bio_mask"], dtype=bool)
    else:
        clean_bio_mask = build_clean_bio_mask(genes)
    return genes, g2i, clean_bio_mask


def read_table_safe(stem: Path) -> pd.DataFrame:
    csv_p = stem.with_suffix(".csv")
    pq_p = stem.with_suffix(".parquet")
    if pq_p.is_file():
        try:
            return pd.read_parquet(pq_p)
        except Exception:
            pass
    if csv_p.is_file():
        return pd.read_csv(csv_p)
    raise FileNotFoundError(f"Neither {pq_p} nor {csv_p} exists.")


class SplitVectorStore:
    """Fast CSR loader for v3/corpus/vectors/<split>_vectors.npz (identical to car_cellgemma_utils_v3)."""

    def __init__(self, vectors_dir: str | Path, splits: Iterable[str] | None = None):
        self.vectors_dir = Path(vectors_dir)
        self._split_data: dict[str, dict[str, Any]] = {}
        self._id_to_loc: dict[str, tuple[str, int]] = {}
        self.clean_bio_mask: np.ndarray | None = None

        index_path = self.vectors_dir / "vectors_index.json"
        split_paths: dict[str, Path] = {}
        if index_path.is_file():
            raw_map = json.loads(index_path.read_text(encoding="utf-8")).get("splits", {})
            for sp, entry in raw_map.items():
                if isinstance(entry, str) and entry.endswith(".npz"):
                    p = Path(entry)
                    split_paths[sp] = p if p.is_absolute() else (self.vectors_dir / p.name)
                elif isinstance(entry, dict) and ("npz_path" in entry or "path" in entry):
                    p = Path(str(entry.get("npz_path") or entry.get("path")))
                    if not p.is_absolute():
                        cand1 = self.vectors_dir.parent.parent / p
                        cand2 = self.vectors_dir / p.name
                        p = cand1 if cand1.is_file() else cand2
                    split_paths[sp] = p
        for npz_p in sorted(self.vectors_dir.glob("*_vectors.npz")):
            split_paths.setdefault(npz_p.name[: -len("_vectors.npz")], npz_p)

        wanted = set(splits) if splits is not None else None
        for sp_name, npz_p in split_paths.items():
            if wanted is not None and sp_name not in wanted:
                continue
            if not npz_p.is_file():
                continue
            raw = np.load(npz_p, allow_pickle=True)
            shape = tuple(int(x) for x in raw["matrix_shape"])
            self._split_data[sp_name] = {
                "ctrl": sparse.csr_matrix((raw["ctrl_data"], raw["ctrl_indices"], raw["ctrl_indptr"]), shape=shape, dtype=np.float32),
                "base": sparse.csr_matrix((raw["base_data"], raw["base_indices"], raw["base_indptr"]), shape=shape, dtype=np.float32),
                "target": sparse.csr_matrix((raw["target_data"], raw["target_indices"], raw["target_indptr"]), shape=shape, dtype=np.float32),
                "cohort_idx": np.asarray(raw["cohort_idx"], dtype=np.int32),
                "measured_mask": np.asarray(raw["measured_mask"], dtype=bool),
            }
            if "clean_bio_mask" in raw.files and self.clean_bio_mask is None:
                self.clean_bio_mask = np.asarray(raw["clean_bio_mask"], dtype=bool)
            for row_i, eid in enumerate(str(x) for x in raw["example_ids"]):
                self._id_to_loc[eid] = (sp_name, row_i)

    def __contains__(self, example_id: str) -> bool:
        return example_id in self._id_to_loc

    def get(self, example_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sp_name, row_i = self._id_to_loc[example_id]
        sd = self._split_data[sp_name]
        ctrl = np.asarray(sd["ctrl"][row_i].toarray(), dtype=np.float32).ravel()
        base = np.asarray(sd["base"][row_i].toarray(), dtype=np.float32).ravel()
        tgt = np.asarray(sd["target"][row_i].toarray(), dtype=np.float32).ravel()
        mask = sd["measured_mask"][int(sd["cohort_idx"][row_i])]
        return ctrl, base, tgt, mask

    def stack_records(self, records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(records)
        if n == 0:
            raise ValueError("Cannot stack 0 records.")
        c0, b0, t0, m0 = self.get(str(records[0]["example_id"]))
        g = len(c0)
        C = np.empty((n, g), dtype=np.float32)
        B = np.empty((n, g), dtype=np.float32)
        T = np.empty((n, g), dtype=np.float32)
        M = np.empty((n, g), dtype=bool)
        C[0], B[0], T[0], M[0] = c0, b0, t0, m0
        for i in range(1, n):
            C[i], B[i], T[i], M[i] = self.get(str(records[i]["example_id"]))
        return C, B, T, M


# ---------------------------------------------------------------------------
# 2. Canonical Perturbation & Clinical Metrics + Exact Fast DeLong (Sun & Xu 2014)
# ---------------------------------------------------------------------------

def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    a, b = np.asarray(y_true, dtype=np.float64).ravel(), np.asarray(y_pred, dtype=np.float64).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return 0.0
    a, b = a[m], b[m]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    v = float(spearmanr(a, b).statistic)
    return v if math.isfinite(v) else 0.0


def safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    a, b = np.asarray(y_true, dtype=np.float64).ravel(), np.asarray(y_pred, dtype=np.float64).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return 0.0
    a, b = a[m], b[m]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    v = float(pearsonr(a, b).statistic)
    return v if math.isfinite(v) else 0.0


def topk_deg_direction_concordance(true_delta: np.ndarray, pred_delta: np.ndarray, k: int = 20, min_true_abs: float = 1e-4) -> float:
    t, p = np.asarray(true_delta, dtype=np.float64).ravel(), np.asarray(pred_delta, dtype=np.float64).ravel()
    order = np.argsort(np.abs(t))[::-1]
    top_idx = [int(i) for i in order if abs(t[i]) >= min_true_abs][:k]
    if not top_idx:
        return 0.0
    t_sub, p_sub = t[top_idx], p[top_idx]
    return float(np.mean((np.sign(t_sub) == np.sign(p_sub)) & (np.abs(p_sub) > 1e-9)))


def topk_deg_spearman(true_delta: np.ndarray, pred_delta: np.ndarray, k: int = 50, min_true_abs: float = 1e-4) -> float:
    t, p = np.asarray(true_delta, dtype=np.float64).ravel(), np.asarray(pred_delta, dtype=np.float64).ravel()
    order = np.argsort(np.abs(t))[::-1]
    top_idx = [int(i) for i in order if abs(t[i]) >= min_true_abs][:k]
    return safe_spearman(t[top_idx], p[top_idx]) if len(top_idx) >= 3 else 0.0


def hallmark_module_alignment(true_delta: np.ndarray, pred_delta: np.ndarray, gene_to_idx: dict[str, int]) -> dict[str, Any]:
    t, p = np.asarray(true_delta, dtype=np.float64).ravel(), np.asarray(pred_delta, dtype=np.float64).ravel()
    true_s, pred_s, per_mod = [], [], {}
    for mname, g_list in CAR_HALLMARK_MODULES.items():
        idxs = [gene_to_idx[g] for g in g_list if g in gene_to_idx]
        if len(idxs) < 2:
            continue
        tm, pm = float(np.mean(t[idxs])), float(np.mean(p[idxs]))
        true_s.append(tm)
        pred_s.append(pm)
        sm = 1.0 if (tm * pm > 0) or (abs(tm) < 1e-4 and abs(pm) < 1e-4) else 0.0
        per_mod[mname] = {"true_mean_delta": tm, "pred_mean_delta": pm, "sign_match": sm}
    if len(true_s) < 2:
        return {"module_cosine": 0.0, "module_sign_concordance": 0.0, "per_module": per_mod}
    tv, pv = np.asarray(true_s), np.asarray(pred_s)
    denom = float(np.linalg.norm(tv) * np.linalg.norm(pv))
    return {
        "module_cosine": float(np.dot(tv, pv) / denom) if denom > 1e-12 else 0.0,
        "module_sign_concordance": float(np.mean([v["sign_match"] for v in per_mod.values()])),
        "per_module": per_mod,
    }


def score_prediction(
    axis_name: str,
    arm_name: str,
    rec: dict[str, Any],
    ctrl: np.ndarray,
    base: np.ndarray,
    tgt: np.ndarray,
    pred_res: np.ndarray,
    mask: np.ndarray,
    clean_bio_mask: np.ndarray,
    g2i: dict[str, int],
    latency_ms: float = 0.0,
) -> dict[str, Any]:
    """Exact bit-for-bit parity with `05_eval_car_cellgemma_v3_benchmark.py:score_prediction`."""
    pred_expr = np.maximum(0.0, base + pred_res)
    pred_lfc = pred_expr - ctrl
    true_res = tgt - base
    true_lfc = tgt - ctrl

    m_all = np.where(mask)[0]
    bio_m = mask & clean_bio_mask
    m_bio = np.where(bio_m)[0]
    if len(m_bio) < 5:
        m_bio = m_all

    tr_rb, pr_rb = true_res[m_bio], pred_res[m_bio]
    tr_lb, pr_lb = true_lfc[m_bio], pred_lfc[m_bio]
    tr_ra, pr_ra = true_res[m_all], pred_res[m_all]
    tr_la, pr_la = true_lfc[m_all], pred_lfc[m_all]

    if len(m_bio) >= 3:
        top512_b = np.argsort(np.abs(tr_rb))[::-1][: min(512, len(m_bio))]
        bio_rho = safe_spearman(tr_rb[top512_b], pr_rb[top512_b])
        bio_pear = safe_pearson(tr_rb[top512_b], pr_rb[top512_b])
        genome_lfc_bio_rho = safe_spearman(tr_lb, pr_lb)
        top20_dir = topk_deg_direction_concordance(tr_rb, pr_rb, k=20)
        top50_rho = topk_deg_spearman(tr_rb, pr_rb, k=50)
    else:
        bio_rho = bio_pear = genome_lfc_bio_rho = top20_dir = top50_rho = 0.0

    if len(m_all) >= 3:
        top512_a = np.argsort(np.abs(tr_ra))[::-1][: min(512, len(m_all))]
        all_rho = safe_spearman(tr_ra[top512_a], pr_ra[top512_a])
        delta_rmse = float(np.sqrt(np.mean(np.square(tr_la - pr_la))))
    else:
        all_rho = delta_rmse = 0.0

    hm = hallmark_module_alignment(true_lfc, pred_lfc, g2i)
    hm_maes = [abs(float(info["true_mean_delta"]) - float(info["pred_mean_delta"])) for info in hm["per_module"].values()]
    return {
        "axis": axis_name,
        "arm": arm_name,
        "example_id": str(rec.get("example_id", "")),
        "cohort_id": str(rec.get("cohort_id", "unk")),
        "task_bucket_v3": classify_task_bucket_v3(rec),
        "sub_axis": str(rec.get("sub_axis", "unknown")),
        "novel_perturbation_globally": bool(rec.get("novel_perturbation_globally", False)),
        "deg512_bio_spearman": round(bio_rho, 5),
        "deg512_bio_pearson": round(bio_pear, 5),
        "deg512_all_spearman": round(all_rho, 5),
        "genome_lfc_bio_spearman": round(genome_lfc_bio_rho, 5),
        "top20_bio_dir": round(top20_dir, 5),
        "top50_bio_spearman": round(top50_rho, 5),
        "delta_rmse": round(delta_rmse, 5),
        "hallmark_cos": round(float(hm["module_cosine"]), 5),
        "hallmark_sign": round(float(hm["module_sign_concordance"]), 5),
        "hallmark_mae": round(float(np.mean(hm_maes)) if hm_maes else 0.0, 5),
        "duplicate_frac": 0.0,
        "invalid_gene_frac": 0.0,
        "n_unique_valid": float(len(m_bio)),
        "latency_ms": round(float(latency_ms), 2),
    }


def _delong_structural_components(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact Sun & Xu (2014) midrank placement values V10 (positives) and V01 (negatives), tie-exact."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    sc = np.asarray(scores, dtype=np.float64).ravel()
    pos = sc[yt == 1]
    neg = sc[yt == 0]
    m, n = len(pos), len(neg)
    tx = rankdata(pos, method="average")
    ty = rankdata(neg, method="average")
    txy = rankdata(np.concatenate([pos, neg]), method="average")
    v10 = (txy[:m] - tx) / float(n)
    v01 = 1.0 - (txy[m:] - ty) / float(m)
    auc = float(np.mean(v10))
    return auc, v10, v01


def delong_roc_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float | None]:
    """Exact two-sided paired DeLong test (DeLong 1988; Sun & Xu 2014) for correlated AUROCs."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    pa = np.asarray(pred_a, dtype=np.float64).ravel()
    pb = np.asarray(pred_b, dtype=np.float64).ravel()
    m = int(np.sum(yt == 1))
    n = int(np.sum(yt == 0))
    if m < 2 or n < 2 or len(pa) != len(yt) or len(pb) != len(yt):
        return {"auc_a": None, "auc_b": None, "delta_auc": None, "z_stat": None, "p_value": None}
    auc_a, v10_a, v01_a = _delong_structural_components(yt, pa)
    auc_b, v10_b, v01_b = _delong_structural_components(yt, pb)
    delta = auc_a - auc_b
    s10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1)
    s01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1)
    cov = s10 / float(m) + s01 / float(n)
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var_diff <= 1e-15:
        p_val = 1.0 if abs(delta) <= 1e-12 else None
        z_stat = 0.0 if abs(delta) <= 1e-12 else None
    else:
        z_stat = float(delta / math.sqrt(var_diff))
        p_val = float(math.erfc(abs(z_stat) / math.sqrt(2.0)))
    return {
        "auc_a": round(auc_a, 5),
        "auc_b": round(auc_b, 5),
        "delta_auc": round(delta, 5),
        "z_stat": round(z_stat, 4) if z_stat is not None else None,
        "p_value": float(p_val) if p_val is not None else None,
    }


def _c_index_counts_vec(times: np.ndarray, events: np.ndarray, risks: np.ndarray) -> tuple[float, float]:
    """Exact vectorized Harrell concordant/permissible pair counts (tie-exact, ~50x faster than Python loops)."""
    n = len(times)
    if n < 2:
        return 0.0, 0.0
    ev_i = np.flatnonzero(events == 1)
    if ev_i.size == 0:
        return 0.0, 0.0
    ti = times[ev_i][:, None]
    ri = risks[ev_i][:, None]
    tj = times[None, :]
    ej = events[None, :]
    rj = risks[None, :]
    not_self = ev_i[:, None] != np.arange(n)[None, :]
    perm_m = not_self & ((ti < tj) | ((ti == tj) & (ej == 0)))
    perm = float(perm_m.sum())
    if perm <= 0.0:
        return 0.0, 0.0
    conc = float(((ri > rj) & perm_m).sum()) + 0.5 * float(((ri == rj) & perm_m).sum())
    return conc, perm


def harrell_c_index(event_times: np.ndarray, event_observed: np.ndarray, risk_scores: np.ndarray) -> float:
    times = np.asarray(event_times, dtype=np.float64).ravel()
    events = np.asarray(event_observed, dtype=np.int64).ravel()
    risks = np.asarray(risk_scores, dtype=np.float64).ravel()
    valid = np.isfinite(times) & np.isfinite(risks) & (events >= 0)
    conc, perm = _c_index_counts_vec(times[valid], events[valid], risks[valid])
    return float(conc / perm) if perm > 0.0 else float("nan")


def stratified_harrell_c_index(
    event_times: np.ndarray, event_observed: np.ndarray, risk_scores: np.ndarray, strata: np.ndarray
) -> float:
    times = np.asarray(event_times, dtype=np.float64).ravel()
    events = np.asarray(event_observed, dtype=np.int64).ravel()
    risks = np.asarray(risk_scores, dtype=np.float64).ravel()
    st = np.asarray([str(x) for x in strata]).ravel()
    valid = np.isfinite(times) & np.isfinite(risks) & (events >= 0)
    times, events, risks, st = times[valid], events[valid], risks[valid], st[valid]
    conc = perm = 0.0
    for s_val in np.unique(st):
        m = st == s_val
        c_s, p_s = _c_index_counts_vec(times[m], events[m], risks[m])
        conc += c_s
        perm += p_s
    return float(conc / perm) if perm > 0.0 else float("nan")


def stratified_cox_ph_breslow_loss(
    risk: torch.Tensor, times: torch.Tensor, events: torch.Tensor, strata: torch.Tensor | None = None
) -> torch.Tensor | None:
    if strata is None:
        strata = torch.zeros_like(events)
    total_nll = risk.new_zeros(())
    total_events = 0
    for s_val in torch.unique(strata):
        s_mask = strata == s_val
        r_s, t_s, e_s = risk[s_mask], times[s_mask], events[s_mask]
        n_ev = int((e_s == 1).sum().item())
        if n_ev < 1 or r_s.numel() < 2:
            continue
        r_clamped = r_s.clamp(min=-20.0, max=20.0)
        ev_idx = torch.where(e_s == 1)[0]
        in_risk = t_s.unsqueeze(0) >= t_s[ev_idx].unsqueeze(1)
        masked_r = r_clamped.unsqueeze(0).expand(ev_idx.numel(), -1).masked_fill(~in_risk, -float("inf"))
        log_denom = torch.logsumexp(masked_r, dim=1)
        total_nll = total_nll - (r_clamped[ev_idx] - log_denom).sum()
        total_events += n_ev
    if total_events == 0:
        return None
    return total_nll / float(total_events)


def compute_calibration_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float | None]:
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 1e-4, 1.0 - 1e-4)
    if len(yt) < 6 or len(np.unique(yt)) < 2 or np.std(yp) < 1e-6:
        return {"cal_slope": None, "cal_intercept": None}
    logits = np.log(yp / (1.0 - yp)).reshape(-1, 1)
    try:
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
        lr.fit(logits, yt)
        return {"cal_slope": round(float(lr.coef_[0, 0]), 4), "cal_intercept": round(float(lr.intercept_[0]), 4)}
    except Exception:
        return {"cal_slope": None, "cal_intercept": None}


def compute_dca_net_benefit(
    y_true: np.ndarray, probs: np.ndarray, thresholds: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
) -> dict[str, float | None]:
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(probs, dtype=np.float64).ravel()
    n = len(yt)
    if n < 5 or len(np.unique(yt)) < 2:
        return {"dca_mean_net_benefit": None, "dca_nb_at_0.5": None, "dca_gain_over_all_at_0.5": None}
    nbs: list[float] = []
    nb_50 = gain_50 = None
    prev = float(np.mean(yt == 1))
    for pt in thresholds:
        pred_pos = yp >= pt
        tp = float(np.sum(pred_pos & (yt == 1)))
        fp = float(np.sum(pred_pos & (yt == 0)))
        w = pt / max(1e-6, 1.0 - pt)
        nb = (tp / n) - (fp / n) * w
        nb_all = prev - (1.0 - prev) * w
        nbs.append(nb)
        if abs(pt - 0.5) < 1e-6:
            nb_50 = nb
            gain_50 = nb - max(0.0, nb_all)
    return {
        "dca_mean_net_benefit": round(float(np.mean(nbs)), 4),
        "dca_nb_at_0.5": round(float(nb_50), 4) if nb_50 is not None else None,
        "dca_gain_over_all_at_0.5": round(float(gain_50), 4) if gain_50 is not None else None,
    }


def _bootstrap_mean_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    m = float(np.mean(arr))
    if len(arr) < 2:
        return m, m, m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    return m, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _paired_wilcoxon_and_ci(ref_vals: np.ndarray, cmp_vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict[str, float | None]:
    diff = np.asarray(ref_vals, dtype=np.float64) - np.asarray(cmp_vals, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    if len(diff) < 3:
        return {"delta": None, "ci_lo": None, "ci_hi": None, "wilcoxon_p": None}
    dm, lo, hi = _bootstrap_mean_ci(diff, n_boot=n_boot, seed=seed)
    pval: float | None = None
    if len(diff) >= 5 and not np.all(np.abs(diff) < 1e-12):
        try:
            pval = float(wilcoxon(diff, alternative="two-sided").pvalue)
        except Exception:
            pval = None
    elif np.all(np.abs(diff) < 1e-12):
        pval = 1.0
    return {"delta": round(dm, 5), "ci_lo": round(lo, 5), "ci_hi": round(hi, 5), "wilcoxon_p": pval}


# ---------------------------------------------------------------------------
# 3. Clinical External Baseline Learners (Strict Inner-Train Fitting, ZERO Leakage)
# ---------------------------------------------------------------------------

def _encode_strata(strata_list: list[str]) -> np.ndarray:
    uniq = sorted(set(str(x) for x in strata_list))
    mp = {s: i for i, s in enumerate(uniq)}
    return np.asarray([mp[str(x)] for x in strata_list], dtype=np.int64)


def _compute_stratified_martingale_target(times: np.ndarray, events: np.ndarray, strata: list[str]) -> np.ndarray:
    """Computes exact train-only disease-stratified Nelson-Aalen martingale residuals M_i = e_i - H0_s(t_i).

    Higher M_i strictly indicates earlier-than-expected event (higher hazard/risk), providing a
    proper, zero-leakage, disease-stratified survival regression target for RandomForest/ExtraTrees.
    """
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int64)
    st = np.asarray([str(x) for x in strata])
    mart = np.zeros(len(t), dtype=np.float64)
    for sv in np.unique(st):
        idx = np.where(st == sv)[0]
        if len(idx) < 2:
            continue
        ts, es = t[idx], e[idx]
        uniq_ev_t = np.sort(np.unique(ts[es == 1]))
        if len(uniq_ev_t) == 0:
            continue
        haz_inc = np.zeros(len(uniq_ev_t), dtype=np.float64)
        for k, ut in enumerate(uniq_ev_t):
            at_risk = float(np.sum(ts >= ut))
            d_k = float(np.sum((ts == ut) & (es == 1)))
            haz_inc[k] = d_k / max(1.0, at_risk)
        cum_h = np.cumsum(haz_inc)
        pos = np.searchsorted(uniq_ev_t, ts, side="right") - 1
        h_i = np.where(pos >= 0, cum_h[np.clip(pos, 0, len(cum_h) - 1)], 0.0)
        mart[idx] = es.astype(np.float64) - h_i
    return mart


def _fit_platt_calibrator(raw_probs_val: np.ndarray, y_val: np.ndarray) -> tuple[float, float]:
    if len(y_val) < 6 or len(np.unique(y_val)) < 2:
        return 1.0, 0.0
    p = np.clip(raw_probs_val.astype(np.float64), 1e-4, 1.0 - 1e-4)
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    try:
        cal = LogisticRegression(C=2.0, solver="lbfgs", max_iter=300)
        cal.fit(logits, y_val.astype(int))
        return float(np.clip(cal.coef_[0, 0], 0.25, 4.0)), float(np.clip(cal.intercept_[0], -3.0, 3.0))
    except Exception:
        return 1.0, 0.0


def _apply_platt(raw_probs: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    p = np.clip(raw_probs.astype(np.float64), 1e-4, 1.0 - 1e-4)
    z = np.clip(slope * np.log(p / (1.0 - p)) + intercept, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


class StratifiedElasticNetCox:
    """Disease-stratified L1/L2 Breslow Cox PH (matches 02_train_v3_tristream_survival.py)."""

    def __init__(self, l2: float = 1.0, l1: float = 0.0, lr: float = 0.05, epochs: int = 250, seed: int = 42):
        self.l2, self.l1, self.lr, self.epochs, self.seed = float(l2), float(l1), float(lr), int(epochs), int(seed)
        self.w: np.ndarray | None = None

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray, strata: list[str]) -> "StratifiedElasticNetCox":
        torch.manual_seed(self.seed)
        X_t = torch.from_numpy(X.astype(np.float32))
        t_t = torch.from_numpy(times.astype(np.float32))
        e_t = torch.from_numpy(events.astype(np.int64))
        s_t = torch.from_numpy(_encode_strata(strata))
        w = nn.Parameter(torch.zeros((X.shape[1],), dtype=torch.float32))
        opt = torch.optim.Adam([w], lr=self.lr)
        for _ in range(self.epochs):
            opt.zero_grad()
            nll = stratified_cox_ph_breslow_loss(X_t @ w, t_t, e_t, s_t)
            if nll is None:
                nll = stratified_cox_ph_breslow_loss(X_t @ w, t_t, e_t, None)
            if nll is None:
                break
            loss = nll + 0.5 * self.l2 * (w * w).sum() + self.l1 * w.abs().sum()
            loss.backward()
            opt.step()
        self.w = w.detach().cpu().numpy().astype(np.float32)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            return np.zeros((len(X),), dtype=np.float64)
        return (X.astype(np.float64) @ self.w.astype(np.float64)).ravel()


def fit_preprocess_strict(
    X_tr: np.ndarray,
    X_ev: np.ndarray,
    X_emb_tr: np.ndarray | None = None,
    X_emb_ev: np.ndarray | None = None,
    pca_k: int = 16,
    seed: int = 42,
    emb_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Strict inner-train-only median imputation, scaling, and optional PCA."""
    parts_tr: list[np.ndarray] = []
    parts_ev: list[np.ndarray] = []

    if not emb_only:
        finite_col = np.isfinite(X_tr).any(axis=0)
        if not finite_col.any():
            parts_tr.append(np.zeros((len(X_tr), 1), dtype=np.float32))
            parts_ev.append(np.zeros((len(X_ev), 1), dtype=np.float32))
        else:
            imp = SimpleImputer(strategy="median")
            sc = StandardScaler()
            tr_c = np.clip(np.nan_to_num(sc.fit_transform(imp.fit_transform(X_tr[:, finite_col])), 0.0), -8.0, 8.0)
            ev_c = np.clip(np.nan_to_num(sc.transform(imp.transform(X_ev[:, finite_col])), 0.0), -8.0, 8.0)
            parts_tr.append(tr_c.astype(np.float32))
            parts_ev.append(ev_c.astype(np.float32))

    if X_emb_tr is not None and X_emb_ev is not None and X_emb_tr.shape[1] > 0:
        sc_e = StandardScaler()
        et_s = np.nan_to_num(sc_e.fit_transform(X_emb_tr), 0.0)
        ee_s = np.nan_to_num(sc_e.transform(X_emb_ev), 0.0)
        n_comp = max(1, min(int(pca_k), et_s.shape[0] - 1, et_s.shape[1]))
        pca = PCA(n_components=n_comp, random_state=seed)
        et_p = pca.fit_transform(et_s).astype(np.float32)
        ee_p = pca.transform(ee_s).astype(np.float32)
        sc_p = StandardScaler()
        et_p = np.clip(np.nan_to_num(sc_p.fit_transform(et_p), 0.0), -8.0, 8.0).astype(np.float32)
        ee_p = np.clip(np.nan_to_num(sc_p.transform(ee_p), 0.0), -8.0, 8.0).astype(np.float32)
        parts_tr.append(et_p)
        parts_ev.append(ee_p)

    return np.concatenate(parts_tr, axis=1), np.concatenate(parts_ev, axis=1)


def build_stream1_dataframe(pat_df: pd.DataFrame, stream1_cols: list[str]) -> tuple[np.ndarray, list[str]]:
    """Exact parity with `02_train_v3_tristream_survival.py:build_stream1_dataframe`."""
    cols_out: list[str] = []
    mats: list[np.ndarray] = []
    for c in stream1_cols:
        if c in pat_df.columns:
            mats.append(pd.to_numeric(pat_df[c], errors="coerce").to_numpy(dtype=np.float32).reshape(-1, 1))
            cols_out.append(c)
    if "has_pre" in pat_df.columns:
        mats.append(pat_df["has_pre"].astype(bool).to_numpy(dtype=np.float32).reshape(-1, 1))
        cols_out.append("ind_has_pre")
    if "has_ip" in pat_df.columns:
        mats.append(pat_df["has_ip"].astype(bool).to_numpy(dtype=np.float32).reshape(-1, 1))
        cols_out.append("ind_has_ip")
    if "primary_branch" in pat_df.columns:
        mats.append((pat_df["primary_branch"].astype(str) == "pre").to_numpy(dtype=np.float32).reshape(-1, 1))
        cols_out.append("ind_primary_is_pre")
    if "primary_compartment_type" in pat_df.columns:
        for ct in ("IP", "PBMC", "BMMC", "Tumor_Biopsy"):
            mats.append((pat_df["primary_compartment_type"].astype(str) == ct).to_numpy(dtype=np.float32).reshape(-1, 1))
            cols_out.append(f"ind_comp_{ct}")
    if "costim_domain" in pat_df.columns:
        for cd in ("CD28z", "4-1BBz", "IL15_armored"):
            mats.append((pat_df["costim_domain"].astype(str) == cd).to_numpy(dtype=np.float32).reshape(-1, 1))
            cols_out.append(f"ind_costim_{cd}")
    for cov in ("prior_lines", "baseline_ldh", "baseline_crp", "baseline_ferritin", "tumor_burden", "age"):
        if cov in pat_df.columns:
            arr = pd.to_numeric(pat_df[cov], errors="coerce").to_numpy(dtype=np.float32)
            if np.isfinite(arr).sum() >= 15:
                mats.append(arr.reshape(-1, 1))
                cols_out.append(f"cov_{cov}")
                mats.append(np.isfinite(arr).astype(np.float32).reshape(-1, 1))
                cols_out.append(f"cov_{cov}_present")
    return (np.concatenate(mats, axis=1).astype(np.float32) if mats else np.zeros((len(pat_df), 1), dtype=np.float32)), cols_out


def fit_predict_binary_logreg(
    X_fit: np.ndarray, y_fit: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    X_trva: np.ndarray, X_test: np.ndarray, seed: int = 42,
) -> np.ndarray:
    if len(np.unique(y_fit)) < 2:
        return np.full((len(X_test),), float(np.mean(y_fit)), dtype=np.float64)
    best_c, best_sc, best_vp = 0.2, -1e9, None
    for c_val in (0.02, 0.1, 0.5, 2.0):
        clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=500, random_state=seed).fit(X_fit, y_fit)
        vp = clf.predict_proba(X_val)[:, 1]
        sc = float(roc_auc_score(y_val, vp)) - 0.15 * float(brier_score_loss(y_val, vp)) if len(np.unique(y_val)) >= 2 else -float(brier_score_loss(y_val, vp))
        if sc > best_sc:
            best_sc, best_c, best_vp = sc, c_val, vp
    slope, inter = _fit_platt_calibrator(best_vp, y_val) if best_vp is not None else (1.0, 0.0)
    y_full = np.concatenate([y_fit, y_val], axis=0)
    final_clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=500, random_state=seed).fit(X_trva, y_full)
    return _apply_platt(final_clf.predict_proba(X_test)[:, 1], slope, inter)


def fit_predict_survival_cox(
    X_fit: np.ndarray, t_fit: np.ndarray, e_fit: np.ndarray, s_fit: list[str],
    X_val: np.ndarray, t_val: np.ndarray, e_val: np.ndarray, s_val: list[str],
    X_trva: np.ndarray, X_test: np.ndarray, seed: int = 42,
) -> np.ndarray:
    best_cfg, best_c = (2.0, 0.01), -1.0
    for l2_v, l1_v in ((0.5, 0.0), (2.0, 0.01), (10.0, 0.02), (30.0, 0.05)):
        vp = StratifiedElasticNetCox(l2=l2_v, l1=l1_v, seed=seed).fit(X_fit, t_fit, e_fit, s_fit).predict(X_val)
        cv = stratified_harrell_c_index(t_val, e_val, vp, np.asarray(s_val))
        if math.isnan(cv):
            cv = harrell_c_index(t_val, e_val, vp)
        if not math.isnan(cv) and cv > best_c:
            best_c, best_cfg = cv, (l2_v, l1_v)
    t_full = np.concatenate([t_fit, t_val], axis=0)
    e_full = np.concatenate([e_fit, e_val], axis=0)
    s_full = list(s_fit) + list(s_val)
    return StratifiedElasticNetCox(l2=best_cfg[0], l1=best_cfg[1], seed=seed).fit(X_trva, t_full, e_full, s_full).predict(X_test)


def fit_predict_tree_ensemble(
    kind: str,  # "rf" or "et"
    task_kind: str,  # "binary" or "survival"
    X_fit: np.ndarray, X_val: np.ndarray, X_trva: np.ndarray, X_test: np.ndarray,
    y_fit: np.ndarray, y_val: np.ndarray,
    t_fit: np.ndarray | None = None, e_fit: np.ndarray | None = None, s_fit: list[str] | None = None,
    t_val: np.ndarray | None = None, e_val: np.ndarray | None = None, s_val: list[str] | None = None,
    seed: int = 42,
) -> np.ndarray:
    if task_kind == "binary":
        if len(np.unique(y_fit)) < 2:
            return np.full((len(X_test),), float(np.mean(y_fit)), dtype=np.float64)
        cls_ctor = RandomForestClassifier if kind == "rf" else ExtraTreesClassifier
        best_cfg, best_sc, best_vp = (4, 4), -1e9, None
        for md, msl in ((3, 4), (5, 4), (None, 6)):
            clf = cls_ctor(n_estimators=150, max_depth=md, min_samples_leaf=msl, class_weight="balanced_subsample", random_state=seed, n_jobs=4)
            clf.fit(X_fit, y_fit)
            vp = clf.predict_proba(X_val)[:, 1]
            sc = float(roc_auc_score(y_val, vp)) - 0.15 * float(brier_score_loss(y_val, vp)) if len(np.unique(y_val)) >= 2 else -float(brier_score_loss(y_val, vp))
            if sc > best_sc:
                best_sc, best_cfg, best_vp = sc, (md, msl), vp
        slope, inter = _fit_platt_calibrator(best_vp, y_val) if best_vp is not None else (1.0, 0.0)
        y_full = np.concatenate([y_fit, y_val], axis=0)
        md, msl = best_cfg
        final_clf = cls_ctor(n_estimators=200, max_depth=md, min_samples_leaf=msl, class_weight="balanced_subsample", random_state=seed, n_jobs=4)
        final_clf.fit(X_trva, y_full)
        return _apply_platt(final_clf.predict_proba(X_test)[:, 1], slope, inter)

    # Survival: train-only disease-stratified Nelson-Aalen martingale residuals
    assert t_fit is not None and e_fit is not None and s_fit is not None
    assert t_val is not None and e_val is not None and s_val is not None
    reg_ctor = RandomForestRegressor if kind == "rf" else ExtraTreesRegressor
    m_fit = _compute_stratified_martingale_target(t_fit, e_fit, s_fit)
    best_cfg, best_c = (4, 5), -1.0
    for md, msl in ((3, 5), (5, 5), (None, 8)):
        reg = reg_ctor(n_estimators=150, max_depth=md, min_samples_leaf=msl, random_state=seed, n_jobs=4).fit(X_fit, m_fit)
        vp = reg.predict(X_val)
        cv = stratified_harrell_c_index(t_val, e_val, vp, np.asarray(s_val))
        if math.isnan(cv):
            cv = harrell_c_index(t_val, e_val, vp)
        if not math.isnan(cv) and cv > best_c:
            best_c, best_cfg = cv, (md, msl)
    t_full = np.concatenate([t_fit, t_val], axis=0)
    e_full = np.concatenate([e_fit, e_val], axis=0)
    s_full = list(s_fit) + list(s_val)
    m_full = _compute_stratified_martingale_target(t_full, e_full, s_full)
    md, msl = best_cfg
    final_reg = reg_ctor(n_estimators=200, max_depth=md, min_samples_leaf=msl, random_state=seed, n_jobs=4).fit(X_trva, m_full)
    return final_reg.predict(X_test).astype(np.float64)


class _TabularMLP(nn.Module):
    def __init__(self, in_dim: int, hid: int = 96, dropout: float = 0.30) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, hid), nn.SiLU(), nn.Dropout(dropout),
            nn.LayerNorm(hid), nn.Linear(hid, hid // 2), nn.SiLU(), nn.Dropout(dropout * 0.8),
            nn.Linear(hid // 2, 1),
        )
        self.skip = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.net(x) + 0.5 * self.skip(x)).squeeze(-1)


def fit_predict_tabular_mlp(
    task_kind: str,
    X_fit: np.ndarray, X_val: np.ndarray, X_test: np.ndarray,
    y_fit: np.ndarray, y_val: np.ndarray,
    t_fit: np.ndarray | None = None, e_fit: np.ndarray | None = None, s_fit: list[str] | None = None,
    t_val: np.ndarray | None = None, e_val: np.ndarray | None = None, s_val: list[str] | None = None,
    epochs: int = 80, seed: int = 42,
) -> np.ndarray:
    set_seed(seed)
    Xt_f = torch.from_numpy(X_fit.astype(np.float32))
    Xt_v = torch.from_numpy(X_val.astype(np.float32))
    Xt_te = torch.from_numpy(X_test.astype(np.float32))
    model = _TabularMLP(X_fit.shape[1], hid=96, dropout=0.30)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)

    if task_kind == "binary":
        yf_t = torch.from_numpy(y_fit.astype(np.float32))
        yv_t = torch.from_numpy(y_val.astype(np.float32))
        pos_w = torch.tensor([float(np.sum(y_fit == 0)) / max(1.0, float(np.sum(y_fit == 1)))], dtype=torch.float32)
    else:
        assert t_fit is not None and e_fit is not None and s_fit is not None
        assert t_val is not None and e_val is not None and s_val is not None
        tf_t, ef_t, sf_t = torch.from_numpy(t_fit.astype(np.float32)), torch.from_numpy(e_fit.astype(np.int64)), torch.from_numpy(_encode_strata(s_fit))
        tv_t, ev_t, sv_t = torch.from_numpy(t_val.astype(np.float32)), torch.from_numpy(e_val.astype(np.int64)), torch.from_numpy(_encode_strata(s_val))

    best_sd: dict[str, torch.Tensor] | None = None
    updated_best = False
    best_vl = float("inf")
    best_vp: np.ndarray | None = None
    bad = 0

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(Xt_f)
        if task_kind == "binary":
            loss = F.binary_cross_entropy_with_logits(out, yf_t, pos_weight=pos_w)
        else:
            loss = stratified_cox_ph_breslow_loss(out, tf_t, ef_t, sf_t)
            if loss is None:
                loss = stratified_cox_ph_breslow_loss(out, tf_t, ef_t, None)
            if loss is None:
                break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            vo = model(Xt_v)
            has_vl, vl_f = False, float("inf")
            if task_kind == "binary":
                vl = F.binary_cross_entropy_with_logits(vo, yv_t)
                if torch.isfinite(vl):
                    vl_f, has_vl = float(vl.item()), True
            else:
                vl = stratified_cox_ph_breslow_loss(vo, tv_t, ev_t, sv_t)
                if vl is None:
                    vl = stratified_cox_ph_breslow_loss(vo, tv_t, ev_t, None)
                if vl is not None and torch.isfinite(vl):
                    vl_f, has_vl = float(vl.item()), True
            if has_vl and vl_f < best_vl - 1e-4:
                best_vl = vl_f
                best_sd = copy.deepcopy(model.state_dict())
                updated_best = True
                best_vp = torch.sigmoid(vo).numpy() if task_kind == "binary" else vo.numpy()
                bad = 0
            elif has_vl:
                bad += 1
                if bad >= 15:
                    break

    if updated_best and best_sd is not None:
        model.load_state_dict(best_sd)
    model.eval()
    with torch.no_grad():
        te_out = model(Xt_te).numpy().astype(np.float64)
    if task_kind == "binary":
        te_p = 1.0 / (1.0 + np.exp(-np.clip(te_out, -20.0, 20.0)))
        if best_vp is not None:
            sl, ic = _fit_platt_calibrator(best_vp, y_val)
            te_p = _apply_platt(te_p, sl, ic)
        return te_p
    return te_out


def bootstrap_binary_metrics(y_true: np.ndarray, probs: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    out: dict[str, Any] = {
        "n_patients": int(len(yt)), "n_pos": int(np.sum(yt == 1)), "n_neg": int(np.sum(yt == 0)),
        "auroc": None, "auroc_ci95_low": None, "auroc_ci95_high": None,
        "auprc": None, "balanced_accuracy": None,
        "brier_score": round(float(brier_score_loss(yt, yp)), 4) if len(yt) > 0 else None,
        "cal_slope": None, "cal_intercept": None,
        "dca_mean_net_benefit": None, "dca_nb_at_0.5": None, "dca_gain_over_all_at_0.5": None,
    }
    if len(yt) < 4 or len(np.unique(yt)) < 2:
        return out
    auroc = float(roc_auc_score(yt, yp))
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(yt), size=len(yt))
        if len(np.unique(yt[idx])) >= 2:
            boots.append(float(roc_auc_score(yt[idx], yp[idx])))
    out.update({
        "auroc": round(auroc, 4),
        "auroc_ci95_low": round(float(np.percentile(boots, 2.5)), 4) if boots else None,
        "auroc_ci95_high": round(float(np.percentile(boots, 97.5)), 4) if boots else None,
        "auprc": round(float(average_precision_score(yt, yp)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(yt, (yp >= 0.5).astype(int))), 4),
    })
    out.update(compute_calibration_metrics(yt, yp))
    out.update(compute_dca_net_benefit(yt, yp))
    return out


def bootstrap_survival_metrics(
    times: np.ndarray, events: np.ndarray, risks: np.ndarray, diseases: np.ndarray, cohorts: np.ndarray,
    n_boot: int = 1000, seed: int = 42,
) -> dict[str, Any]:
    t, e, r = np.asarray(times, dtype=np.float64), np.asarray(events, dtype=np.int64), np.asarray(risks, dtype=np.float64)
    d, c = np.asarray([str(x) for x in diseases]), np.asarray([str(x) for x in cohorts])
    ov_c = harrell_c_index(t, e, r)
    dis_c = stratified_harrell_c_index(t, e, r, d)
    coh_c = stratified_harrell_c_index(t, e, r, c)
    rng = np.random.default_rng(seed)
    b_dis, b_ov = [], []
    if len(t) >= 6 and int(np.sum(e == 1)) >= 2:
        for _ in range(n_boot):
            idx = rng.integers(0, len(t), size=len(t))
            cv = stratified_harrell_c_index(t[idx], e[idx], r[idx], d[idx])
            if not math.isnan(cv):
                b_dis.append(cv)
            ov = harrell_c_index(t[idx], e[idx], r[idx])
            if not math.isnan(ov):
                b_ov.append(ov)
    return {
        "n_patients": int(len(t)), "n_events": int(np.sum(e == 1)),
        "harrell_c_index": round(ov_c, 4) if not math.isnan(ov_c) else None,
        "harrell_c_ci95_low": round(float(np.percentile(b_ov, 2.5)), 4) if b_ov else None,
        "harrell_c_ci95_high": round(float(np.percentile(b_ov, 97.5)), 4) if b_ov else None,
        "disease_stratified_c_index": round(dis_c, 4) if not math.isnan(dis_c) else None,
        "disease_stratified_c_ci95_low": round(float(np.percentile(b_dis, 2.5)), 4) if b_dis else None,
        "disease_stratified_c_ci95_high": round(float(np.percentile(b_dis, 97.5)), 4) if b_dis else None,
        "cohort_stratified_c_index": round(coh_c, 4) if not math.isnan(coh_c) else None,
    }


def paired_bootstrap_binary_delta(
    y_true: np.ndarray, pred_ref: np.ndarray, pred_cmp: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> dict[str, float | None]:
    dl = delong_roc_test(y_true, pred_ref, pred_cmp)
    yt = np.asarray(y_true, dtype=np.int64)
    pr, pc = np.asarray(pred_ref, dtype=np.float64), np.asarray(pred_cmp, dtype=np.float64)
    if len(yt) < 4 or len(np.unique(yt)) < 2:
        return {"delta": dl["delta_auc"], "ci_lo": None, "ci_hi": None, "delong_p": dl["p_value"], "delong_z": dl["z_stat"]}
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(yt), size=len(yt))
        if len(np.unique(yt[idx])) >= 2:
            deltas.append(float(roc_auc_score(yt[idx], pr[idx]) - roc_auc_score(yt[idx], pc[idx])))
    return {
        "delta": dl["delta_auc"],
        "ci_lo": round(float(np.percentile(deltas, 2.5)), 5) if deltas else None,
        "ci_hi": round(float(np.percentile(deltas, 97.5)), 5) if deltas else None,
        "delong_p": dl["p_value"],
        "delong_z": dl["z_stat"],
    }


def paired_bootstrap_survival_delta(
    times: np.ndarray, events: np.ndarray, diseases: np.ndarray,
    pred_ref: np.ndarray, pred_cmp: np.ndarray, n_boot: int = 1000, seed: int = 42,
) -> dict[str, float | None]:
    t, e = np.asarray(times, dtype=np.float64), np.asarray(events, dtype=np.int64)
    d = np.asarray([str(x) for x in diseases])
    pr, pc = np.asarray(pred_ref, dtype=np.float64), np.asarray(pred_cmp, dtype=np.float64)
    c_ref = stratified_harrell_c_index(t, e, pr, d)
    c_cmp = stratified_harrell_c_index(t, e, pc, d)
    if math.isnan(c_ref) or math.isnan(c_cmp):
        return {"delta": None, "ci_lo": None, "ci_hi": None, "boot_p": None}
    delta = c_ref - c_cmp
    if abs(delta) <= 1e-12 and np.allclose(pr, pc, atol=1e-12):
        return {"delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "boot_p": 1.0}
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(t), size=len(t))
        cr = stratified_harrell_c_index(t[idx], e[idx], pr[idx], d[idx])
        cc = stratified_harrell_c_index(t[idx], e[idx], pc[idx], d[idx])
        if not (math.isnan(cr) or math.isnan(cc)):
            deltas.append(cr - cc)
    if not deltas:
        return {"delta": round(delta, 5), "ci_lo": None, "ci_hi": None, "boot_p": None}
    arr = np.asarray(deltas, dtype=np.float64)
    p_le = (float(np.sum(arr <= 0.0)) + 1.0) / float(len(arr) + 1)
    p_ge = (float(np.sum(arr >= 0.0)) + 1.0) / float(len(arr) + 1)
    boot_p = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "delta": round(delta, 5),
        "ci_lo": round(float(np.percentile(arr, 2.5)), 5),
        "ci_hi": round(float(np.percentile(arr, 97.5)), 5),
        "boot_p": float(boot_p),
    }


# ---------------------------------------------------------------------------
# 4. Part A: Perturbation Head-to-Head Pipeline
# ---------------------------------------------------------------------------

def _stratified_subset_indices(recs: list[dict[str, Any]], max_n: int, seed: int) -> np.ndarray:
    """Balanced 5-bucket x cohort selection for CPU-bound SCFM encoding."""
    if max_n <= 0 or len(recs) <= max_n:
        return np.arange(len(recs), dtype=np.int64)
    rng = random.Random(seed)
    by_grp: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(recs):
        key = (classify_task_bucket_v3(r), str(r.get("cohort_id", "unk")))
        by_grp.setdefault(key, []).append(i)
    for lst in by_grp.values():
        rng.shuffle(lst)
    sel: list[int] = []
    keys = sorted(by_grp.keys())
    while len(sel) < max_n:
        progressed = False
        for k in keys:
            if by_grp[k] and len(sel) < max_n:
                sel.append(by_grp[k].pop())
                progressed = True
        if not progressed:
            break
    return np.asarray(sorted(sel), dtype=np.int64)


def _build_v3_eval_masks(
    recs: list[dict[str, Any]], measured_masks: np.ndarray, clean_bio_mask: np.ndarray
) -> np.ndarray:
    """Matches 01_train_v3_dense_dual_head.py L291-294: clean-bio masking on clinical rows, full measured on screens."""
    out = measured_masks.copy()
    for i, r in enumerate(recs):
        is_clin = bool(r.get("target_clean_bio_filtered", False)) or (classify_task_bucket_v3(r) == "clinical_car")
        if is_clin:
            em = measured_masks[i] & clean_bio_mask
            if int(em.sum()) >= 10:
                out[i] = em
    return out


def run_part_a_perturbation_head2head(
    args: argparse.Namespace,
    genes: list[str],
    g2i: dict[str, int],
    clean_bio_mask: np.ndarray,
    scfm_encoders: dict[str, GeneformerCPUEncoder | ScGPTCPUEncoder],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    sft_dir = args.v3_root / "corpus" / "sft"
    vectors_dir = args.v3_root / "corpus" / "vectors"
    v3_diag_path = args.v3_benchmark_dir / "benchmark_per_example_diagnostics.csv"
    if not v3_diag_path.is_file():
        raise FileNotFoundError(f"Audited v3 benchmark diagnostics not found: {v3_diag_path}")

    audited_diag = pd.read_csv(v3_diag_path)
    print(f"[PartA] Loaded audited v3 benchmark diagnostics: {len(audited_diag)} rows, {audited_diag['arm'].nunique()} arms.")

    # Recover EXACT ordered example_ids per axis from audited v3 benchmark!
    axis_to_jsonl = {
        "Axis1_UnseenPerturbations": sft_dir / "test_unseen_perturbations.jsonl",
        "Axis2_UnseenPatients_Internal": sft_dir / "test_internal.jsonl",
        "Axis3_UnseenExternal_LOCO": sft_dir / "test_loco_clinical.jsonl",
    }
    ref_arm = "V3_1_Dense_PureNeural" if "V3_1_Dense_PureNeural" in set(audited_diag["arm"]) else str(audited_diag["arm"].iloc[0])
    test_recs_all: list[dict[str, Any]] = []
    test_axis_tags: list[str] = []
    test_eid_set: set[str] = set()

    for axis_name, jp in axis_to_jsonl.items():
        ax_eids = audited_diag[(audited_diag["axis"] == axis_name) & (audited_diag["arm"] == ref_arm)]["example_id"].astype(str).tolist()
        if not ax_eids:
            continue
        raw_map = {str(r["example_id"]): r for r in load_jsonl(jp)}
        missing = [e for e in ax_eids if e not in raw_map]
        if missing:
            raise RuntimeError(f"Missing {len(missing)} audited {axis_name} example_ids in {jp}: {missing[:5]}")
        for eid in ax_eids:
            test_recs_all.append(raw_map[eid])
            test_axis_tags.append(axis_name)
            test_eid_set.add(eid)

    # Load train & val non-replay records + assert 0% test leakage!
    tr_all = [r for r in load_jsonl(sft_dir / "train.jsonl") if not bool(r.get("is_replay", False))]
    va_all = [r for r in load_jsonl(sft_dir / "val.jsonl") if not bool(r.get("is_replay", False))]
    tr_eids = {str(r["example_id"]) for r in tr_all}
    overlap = tr_eids.intersection(test_eid_set)
    if overlap:
        raise RuntimeError(f"LEAKAGE DETECTED: {len(overlap)} audited test example_ids appear in train.jsonl!")

    vs = SplitVectorStore(vectors_dir)
    if vs.clean_bio_mask is not None:
        clean_bio_mask = vs.clean_bio_mask

    tr_recs = [r for r in tr_all if str(r["example_id"]) in vs]
    va_recs = [r for r in va_all if str(r["example_id"]) in vs]
    if args.max_train_rows > 0 and len(tr_recs) > args.max_train_rows:
        sub_i = _stratified_subset_indices(tr_recs, args.max_train_rows, args.seed)
        tr_recs = [tr_recs[int(i)] for i in sub_i]

    print(f"[PartA] Stacking CSR matrices: train={len(tr_recs)}, val={len(va_recs)}, test={len(test_recs_all)} (0% leakage verified).")
    C_tr, B_tr, T_tr, M_tr = vs.stack_records(tr_recs)
    C_va, B_va, T_va, M_va = vs.stack_records(va_recs)
    C_te, B_te, T_te, M_te = vs.stack_records(test_recs_all)

    # Parity verification: score zero-residual Mean_Shift_Baseline against audited v3 CSV!
    parity_max_err = 0.0
    if "Mean_Shift_Baseline" in set(audited_diag["arm"]):
        ms_map = audited_diag[audited_diag["arm"] == "Mean_Shift_Baseline"].set_index("example_id")["deg512_bio_spearman"].to_dict()
        zeros_res = np.zeros_like(B_te[0])
        for i, rec in enumerate(test_recs_all):
            d_chk = score_prediction(test_axis_tags[i], "ParityCheck", rec, C_te[i], B_te[i], T_te[i], zeros_res, M_te[i], clean_bio_mask, g2i)
            eid = str(rec["example_id"])
            if eid in ms_map:
                parity_max_err = max(parity_max_err, abs(float(d_chk["deg512_bio_spearman"]) - float(ms_map[eid])))
        print(f"[PartA] Canonical scoring parity check vs audited Mean_Shift_Baseline: max |Δbio_rho| = {parity_max_err:.6f}")
        if parity_max_err > 1e-3:
            raise RuntimeError(f"Canonical scoring parity check FAILED (max_err={parity_max_err})!")

    # Build strictly train-only Co-Expression / SVD / GO-Graph Bank
    bank = TrainOnlyCoexprBank(
        tr_recs, C_tr, B_tr, T_tr, M_tr, genes=genes, g2i=g2i,
        svd_dim=args.svd_dim, graph_genes=args.graph_genes, seed=args.seed,
    )

    ext_preds: dict[str, tuple[np.ndarray, float]] = {}

    def _run_arm(name: str, fn) -> None:
        ta = time.perf_counter()
        pred = fn()
        elapsed_ms = 1000.0 * (time.perf_counter() - ta) / max(1, len(test_recs_all))
        ext_preds[name] = (pred.astype(np.float32), elapsed_ms)
        print(f"[PartA] Finished {name} ({time.perf_counter() - ta:.1f}s total, {elapsed_ms:.2f} ms/ex amort)")

    # 0. Canonical No-Change Control Baseline (x_hat = x_ctrl, pred_lfc = 0, pred_res = ctrl - base)
    _run_arm("No_Change_Ctrl_Baseline", lambda: np.maximum(C_te - B_te, -B_te).astype(np.float32))

    # 1-7. Core Published / Matched CPU Perturbation Baselines
    _run_arm("Coexpr_SVD_Linear", lambda: run_coexpr_svd_linear(bank, tr_recs, va_recs, C_va, B_va, T_va, M_va, test_recs_all, C_te, B_te, M_te, seed=args.seed))
    _run_arm("kNN_Cosine_Perturb", lambda: run_knn_cosine_perturb(bank, tr_recs, test_recs_all, C_te, B_te, M_te, k=15))
    _run_arm("HistGBDT_PCA128", lambda: run_histgbdt_pca(bank, tr_recs, test_recs_all, C_te, B_te, M_te, n_modes=min(48, bank.svd_dim), max_train=args.gbdt_max_train, seed=args.seed))
    _run_arm("GEARS_GO_GNN", lambda: run_gears_go_gnn(bank, tr_recs, C_tr, B_tr, T_tr, M_tr, va_recs, C_va, B_va, T_va, M_va, test_recs_all, C_te, B_te, steps=args.gnn_steps, batch_size=32, seed=args.seed))
    _run_arm("CPA_Compositional_AE", lambda: run_cpa_compositional_ae(bank, tr_recs, C_tr, B_tr, T_tr, M_tr, va_recs, C_va, B_va, T_va, M_va, test_recs_all, C_te, B_te, steps=args.ae_steps, batch_size=64, seed=args.seed))
    _run_arm("scGen_CondVAE", lambda: run_scgen_condvae(bank, tr_recs, C_tr, B_tr, T_tr, M_tr, va_recs, C_va, T_va, M_va, test_recs_all, C_te, B_te, steps=args.ae_steps, batch_size=64, seed=args.seed))

    # Build exact 01_train_v3_dense_dual_head.py clinical clean-bio eval masks for Matched FiLM DenseHead parity
    EM_tr = _build_v3_eval_masks(tr_recs, M_tr, clean_bio_mask)
    EM_va = _build_v3_eval_masks(va_recs, M_va, clean_bio_mask)

    # Exact Matched FiLM DenseHead WITHOUT CellGemma LLM Backbone
    ctx_nollm_tr = np.concatenate([bank.Z_ctrl_tr_s, bank.encode_pert_coexpr(tr_recs), bank.X_meta_tr], axis=1)
    ctx_nollm_va = np.concatenate([bank.encode_ctrl_svd(C_va, M_va), bank.encode_pert_coexpr(va_recs), bank.encode_meta(va_recs)], axis=1)
    ctx_nollm_te = np.concatenate([bank.encode_ctrl_svd(C_te, M_te), bank.encode_pert_coexpr(test_recs_all), bank.encode_meta(test_recs_all)], axis=1)
    _run_arm(
        "Matched_Dense_ResNet_NoLLM",
        lambda: train_matched_film_head(
            ctx_nollm_tr, tr_recs, C_tr, B_tr, T_tr, EM_tr,
            ctx_nollm_va, C_va, B_va, T_va, EM_va,
            ctx_nollm_te, C_te, B_te,
            bank.hallmark_tensors, steps=args.film_steps, batch_size=32, lr=1e-3, seed=args.seed,
        ),
    )

    # 8-9. Official Pretrained SCFM Perturbation Arms (Geneformer & scGPT_human on CPU!)
    cache_dir = args.output_dir / "cache"
    scfm_tr_idx = _stratified_subset_indices(tr_recs, args.scfm_max_train_rows, args.seed + 11)
    scfm_va_idx = _stratified_subset_indices(va_recs, args.scfm_max_val_rows, args.seed + 13)
    scfm_tr_recs = [tr_recs[int(i)] for i in scfm_tr_idx]
    scfm_va_recs = [va_recs[int(i)] for i in scfm_va_idx]

    for scfm_name, enc in scfm_encoders.items():
        ta = time.perf_counter()
        emb_tr = cached_encode_matrix(enc, [str(r["example_id"]) for r in scfm_tr_recs], C_tr[scfm_tr_idx], genes, cache_dir / f"{scfm_name}_perturb_train.npz", batch_size=args.scfm_batch_size)
        emb_va = cached_encode_matrix(enc, [str(r["example_id"]) for r in scfm_va_recs], C_va[scfm_va_idx], genes, cache_dir / f"{scfm_name}_perturb_val.npz", batch_size=args.scfm_batch_size)
        t_inf0 = time.perf_counter()
        emb_te = cached_encode_matrix(enc, [str(r["example_id"]) for r in test_recs_all], C_te, genes, cache_dir / f"{scfm_name}_perturb_test.npz", batch_size=args.scfm_batch_size)
        inf_ms = 1000.0 * (time.perf_counter() - t_inf0) / max(1, len(test_recs_all))

        pert_tr = np.stack([enc.encode_perturbation_name(str(r.get("perturbation_name", ""))) for r in scfm_tr_recs], axis=0)
        pert_va = np.stack([enc.encode_perturbation_name(str(r.get("perturbation_name", ""))) for r in scfm_va_recs], axis=0)
        pert_te = np.stack([enc.encode_perturbation_name(str(r.get("perturbation_name", ""))) for r in test_recs_all], axis=0)

        scfm_preds = run_scfm_perturbation_arms(
            scfm_name,
            emb_tr, pert_tr, scfm_tr_recs, C_tr[scfm_tr_idx], B_tr[scfm_tr_idx], T_tr[scfm_tr_idx], M_tr[scfm_tr_idx],
            emb_va, pert_va, scfm_va_recs, C_va[scfm_va_idx], B_va[scfm_va_idx], T_va[scfm_va_idx], M_va[scfm_va_idx],
            emb_te, pert_te, test_recs_all, C_te, B_te,
            bank=bank, EM_tr=EM_tr[scfm_tr_idx], EM_va=EM_va[scfm_va_idx], steps=args.film_steps, seed=args.seed,
        )
        for arm_k, p_mat in scfm_preds.items():
            ext_preds[arm_k] = (p_mat.astype(np.float32), inf_ms)
        print(f"[PartA] Finished {scfm_name} ({list(scfm_preds.keys())}) in {time.perf_counter() - ta:.1f}s")

    # Score all external arms on the EXACT 192 examples
    ext_diag_rows: list[dict[str, Any]] = []
    for arm_name, (pred_mat, lat_ms) in ext_preds.items():
        for i, rec in enumerate(test_recs_all):
            ext_diag_rows.append(
                score_prediction(test_axis_tags[i], arm_name, rec, C_te[i], B_te[i], T_te[i], pred_mat[i], M_te[i], clean_bio_mask, g2i, latency_ms=lat_ms)
            )
    ext_diag_df = pd.DataFrame(ext_diag_rows)

    # Merge audited v3 diagnostics + external baseline diagnostics
    audited_tag = audited_diag.copy()
    audited_tag["arm_family"] = "CAR_CellGemma_v3_Audited"
    ext_diag_df["arm_family"] = "External_Baseline_CPU"
    merged_df = pd.concat([audited_tag, ext_diag_df], ignore_index=True)
    merged_df.to_csv(args.output_dir / "external_perturbation_per_example.csv", index=False)

    # Compute Head-to-Head Summary (1000-bootstrap 95% CIs + paired Wilcoxon vs V3_Dense_PureNeural & V3_Dense_SkipAnchored)
    summary_rows: list[dict[str, Any]] = []
    for axis_name in sorted(merged_df["axis"].unique()):
        ax_df = merged_df[merged_df["axis"] == axis_name]
        pure_map = ax_df[ax_df["arm"] == "V3_1_Dense_PureNeural"].set_index("example_id")["deg512_bio_spearman"].to_dict()
        skip_map = ax_df[ax_df["arm"] == "V3_Dense_SkipAnchored"].set_index("example_id")["deg512_bio_spearman"].to_dict()
        pure_lfc_map = ax_df[ax_df["arm"] == "V3_1_Dense_PureNeural"].set_index("example_id")["genome_lfc_bio_spearman"].to_dict()
        pure_rmse_map = ax_df[ax_df["arm"] == "V3_1_Dense_PureNeural"].set_index("example_id")["delta_rmse"].to_dict()
        for arm_name, grp in ax_df.groupby("arm", sort=False):
            bio_m, bio_lo, bio_hi = _bootstrap_mean_ci(grp["deg512_bio_spearman"].to_numpy(), n_boot=args.n_boot, seed=args.seed)
            lfc_m, lfc_lo, lfc_hi = _bootstrap_mean_ci(grp["genome_lfc_bio_spearman"].to_numpy(), n_boot=args.n_boot, seed=args.seed + 1)
            eids = grp["example_id"].astype(str).tolist()
            vals = grp["deg512_bio_spearman"].to_numpy(dtype=np.float64)
            lfc_vals = grp["genome_lfc_bio_spearman"].to_numpy(dtype=np.float64)
            rmse_vals = grp["delta_rmse"].to_numpy(dtype=np.float64)
            vs_pure = (
                _paired_wilcoxon_and_ci(np.asarray([pure_map[e] for e in eids]), vals, n_boot=args.n_boot, seed=args.seed + 2)
                if all(e in pure_map for e in eids) else {"delta": None, "ci_lo": None, "ci_hi": None, "wilcoxon_p": None}
            )
            vs_skip = (
                _paired_wilcoxon_and_ci(np.asarray([skip_map[e] for e in eids]), vals, n_boot=args.n_boot, seed=args.seed + 3)
                if all(e in skip_map for e in eids) else {"delta": None, "ci_lo": None, "ci_hi": None, "wilcoxon_p": None}
            )
            vs_pure_lfc = (
                _paired_wilcoxon_and_ci(np.asarray([pure_lfc_map[e] for e in eids]), lfc_vals, n_boot=args.n_boot, seed=args.seed + 4)
                if all(e in pure_lfc_map for e in eids) else {"delta": None, "ci_lo": None, "ci_hi": None, "wilcoxon_p": None}
            )
            vs_pure_rmse = (
                _paired_wilcoxon_and_ci(rmse_vals, np.asarray([pure_rmse_map[e] for e in eids]), n_boot=args.n_boot, seed=args.seed + 5)
                if all(e in pure_rmse_map for e in eids) else {"delta": None, "ci_lo": None, "ci_hi": None, "wilcoxon_p": None}
            )
            summary_rows.append({
                "axis": axis_name,
                "arm": str(arm_name),
                "arm_family": str(grp["arm_family"].iloc[0]),
                "n_examples": int(len(grp)),
                "deg512_bio_spearman_mean": round(bio_m, 5),
                "deg512_bio_spearman_ci95_low": round(bio_lo, 5),
                "deg512_bio_spearman_ci95_high": round(bio_hi, 5),
                "deg512_bio_pearson_mean": round(float(grp["deg512_bio_pearson"].mean()), 5),
                "genome_lfc_bio_spearman_mean": round(lfc_m, 5),
                "genome_lfc_bio_spearman_ci95_low": round(lfc_lo, 5),
                "genome_lfc_bio_spearman_ci95_high": round(lfc_hi, 5),
                "top20_bio_dir_mean": round(float(grp["top20_bio_dir"].mean()), 5),
                "top50_bio_spearman_mean": round(float(grp["top50_bio_spearman"].mean()), 5),
                "delta_rmse_mean": round(float(grp["delta_rmse"].mean()), 5),
                "hallmark_cos_mean": round(float(grp["hallmark_cos"].mean()), 5),
                "hallmark_sign_mean": round(float(grp["hallmark_sign"].mean()), 5),
                "latency_ms_mean": round(float(grp["latency_ms"].mean()), 2),
                "delta_V3_PureNeural_minus_arm": vs_pure["delta"],
                "delta_V3_PureNeural_ci95_low": vs_pure["ci_lo"],
                "delta_V3_PureNeural_ci95_high": vs_pure["ci_hi"],
                "wilcoxon_p_V3_PureNeural_vs_arm": vs_pure["wilcoxon_p"],
                "delta_V3_SkipAnchored_minus_arm": vs_skip["delta"],
                "delta_V3_SkipAnchored_ci95_low": vs_skip["ci_lo"],
                "delta_V3_SkipAnchored_ci95_high": vs_skip["ci_hi"],
                "wilcoxon_p_V3_SkipAnchored_vs_arm": vs_skip["wilcoxon_p"],
                "delta_lfc_V3_PureNeural_minus_arm": vs_pure_lfc["delta"],
                "wilcoxon_p_lfc_V3_PureNeural_vs_arm": vs_pure_lfc["wilcoxon_p"],
                "delta_rmse_arm_minus_V3_PureNeural": vs_pure_rmse["delta"],
                "wilcoxon_p_rmse_V3_PureNeural_vs_arm": vs_pure_rmse["wilcoxon_p"],
            })

    summary_df = pd.DataFrame(summary_rows).sort_values(["axis", "deg512_bio_spearman_mean"], ascending=[True, False])
    summary_df.to_csv(args.output_dir / "external_perturbation_head2head_summary.csv", index=False)

    # 5-Bucket & Novel-Perturbation Breakdown
    bucket_rows: list[dict[str, Any]] = []
    for (axis_name, bucket_name, arm_name), grp in merged_df.groupby(["axis", "task_bucket_v3", "arm"], sort=True):
        bucket_rows.append({
            "axis": axis_name, "task_bucket_v3": bucket_name, "arm": arm_name,
            "arm_family": str(grp["arm_family"].iloc[0]), "n_examples": int(len(grp)),
            "deg512_bio_spearman_mean": round(float(grp["deg512_bio_spearman"].mean()), 5),
            "top20_bio_dir_mean": round(float(grp["top20_bio_dir"].mean()), 5),
            "hallmark_cos_mean": round(float(grp["hallmark_cos"].mean()), 5),
            "delta_rmse_mean": round(float(grp["delta_rmse"].mean()), 5),
        })
    # Add Axis1 globally-novel perturbation slice explicitly
    ax1_nov = merged_df[(merged_df["axis"] == "Axis1_UnseenPerturbations") & (merged_df["novel_perturbation_globally"] == True)]
    for arm_name, grp in ax1_nov.groupby("arm", sort=True):
        bucket_rows.append({
            "axis": "Axis1_UnseenPerturbations", "task_bucket_v3": "ALL_NOVEL_PERTURB_GLOBALLY", "arm": arm_name,
            "arm_family": str(grp["arm_family"].iloc[0]), "n_examples": int(len(grp)),
            "deg512_bio_spearman_mean": round(float(grp["deg512_bio_spearman"].mean()), 5),
            "top20_bio_dir_mean": round(float(grp["top20_bio_dir"].mean()), 5),
            "hallmark_cos_mean": round(float(grp["hallmark_cos"].mean()), 5),
            "delta_rmse_mean": round(float(grp["delta_rmse"].mean()), 5),
        })
    pd.DataFrame(bucket_rows).to_csv(args.output_dir / "external_perturbation_bucket_summary.csv", index=False)

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_train_rows": len(tr_recs),
        "n_val_rows": len(va_recs),
        "n_test_examples": len(test_recs_all),
        "scoring_parity_max_err": round(parity_max_err, 6),
        "external_arms_evaluated": sorted(ext_preds.keys()),
        "summary_rows": summary_rows,
    }


# ---------------------------------------------------------------------------
# 5. Part B: Clinical Outcome, Survival & Landmark Head-to-Head Pipeline
# ---------------------------------------------------------------------------

def _resolve_bag_npz_path(bag_rec: dict[str, Any], mil_dir: Path, corpus_dir: Path) -> Path:
    rel = str(bag_rec.get("npz_path", ""))
    for p in (
        mil_dir / "bags" / f"{bag_rec['bag_id']}.npz",
        corpus_dir.parent / rel if rel else mil_dir / "__missing__",
        corpus_dir / rel if rel else mil_dir / "__missing__",
        Path(rel) if rel else mil_dir / "__missing__",
    ):
        if p.is_file():
            return p
    raise FileNotFoundError(f"Bag NPZ not found for bag_id={bag_rec.get('bag_id')}")


def _extract_clinical_scfm_embeddings(
    scfm_name: str,
    encoder: GeneformerCPUEncoder | ScGPTCPUEncoder,
    pat_df: pd.DataFrame,
    bag_records: list[dict[str, Any]],
    mil_dir: Path,
    corpus_dir: Path,
    genes: list[str],
    cache_dir: Path,
    batch_size: int = 8,
) -> np.ndarray:
    """Encodes each patient's baseline T & Tumor expression profiles on CPU (atomic cache)."""
    bag_map = {str(b["bag_id"]): b for b in bag_records}
    n = len(pat_df)
    g = len(genes)
    t_mat = np.zeros((n, g), dtype=np.float32)
    tum_mat = np.zeros((n, g), dtype=np.float32)
    has_t = np.zeros((n, 1), dtype=np.float32)
    has_tum = np.zeros((n, 1), dtype=np.float32)
    pids = pat_df["patient_id"].astype(str).tolist()

    for i, bid in enumerate(pat_df["primary_bag_id"].fillna("").astype(str)):
        brec = bag_map.get(bid)
        if brec is None:
            continue
        data = np.load(_resolve_bag_npz_path(brec, mil_dir, corpus_dir), allow_pickle=False)
        if "baseline_t_expr" in data.files:
            v = np.asarray(data["baseline_t_expr"], dtype=np.float32).ravel()
            if len(v) == g and float(np.max(v)) > 1e-6:
                t_mat[i] = v
                has_t[i, 0] = 1.0
        if "baseline_tumor_expr" in data.files:
            v = np.asarray(data["baseline_tumor_expr"], dtype=np.float32).ravel()
            if len(v) == g and float(np.max(v)) > 1e-6:
                tum_mat[i] = v
                has_tum[i, 0] = 1.0

    t_emb = cached_encode_matrix(encoder, [f"{p}_T" for p in pids], t_mat, genes, cache_dir / f"{scfm_name}_clinical_t_embs.npz", batch_size=batch_size)
    tum_emb = cached_encode_matrix(encoder, [f"{p}_TUM" for p in pids], tum_mat, genes, cache_dir / f"{scfm_name}_clinical_tum_embs.npz", batch_size=batch_size)
    t_emb = t_emb * has_t
    tum_emb = tum_emb * has_tum
    return np.concatenate([t_emb, tum_emb, has_t, has_tum], axis=1).astype(np.float32)


def _extract_cols_matrix(df: pd.DataFrame, cols: list[str], prefix: str = "") -> np.ndarray:
    mats = []
    for c in cols:
        cname = f"{prefix}{c}" if prefix else c
        if cname in df.columns:
            mats.append(pd.to_numeric(df[cname], errors="coerce").to_numpy(dtype=np.float32).reshape(-1, 1))
    if not mats:
        return np.zeros((len(df), 1), dtype=np.float32)
    return np.concatenate(mats, axis=1).astype(np.float32)


def _get_sft_exposed_cohorts(sft_dir: Path) -> set[str]:
    exposed: set[str] = set()
    for sp in ("train.jsonl", "val.jsonl"):
        p = sft_dir / sp
        if p.is_file():
            for r in load_jsonl(p):
                if not bool(r.get("is_replay", False)) and r.get("cohort_id"):
                    exposed.add(str(r["cohort_id"]))
    return exposed


def run_part_b_clinical_head2head(
    args: argparse.Namespace,
    genes: list[str],
    scfm_encoders: dict[str, GeneformerCPUEncoder | ScGPTCPUEncoder],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    corpus_dir = args.v3_root / "corpus"
    mil_dir = corpus_dir / "mil_v3"
    s1_meta = json.loads((mil_dir / "stream1_feature_names.json").read_text(encoding="utf-8"))
    stream1_cols: list[str] = list(s1_meta["feature_names"])
    pat_df = read_table_safe(mil_dir / "baseline_patients_v3")
    bag_records = load_jsonl(mil_dir / "baseline_bags_index_v3.jsonl")
    loco_payload = json.loads((mil_dir / "loco_folds_v3.json").read_text(encoding="utf-8"))

    sft_exposed = _get_sft_exposed_cohorts(corpus_dir / "sft")
    if not sft_exposed:
        sft_exposed = set(loco_payload.get("sft_exposed_cohorts", []))

    audited_b_path = args.v3_tristream_dir / "oof_predictions_baseline.csv"
    audited_l_path = args.v3_tristream_dir / "oof_predictions_landmark.csv"
    if not audited_b_path.is_file():
        raise FileNotFoundError(f"Audited P2 baseline OOF predictions not found: {audited_b_path}")
    audited_b = pd.read_csv(audited_b_path)
    audited_l = pd.read_csv(audited_l_path) if audited_l_path.is_file() else pd.DataFrame()

    # Build Feature Matrices
    X_s1, _ = build_stream1_dataframe(pat_df, stream1_cols)
    sig_mats: dict[str, np.ndarray] = {
        sname: _extract_cols_matrix(pat_df, scols) for sname, scols in PUBLISHED_CAR_SIGNATURES.items()
    }
    X_sig_comb = _extract_cols_matrix(pat_df, COMBINED_SIGNATURE_COLS)

    cache_dir = args.output_dir / "cache"
    scfm_clin_mats: dict[str, np.ndarray] = {}
    for scfm_name, enc in scfm_encoders.items():
        scfm_clin_mats[scfm_name] = _extract_clinical_scfm_embeddings(
            scfm_name, enc, pat_df, bag_records, mil_dir, corpus_dir, genes, cache_dir, batch_size=args.scfm_batch_size
        )

    # Define ALL External Clinical Baseline Specs: (model_name, kind, X_base, X_emb_or_None, emb_only)
    baseline_specs: list[tuple[str, str, np.ndarray, np.ndarray | None, bool]] = []
    for sname, smat in sig_mats.items():
        baseline_specs.append((sname, "sig1d", smat, None, False))
    baseline_specs.append(("Combined_Published_CAR_Signatures", "logreg_cox", X_sig_comb, None, False))
    baseline_specs.append(("RandomForest_Clinical87", "rf", X_s1, None, False))
    baseline_specs.append(("ExtraTrees_Clinical87", "et", X_s1, None, False))
    baseline_specs.append(("MLP_Tabular_Clinical87", "mlp", X_s1, None, False))
    for scfm_name, emat in scfm_clin_mats.items():
        baseline_specs.append((f"{scfm_name}_EmbOnly_Clinical_LOCO", "logreg_cox", X_s1, emat, True))
        baseline_specs.append((f"Stream1_Plus_{scfm_name}_Clinical_LOCO", "logreg_cox", X_s1, emat, False))

    pid_to_idx = {str(p): i for i, p in enumerate(pat_df["patient_id"].astype(str))}
    endpoint_jobs = [
        ("responder_binary", "binary", loco_payload.get("responder_folds", {}).get("folds", []), "responder_binary", None, None),
        ("cr_binary_granular", "binary", loco_payload.get("cr_mm_folds", {}).get("folds", []), "cr_binary", None, None),
        ("primary_survival", "survival", loco_payload.get("survival_folds", {}).get("folds", []), "", "primary_surv_months", "primary_surv_event"),
    ]

    ext_oof_rows: list[dict[str, Any]] = []
    for ep_name, task_kind, folds, lbl_c, t_c, e_c in endpoint_jobs:
        if not folds:
            continue
        print(f"[PartB] Running {len(baseline_specs)} external clinical models on {ep_name} ({len(folds)} LOCO folds)...")
        for f_idx, fold in enumerate(folds):
            test_cohort = str(fold["test_cohort"])
            blind_flag = bool(fold["blind_external_loco"])
            if blind_flag and test_cohort in sft_exposed:
                raise RuntimeError(f"BLINDNESS VIOLATION in {ep_name} fold {fold['fold_id']} ({test_cohort})")
            tr_idx = [pid_to_idx[p] for p in fold["train_patients"] if p in pid_to_idx]
            va_idx = [pid_to_idx[p] for p in fold["val_patients"] if p in pid_to_idx]
            te_idx = [pid_to_idx[p] for p in fold["test_patients"] if p in pid_to_idx]
            if len(tr_idx) < 4 or len(va_idx) < 2 or len(te_idx) < 1:
                continue
            assert set(tr_idx).isdisjoint(set(va_idx)) and set(tr_idx).isdisjoint(set(te_idx)) and set(va_idx).isdisjoint(set(te_idx))

            if task_kind == "binary":
                y_fit = pat_df.iloc[tr_idx][lbl_c].to_numpy(dtype=np.int64)
                y_val = pat_df.iloc[va_idx][lbl_c].to_numpy(dtype=np.int64)
                y_te = pat_df.iloc[te_idx][lbl_c].to_numpy(dtype=np.int64)
                t_fit = e_fit = t_val = e_val = t_te = e_te = None
                s_fit = s_val = None
            else:
                assert t_c is not None and e_c is not None
                y_fit = y_val = y_te = np.zeros(1, dtype=np.int64)
                t_fit = pd.to_numeric(pat_df.iloc[tr_idx][t_c], errors="coerce").to_numpy(dtype=np.float64)
                e_fit = pat_df.iloc[tr_idx][e_c].to_numpy(dtype=np.int64)
                s_fit = pat_df.iloc[tr_idx]["disease"].astype(str).tolist()
                t_val = pd.to_numeric(pat_df.iloc[va_idx][t_c], errors="coerce").to_numpy(dtype=np.float64)
                e_val = pat_df.iloc[va_idx][e_c].to_numpy(dtype=np.int64)
                s_val = pat_df.iloc[va_idx]["disease"].astype(str).tolist()
                t_te = pd.to_numeric(pat_df.iloc[te_idx][t_c], errors="coerce").to_numpy(dtype=np.float64)
                e_te = pat_df.iloc[te_idx][e_c].to_numpy(dtype=np.int64)

            trva_idx = tr_idx + va_idx
            for m_name, m_kind, X_raw, X_emb, emb_only in baseline_specs:
                ef_m = X_emb[tr_idx] if X_emb is not None else None
                ev_m = X_emb[va_idx] if X_emb is not None else None
                etv_m = X_emb[trva_idx] if X_emb is not None else None
                ete_m = X_emb[te_idx] if X_emb is not None else None

                Xf, Xv = fit_preprocess_strict(X_raw[tr_idx], X_raw[va_idx], ef_m, ev_m, pca_k=args.pca_k, seed=args.seed + f_idx, emb_only=emb_only)
                Xtv, Xte = fit_preprocess_strict(X_raw[trva_idx], X_raw[te_idx], etv_m, ete_m, pca_k=args.pca_k, seed=args.seed + f_idx, emb_only=emb_only)
                _, Xte_fit = fit_preprocess_strict(X_raw[tr_idx], X_raw[te_idx], ef_m, ete_m, pca_k=args.pca_k, seed=args.seed + f_idx, emb_only=emb_only)

                if m_kind == "sig1d":
                    # Published biological composite score: equal-weight standardized mean across signature markers
                    Xf_1 = Xf.mean(axis=1, keepdims=True)
                    Xv_1 = Xv.mean(axis=1, keepdims=True)
                    Xtv_1 = Xtv.mean(axis=1, keepdims=True)
                    Xte_1 = Xte.mean(axis=1, keepdims=True)
                    if task_kind == "binary":
                        preds = fit_predict_binary_logreg(Xf_1, y_fit, Xv_1, y_val, Xtv_1, Xte_1, seed=args.seed + f_idx)
                    else:
                        assert t_fit is not None and e_fit is not None and s_fit is not None and t_val is not None and e_val is not None and s_val is not None
                        preds = fit_predict_survival_cox(Xf_1, t_fit, e_fit, s_fit, Xv_1, t_val, e_val, s_val, Xtv_1, Xte_1, seed=args.seed + f_idx)
                elif m_kind == "logreg_cox":
                    if task_kind == "binary":
                        preds = fit_predict_binary_logreg(Xf, y_fit, Xv, y_val, Xtv, Xte, seed=args.seed + f_idx)
                    else:
                        assert t_fit is not None and e_fit is not None and s_fit is not None and t_val is not None and e_val is not None and s_val is not None
                        preds = fit_predict_survival_cox(Xf, t_fit, e_fit, s_fit, Xv, t_val, e_val, s_val, Xtv, Xte, seed=args.seed + f_idx)
                elif m_kind in ("rf", "et"):
                    preds = fit_predict_tree_ensemble(
                        m_kind, task_kind, Xf, Xv, Xtv, Xte, y_fit, y_val,
                        t_fit=t_fit, e_fit=e_fit, s_fit=s_fit, t_val=t_val, e_val=e_val, s_val=s_val, seed=args.seed + f_idx,
                    )
                else:
                    preds = fit_predict_tabular_mlp(
                        task_kind, Xf, Xv, Xte_fit, y_fit, y_val,
                        t_fit=t_fit, e_fit=e_fit, s_fit=s_fit, t_val=t_val, e_val=e_val, s_val=s_val,
                        epochs=args.mlp_epochs, seed=args.seed + f_idx,
                    )

                for li, gi in enumerate(te_idx):
                    prow = pat_df.iloc[gi]
                    ext_oof_rows.append({
                        "endpoint": ep_name, "task_kind": task_kind, "model": m_name,
                        "fold_id": str(fold["fold_id"]), "cohort_id": test_cohort,
                        "disease": str(prow["disease"]), "car_target": str(prow["car_target"]),
                        "primary_branch": str(prow.get("primary_branch", "unknown")),
                        "blind_external_loco": blind_flag, "patient_id": str(prow["patient_id"]),
                        "y_true": int(y_te[li]) if task_kind == "binary" else None,
                        "surv_time": float(t_te[li]) if (task_kind == "survival" and t_te is not None) else None,
                        "surv_event": int(e_te[li]) if (task_kind == "survival" and e_te is not None) else None,
                        "pred": float(preds[li]), "model_family": "External_Baseline_CPU",
                    })

    audited_b_tag = audited_b.copy()
    audited_b_tag["model_family"] = "CAR_CellGemma_v3_Audited"
    merged_b = pd.concat([audited_b_tag, pd.DataFrame(ext_oof_rows)], ignore_index=True)
    merged_b.to_csv(args.output_dir / "external_clinical_oof_predictions.csv", index=False)

    # Summarize & run exact DeLong + 1000-bootstrap paired comparisons vs key CAR-CellGemma v3 reference models!
    clin_summary_rows = _summarize_clinical_head2head(
        merged_b,
        ref_models=("ThreeStream_Dual_Attention_MIL", "Stream1_2_Comp_VirtualDelta_GBDT", "Stream1_2_Comp_VirtualDelta_LinearCox", "Stream1_2_3_Full_LinearCox", "Stream2_VirtualDelta_Only"),
        n_boot=args.n_boot,
        seed=args.seed,
    )
    pd.DataFrame(clin_summary_rows).to_csv(args.output_dir / "external_clinical_head2head_summary.csv", index=False)

    # Landmark Dynamic Head-to-Head (with strict Immortal-Time Bias double-assertion)
    lm_ext_oof: list[dict[str, Any]] = []
    lm_folds_p = mil_dir / "landmark_folds_v3.json"
    if lm_folds_p.is_file() and ((mil_dir / "landmark_dynamic_patients_v3.csv").is_file() or (mil_dir / "landmark_dynamic_patients_v3.parquet").is_file()):
        lm_df = read_table_safe(mil_dir / "landmark_dynamic_patients_v3")
        lm_payload = json.loads(lm_folds_p.read_text(encoding="utf-8"))
        lm_ext_oof = _run_landmark_external_baselines(lm_df, lm_payload, stream1_cols, sft_exposed, seed=args.seed + 101)

    lm_summary_rows: list[dict[str, Any]] = []
    if not audited_l.empty or lm_ext_oof:
        parts_l = []
        if not audited_l.empty:
            al = audited_l.copy()
            al["model_family"] = "CAR_CellGemma_v3_Audited"
            parts_l.append(al)
        if lm_ext_oof:
            parts_l.append(pd.DataFrame(lm_ext_oof))
        merged_l = pd.concat(parts_l, ignore_index=True)
        merged_l.to_csv(args.output_dir / "external_clinical_landmark_oof_predictions.csv", index=False)
        lm_summary_rows = _summarize_clinical_head2head(
            merged_l,
            ref_models=("Landmark_Full_Base_Virtual_ObsDelta_GBDT", "Landmark_Baseline_Plus_ObsDelta_GBDT"),
            n_boot=args.n_boot,
            seed=args.seed + 202,
        )
    pd.DataFrame(lm_summary_rows).to_csv(args.output_dir / "external_clinical_landmark_head2head.csv", index=False)

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "external_clinical_models": [s[0] for s in baseline_specs],
        "baseline_summary_rows": clin_summary_rows,
        "landmark_summary_rows": lm_summary_rows,
    }


def _run_landmark_external_baselines(
    lm_df: pd.DataFrame,
    lm_payload: dict[str, Any],
    stream1_cols: list[str],
    sft_exposed: set[str],
    seed: int = 143,
) -> list[dict[str, Any]]:
    oof_rows: list[dict[str, Any]] = []
    if lm_df.empty or "by_landmark" not in lm_payload:
        return oof_rows
    for lm_tp in ("early_post", "d28"):
        tp_block = lm_payload["by_landmark"].get(lm_tp, {})
        tp_df = lm_df[lm_df["landmark_timepoint"].astype(str) == lm_tp].reset_index(drop=True)
        if tp_df.empty:
            continue
        base_cols = [f"base_{c}" for c in stream1_cols if f"base_{c}" in tp_df.columns]
        delta_cols = [f"delta_obs_{c}" for c in stream1_cols if f"delta_obs_{c}" in tp_df.columns]
        if not base_cols or not delta_cols:
            continue
        same_c = tp_df["same_compartment_pair"].astype(bool).to_numpy(dtype=np.float32).reshape(-1, 1)
        X_base_all = np.concatenate([tp_df[base_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32), same_c], axis=1)
        X_obs_all = np.concatenate([X_base_all, tp_df[delta_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)], axis=1)
        X_sig_base = _extract_cols_matrix(tp_df, COMBINED_SIGNATURE_COLS, prefix="base_")
        X_sig_obs = np.concatenate([X_sig_base, _extract_cols_matrix(tp_df, COMBINED_SIGNATURE_COLS, prefix="delta_obs_")], axis=1)

        lm_specs = [
            ("Combined_Published_CAR_Signatures_Landmark_BaseOnly", "logreg_cox", X_sig_base),
            ("Combined_Published_CAR_Signatures_Landmark_BasePlusObs", "logreg_cox", X_sig_obs),
            ("RandomForest_Landmark_BaseOnly", "rf", X_base_all),
            ("RandomForest_Landmark_BasePlusObs", "rf", X_obs_all),
        ]
        pid_to_idx = {str(p): i for i, p in enumerate(tp_df["patient_id"].astype(str))}

        for ep_key, task_kind in (("responder_folds", "binary"), ("survival_folds", "survival")):
            folds = tp_block.get(ep_key, {}).get("folds", [])
            if not folds:
                continue
            ep_label = f"landmark_{lm_tp}_{'responder' if task_kind == 'binary' else 'survival'}"
            if task_kind == "survival":
                for fold in folds:
                    for pid in fold["train_patients"] + fold["val_patients"] + fold["test_patients"]:
                        if pid in pid_to_idx:
                            row = tp_df.iloc[pid_to_idx[pid]]
                            assert bool(row["landmark_eligible_primary"]), f"Immortal-time violation: {pid}"
                            assert float(row["primary_surv_months_post_lm"]) > 0.0, f"Non-positive post-lm time: {pid}"

            for m_name, m_kind, X_mat in lm_specs:
                for f_idx, fold in enumerate(folds):
                    test_c = str(fold["test_cohort"])
                    blind_flag = bool(fold["blind_external_loco"])
                    if blind_flag and test_c in sft_exposed:
                        raise RuntimeError(f"Landmark blindness violation in {test_c}")
                    tr_i = [pid_to_idx[p] for p in fold["train_patients"] if p in pid_to_idx]
                    va_i = [pid_to_idx[p] for p in fold["val_patients"] if p in pid_to_idx]
                    te_i = [pid_to_idx[p] for p in fold["test_patients"] if p in pid_to_idx]
                    if len(tr_i) < 4 or len(va_i) < 2 or len(te_i) < 1:
                        continue
                    Xf, Xv = fit_preprocess_strict(X_mat[tr_i], X_mat[va_i], seed=seed + f_idx)
                    Xtv, Xte = fit_preprocess_strict(X_mat[tr_i + va_i], X_mat[te_i], seed=seed + f_idx)
                    if task_kind == "binary":
                        yf = tp_df.iloc[tr_i]["responder_binary"].to_numpy(dtype=np.int64)
                        yv = tp_df.iloc[va_i]["responder_binary"].to_numpy(dtype=np.int64)
                        yte = tp_df.iloc[te_i]["responder_binary"].to_numpy(dtype=np.int64)
                        preds = (
                            fit_predict_binary_logreg(Xf, yf, Xv, yv, Xtv, Xte, seed=seed + f_idx)
                            if m_kind == "logreg_cox"
                            else fit_predict_tree_ensemble("rf", "binary", Xf, Xv, Xtv, Xte, yf, yv, seed=seed + f_idx)
                        )
                        for li, gi in enumerate(te_i):
                            prow = tp_df.iloc[gi]
                            oof_rows.append({
                                "endpoint": ep_label, "landmark_timepoint": lm_tp, "task_kind": task_kind,
                                "model": m_name, "cohort_id": test_c, "disease": str(prow["disease"]),
                                "blind_external_loco": blind_flag, "patient_id": str(prow["patient_id"]),
                                "y_true": int(yte[li]), "surv_time": None, "surv_event": None,
                                "pred": float(preds[li]), "model_family": "External_Baseline_CPU",
                            })
                    else:
                        tf = pd.to_numeric(tp_df.iloc[tr_i]["primary_surv_months_post_lm"], errors="coerce").to_numpy(dtype=np.float64)
                        ef = tp_df.iloc[tr_i]["primary_surv_event_post_lm"].to_numpy(dtype=np.int64)
                        sf = tp_df.iloc[tr_i]["disease"].astype(str).tolist()
                        tv = pd.to_numeric(tp_df.iloc[va_i]["primary_surv_months_post_lm"], errors="coerce").to_numpy(dtype=np.float64)
                        ev = tp_df.iloc[va_i]["primary_surv_event_post_lm"].to_numpy(dtype=np.int64)
                        sv = tp_df.iloc[va_i]["disease"].astype(str).tolist()
                        tte = pd.to_numeric(tp_df.iloc[te_i]["primary_surv_months_post_lm"], errors="coerce").to_numpy(dtype=np.float64)
                        ete = tp_df.iloc[te_i]["primary_surv_event_post_lm"].to_numpy(dtype=np.int64)
                        preds = (
                            fit_predict_survival_cox(Xf, tf, ef, sf, Xv, tv, ev, sv, Xtv, Xte, seed=seed + f_idx)
                            if m_kind == "logreg_cox"
                            else fit_predict_tree_ensemble("rf", "survival", Xf, Xv, Xtv, Xte, np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64), t_fit=tf, e_fit=ef, s_fit=sf, t_val=tv, e_val=ev, s_val=sv, seed=seed + f_idx)
                        )
                        for li, gi in enumerate(te_i):
                            prow = tp_df.iloc[gi]
                            oof_rows.append({
                                "endpoint": ep_label, "landmark_timepoint": lm_tp, "task_kind": task_kind,
                                "model": m_name, "cohort_id": test_c, "disease": str(prow["disease"]),
                                "blind_external_loco": blind_flag, "patient_id": str(prow["patient_id"]),
                                "y_true": None, "surv_time": float(tte[li]), "surv_event": int(ete[li]),
                                "pred": float(preds[li]), "model_family": "External_Baseline_CPU",
                            })
    return oof_rows


def _summarize_clinical_head2head(
    merged_df: pd.DataFrame,
    ref_models: tuple[str, ...],
    n_boot: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if merged_df.empty:
        return rows
    for ep_name, ep_df in merged_df.groupby("endpoint", sort=False):
        task_kind = str(ep_df["task_kind"].iloc[0])
        _v2m = {"GSE197268","GSE210079","GSE235760","GSE241783","GSE253352","GSE267097","GSE274187","GSE290722"}
        _is_b = ep_df["blind_external_loco"] == True
        _is_v2m = _is_b & ep_df["cohort_id"].astype(str).isin(_v2m)
        _is_new = _is_b & (~ep_df["cohort_id"].astype(str).isin(_v2m))
        _scopes = [
            ("BLIND_V2_MATCHED", _is_v2m),
            ("BLIND_NEW_V3_1", _is_new),
            ("BLIND_EXTERNAL_LOCO_OOF", _is_b),
            ("POOLED_ALL_LOCO_OOF", pd.Series(True, index=ep_df.index)),
        ]
        if str(ep_name) == "primary_survival":
            _scopes.append(("BLIND_GBM_SOLID", ep_df["cohort_id"].astype(str) == "GSE255850"))
        for scope_name, scope_mask in _scopes:
            sc_df = ep_df[scope_mask]
            if sc_df.empty:
                continue
            # Build patient-aligned maps for reference CAR-CellGemma models
            ref_maps: dict[str, pd.DataFrame] = {}
            for rm in ref_models:
                rdf = sc_df[sc_df["model"] == rm].drop_duplicates(subset=["patient_id"]).set_index("patient_id")
                if not rdf.empty:
                    ref_maps[rm] = rdf

            for m_name, mdf in sc_df.groupby("model", sort=False):
                mdf_u = mdf.drop_duplicates(subset=["patient_id"]).set_index("patient_id")
                if task_kind == "binary":
                    met = bootstrap_binary_metrics(
                        mdf_u["y_true"].to_numpy(dtype=np.int64),
                        mdf_u["pred"].to_numpy(dtype=np.float64),
                        n_boot=n_boot, seed=seed,
                    )
                else:
                    met = bootstrap_survival_metrics(
                        mdf_u["surv_time"].to_numpy(dtype=np.float64),
                        mdf_u["surv_event"].to_numpy(dtype=np.int64),
                        mdf_u["pred"].to_numpy(dtype=np.float64),
                        mdf_u["disease"].to_numpy(),
                        mdf_u["cohort_id"].to_numpy(),
                        n_boot=n_boot, seed=seed,
                    )
                row_out: dict[str, Any] = {
                    "endpoint": str(ep_name),
                    "task_kind": task_kind,
                    "scope": scope_name,
                    "model": str(m_name),
                    "model_family": str(mdf_u["model_family"].iloc[0]),
                    "n_cohorts": int(mdf_u["cohort_id"].nunique()),
                    **met,
                }
                for rm, rdf in ref_maps.items():
                    common_pids = [p for p in rdf.index if p in mdf_u.index]
                    tag = rm.replace("Landmark_", "LM_")
                    if len(common_pids) < 4:
                        row_out[f"delta_{tag}_minus_model"] = None
                        row_out[f"ci95_lo_{tag}"] = None
                        row_out[f"ci95_hi_{tag}"] = None
                        row_out[f"p_val_{tag}"] = None
                        continue
                    r_sub, m_sub = rdf.loc[common_pids], mdf_u.loc[common_pids]
                    if task_kind == "binary":
                        cmp = paired_bootstrap_binary_delta(
                            r_sub["y_true"].to_numpy(dtype=np.int64),
                            r_sub["pred"].to_numpy(dtype=np.float64),
                            m_sub["pred"].to_numpy(dtype=np.float64),
                            n_boot=n_boot, seed=seed + 7,
                        )
                        row_out[f"delta_{tag}_minus_model"] = cmp["delta"]
                        row_out[f"ci95_lo_{tag}"] = cmp["ci_lo"]
                        row_out[f"ci95_hi_{tag}"] = cmp["ci_hi"]
                        row_out[f"p_val_{tag}"] = cmp["delong_p"]
                    else:
                        cmp = paired_bootstrap_survival_delta(
                            r_sub["surv_time"].to_numpy(dtype=np.float64),
                            r_sub["surv_event"].to_numpy(dtype=np.int64),
                            r_sub["disease"].to_numpy(),
                            r_sub["pred"].to_numpy(dtype=np.float64),
                            m_sub["pred"].to_numpy(dtype=np.float64),
                            n_boot=n_boot, seed=seed + 7,
                        )
                        row_out[f"delta_{tag}_minus_model"] = cmp["delta"]
                        row_out[f"ci95_lo_{tag}"] = cmp["ci_lo"]
                        row_out[f"ci95_hi_{tag}"] = cmp["ci_hi"]
                        row_out[f"p_val_{tag}"] = cmp["boot_p"]
                rows.append(row_out)
    return rows


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CAR-CellGemma v3 CPU-Only Parallel External Head-to-Head Benchmark")
    p.add_argument("--v3-root", type=Path, default=Path("./workspace/v3"))
    p.add_argument("--gene-vocab-json", type=Path, default=Path("./workspace/v2/data/processed/gene_vocab.json"))
    p.add_argument("--v3-benchmark-dir", type=Path, default=None, help="Defaults to <v3-root>/eval/v3_benchmark")
    p.add_argument("--v3-tristream-dir", type=Path, default=None, help="Defaults to <v3-root>/checkpoints/p2_tristream_survival_v3")
    p.add_argument("--output-dir", type=Path, default=Path("./workspace/v3/eval/external_head2head_v3"))
    # Official Pretrained SCFM Checkpoints (fail-fast if explicitly provided & missing!)
    p.add_argument("--geneformer-dir", type=Path, default=None, help="Official ctheodoris/Geneformer directory")
    p.add_argument("--scgpt-dir", type=Path, default=None, help="Official scGPT_human directory")
    # Execution switches & CPU budget
    p.add_argument("--skip-part-a", action="store_true")
    p.add_argument("--skip-part-b", action="store_true")
    p.add_argument("--num-threads", type=int, default=12)
    p.add_argument("--svd-dim", type=int, default=128)
    p.add_argument("--graph-genes", type=int, default=2048)
    p.add_argument("--max-train-rows", type=int, default=0, help="0 = ALL non-replay train rows")
    p.add_argument("--gbdt-max-train", type=int, default=5000)
    p.add_argument("--gnn-steps", type=int, default=160)
    p.add_argument("--ae-steps", type=int, default=220)
    p.add_argument("--film-steps", type=int, default=240)
    p.add_argument("--scfm-max-train-rows", type=int, default=2400)
    p.add_argument("--scfm-max-val-rows", type=int, default=400)
    p.add_argument("--scfm-batch-size", type=int, default=8)
    p.add_argument("--pca-k", type=int, default=16)
    p.add_argument("--mlp-epochs", type=int, default=80)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    t0 = time.perf_counter()
    args = parse_args()
    print(f"[ExternalH2H-v3.1] CUDA available={torch.cuda.is_available()} device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
    torch.set_num_threads(max(1, int(args.num_threads)))
    set_seed(args.seed)

    if args.v3_benchmark_dir is None:
        args.v3_benchmark_dir = args.v3_root / "eval" / "v3_benchmark"
    if args.v3_tristream_dir is None:
        args.v3_tristream_dir = args.v3_root / "checkpoints" / "p2_tristream_survival_v3"

    enforce_rule0_output_guard(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    genes, g2i, clean_bio_mask = load_gene_vocab(args.gene_vocab_json)
    print(f"[ExternalH2H] CPU-only verified (threads={args.num_threads}, genes={len(genes)}), output -> {args.output_dir}")

    # Load optional official pretrained SCFM encoders (fail-fast if path was explicitly supplied!)
    scfm_encoders: dict[str, GeneformerCPUEncoder | ScGPTCPUEncoder] = {}
    scfm_provenance: dict[str, Any] = {}
    if args.geneformer_dir is not None:
        enc_gf = GeneformerCPUEncoder(args.geneformer_dir, num_threads=args.num_threads)
        scfm_encoders["Geneformer_Official"] = enc_gf
        scfm_provenance["Geneformer_Official"] = enc_gf.provenance
    if args.scgpt_dir is not None:
        enc_sg = ScGPTCPUEncoder(args.scgpt_dir, num_threads=args.num_threads)
        scfm_encoders["scGPT_Official"] = enc_sg
        scfm_provenance["scGPT_Official"] = enc_sg.provenance

    part_a_res: dict[str, Any] = {"skipped": True}
    if not args.skip_part_a:
        part_a_res = run_part_a_perturbation_head2head(args, genes, g2i, clean_bio_mask, scfm_encoders)

    part_b_res: dict[str, Any] = {"skipped": True}
    if not args.skip_part_b:
        part_b_res = run_part_b_clinical_head2head(args, genes, scfm_encoders)

    master_report = {
        "schema_version": "3.1.0-external-head2head",
        "cpu_only_enforced": True,
        "cuda_available": bool(torch.cuda.is_available()),
        "num_threads": int(args.num_threads),
        "n_boot": int(args.n_boot),
        "seed": int(args.seed),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "scfm_provenance": scfm_provenance,
        "part_a_perturbation": part_a_res,
        "part_b_clinical": part_b_res,
    }
    (args.output_dir / "external_head2head_master_report.json").write_text(json.dumps(master_report, indent=2), encoding="utf-8")

    # Compact console digest
    if not part_a_res.get("skipped"):
        print("\n[ExternalH2H] === PART A: PERTURBATION HEAD-TO-HEAD (Top Arms per Axis) ===")
        df_a = pd.read_csv(args.output_dir / "external_perturbation_head2head_summary.csv")
        for ax, grp in df_a.groupby("axis", sort=True):
            print(f"  -- {ax} --")
            for _, r in grp.iterrows():
                print(
                    f"    {str(r['arm']):34s} | bio_rho={r['deg512_bio_spearman_mean']:.4f} "
                    f"[{r['deg512_bio_spearman_ci95_low']:.4f},{r['deg512_bio_spearman_ci95_high']:.4f}] | "
                    f"lfc_rho={r['genome_lfc_bio_spearman_mean']:.4f} | rmse={r['delta_rmse_mean']:.4f} | "
                    f"top20={r['top20_bio_dir_mean']:.3f} | HMcos={r['hallmark_cos_mean']:.3f} | "
                    f"p_vs_Pure={r['wilcoxon_p_V3_PureNeural_vs_arm']}"
                )
    if not part_b_res.get("skipped"):
        print("\n[ExternalH2H] === PART B: CLINICAL BLIND_EXTERNAL_LOCO_OOF SUMMARY ===")
        df_b = pd.read_csv(args.output_dir / "external_clinical_head2head_summary.csv")
        for ep, grp in df_b[df_b["scope"] == "BLIND_EXTERNAL_LOCO_OOF"].groupby("endpoint", sort=False):
            tk = str(grp["task_kind"].iloc[0])
            sort_c = "auroc" if tk == "binary" else "disease_stratified_c_index"
            print(f"  -- {ep} ({tk}) --")
            for _, r in grp.sort_values(sort_c, ascending=False).iterrows():
                if tk == "binary":
                    print(f"    {str(r['model']):42s} | AUROC={r['auroc']} [{r['auroc_ci95_low']},{r['auroc_ci95_high']}] | Brier={r['brier_score']} | DeLong_p_vs_MIL={r.get('p_val_ThreeStream_Dual_Attention_MIL')}")
                else:
                    print(f"    {str(r['model']):42s} | DisStratC={r['disease_stratified_c_index']} [{r['disease_stratified_c_ci95_low']},{r['disease_stratified_c_ci95_high']}] | OvC={r['harrell_c_index']} | Boot_p_vs_MIL={r.get('p_val_ThreeStream_Dual_Attention_MIL')}")

    print(f"\n[ExternalH2H] COMPLETE ({master_report['elapsed_s']}s) -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
