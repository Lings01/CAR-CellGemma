#!/usr/bin/env python3
"""CAR-CellGemma v3.1 Shared Corpus, 5-Bucket Polarity, TME & Feature Constants/Helpers.

Strict Rule 0: NEVER touch v1 (./workspace/{data,corpus,checkpoints,eval}),
v2 (./workspace/v2/), or v3 (./workspace/v3/).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from v3_1_cohort_specs import (
    ALL_CLINICAL_TEST_LOCO_V3_1,
    ALL_PERTURB_TEST_LOCO_V3_1,
    ALL_TEST_LOCO_V3_1,
    V3_1_GOF_COHORTS,
    V3_1_LOCO_GROUP_MAP,
    V3_1_QUARANTINED_COHORTS,
)

SCHEMA_VERSION_V3_1 = "3.1.0"
DAYS_PER_MONTH = 30.4375

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

FORBIDDEN_PROMPT_HEADER_RE = re.compile(
    r"(?i:\b(?:clinical_response|pfs_group|pfs_months|pfs_event|crs_grade|icans_grade|"
    r"split_role|best_response|complete_response|partial_response|progressive_disease|"
    r"non[-_\s]?responder|nonresponder|responders?|remission|refractory|"
    r"long_pfs|short_pfs|test_loco|test_internal|cr_binary|responder_binary)\b|"
    r"\b(?:response|outcome|bor|status)\s*[:=]\s*(?:CR|PR|NR|SD|PD|VGPR|SCR|RESP|long|short)\b|"
    r"\((?:CR|PR|NR|SD|PD|VGPR|SCR|R)\b)"
)

ERYTHROCYTE_ARTIFACT_GENES: frozenset[str] = frozenset(
    {"HBA1", "HBA2", "HBB", "HBD", "HBG1", "HBG2", "HBM", "HBQ1", "HBZ", "ALAS2"}
)

PRETRAIN_OVERLAP_PATTERNS = (
    "replogle", "nadig", "norman2019", "tahoe", "sciplex",
    "parse10m", "parse_10m", "dong_pbmc", "tisch2", "l1000", "emeraldbay",
)

HARD_EXCLUDED_COHORTS_V3_1: frozenset[str] = frozenset(
    {
        "GSE234261", "GSE151511", "GSE197215", "GSE197851", "ZENODO_17213452",
        "GSE305971", "GSE226336", "GSE226956", "GSE246682", "GSE203592",
        "GSE237695", "GSE190976", "GSE289202",
    }
) | frozenset(V3_1_QUARANTINED_COHORTS.keys())

BUCKET_TARGET_MASS: dict[str, float] = {
    "clinical_car": 0.30,
    "crispr_lof": 0.25,
    "crispr_gof": 0.18,
    "car_construct": 0.15,
    "cytokine_drug": 0.12,
}
FIVE_BUCKETS: tuple[str, ...] = tuple(BUCKET_TARGET_MASS.keys())
BUCKET_TO_POLARITY: dict[str, str] = {
    "clinical_car": "clinical",
    "crispr_lof": "lof",
    "crispr_gof": "gof",
    "car_construct": "construct",
    "cytokine_drug": "cytokine_drug",
    "replay": "replay",
}

TME_SUMMARY_KEYS: tuple[str, ...] = (
    "baseline_myeloid_frac",
    "baseline_il1b_myeloid_frac",
    "baseline_tumor_frac",
    "baseline_t_exhausted_frac",
    "baseline_t_stem_frac",
    "baseline_cd4_cd8_log_ratio",
    "baseline_primary_target_expr",
)

T_CAR_COMPARTMENTS = frozenset({"CAR_T", "CD8_T", "CD4_T", "T_Other"})
T_OR_NK_COMPARTMENTS = T_CAR_COMPARTMENTS | frozenset({"NK_CAR_NK"})
NK_COMPARTMENTS = frozenset({"NK_CAR_NK"})
TUMOR_COMPARTMENTS = frozenset({"Tumor_Plasma", "Tumor_B", "Tumor_Solid"})
MYELOID_COMPARTMENTS = frozenset({"Myeloid_Macrophage"})
B_COMPARTMENTS = frozenset({"B_Normal"})
STROMAL_COMPARTMENTS = frozenset({"Stromal_MSC"})

HALLMARK_ORDER = (
    "cytotoxicity", "stem_memory", "exhaustion",
    "proliferation", "car_targets", "myeloma_bcma_axis",
)

HALLMARK_MODULES_V3: dict[str, list[str]] = {
    "cytotoxicity": ["GZMB", "GZMA", "GZMH", "GZMK", "PRF1", "NKG7", "GNLY", "IFNG", "TNF", "FASLG", "CST7"],
    "stem_memory": ["TCF7", "LEF1", "CCR7", "SELL", "IL7R", "BACH2", "BCL2", "CD27", "CD28", "FOXO1", "MYB"],
    "exhaustion": ["PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX", "TOX2", "ENTPD1", "CTLA4", "LAYN", "PRDM1", "NR4A1", "NR4A2", "NR4A3", "BATF"],
    "proliferation": ["MKI67", "TOP2A", "CDK1", "PCNA", "UBE2C", "BIRC5", "STMN1", "CCNB2"],
    "car_targets": ["CD19", "TNFRSF17", "CD22", "CD38", "SLAMF7", "GPRC5D", "MS4A1", "GPC3", "MSLN", "CLDN18", "ERBB2", "EGFR", "GPNMB", "B4GALNT1", "CD70", "IL13RA2", "DLL3"],
    "myeloma_bcma_axis": ["TNFRSF17", "BCL6", "IRF4", "PRDM1", "XBP1", "SDC1", "IL6R", "IL6ST", "STAT3", "NFKBIA", "IL1B", "IL6"],
    "treg_immunosuppression": ["FOXP3", "IL2RA", "IKZF2", "CTLA4", "TIGIT", "ENTPD1", "TGFB1", "IL10"],
    "ifng_jak_stat": ["IFNG", "STAT1", "IRF1", "GBP1", "GBP2", "CXCL9", "CXCL10", "IDO1", "B2M", "HLA-DRA", "TAP1"],
    "tnf_nfkb_inflammatory": ["TNF", "NFKBIA", "NFKB1", "RELA", "TNFAIP3", "CCL3", "CCL4", "CXCL8", "ICAM1"],
    "il1b_myeloid_stroma_axis": ["IL1B", "IL6", "IL6R", "IL6ST", "CXCL8", "S100A8", "S100A9", "NLRP3", "BCL6", "PTGS2", "CCL2"],
    "glycolysis": ["HK2", "PFKP", "ALDOA", "GAPDH", "PGK1", "ENO1", "PKM", "LDHA", "SLC2A1"],
    "oxphos_mitochondrial": ["NDUFA4", "NDUFB8", "SDHB", "UQCRC2", "COX5A", "COX7C", "ATP5F1A", "ATP5MC1", "PPARGC1A"],
    "apoptosis_stress": ["BAX", "BBC3", "PMAIP1", "FAS", "CASP3", "CASP8", "GADD45A", "DDIT3", "HSPA1A", "HSP90AA1"],
    "tcr_costim_signaling": ["CD3D", "CD3E", "CD247", "ZAP70", "LCK", "LAT", "LCP2", "CD28", "TNFRSF9", "ICOS", "CD40LG", "IL2"],
    "tissue_homing_chemokine": ["CXCR3", "CXCR4", "CCR5", "CCR7", "SELL", "ITGAL", "ITGB2", "S1PR1", "CD69", "ZNF683", "ITGAE"],
}
HALLMARK_ORDER_V3: tuple[str, ...] = tuple(HALLMARK_MODULES_V3.keys())

ANTIGEN_GENES: tuple[str, ...] = (
    "TNFRSF17", "CD19", "CD22", "MS4A1", "GPC3", "GPRC5D", "CD38", "SLAMF7",
)

COMP_STATE_COLS: tuple[str, ...] = (
    "frac_T_stem_memory", "frac_T_effector", "frac_T_exhausted", "frac_Treg",
    "frac_T_proliferating", "frac_NK", "frac_Myeloid_IL1B_high", "frac_Myeloid_other",
    "frac_B_cell", "frac_Malignant_Tumor", "frac_Stromal_MSC", "frac_Other",
)

CAR_TARGET_TO_GENES: dict[str, list[str]] = {
    "BCMA": ["TNFRSF17"], "CD19": ["CD19"], "CD22": ["CD22"], "CD20": ["MS4A1"],
    "CD19_CD22": ["CD19", "CD22"], "BCMA_CD19": ["TNFRSF17", "CD19"],
    "BCMA_GPRC5D": ["TNFRSF17", "GPRC5D"], "BCMA_AND_GPRC5D": ["TNFRSF17", "GPRC5D"],
    "GPRC5D": ["GPRC5D"], "GPC3": ["GPC3"], "GD2": ["B4GALNT1"], "MSLN": ["MSLN"],
    "IL13RA2": ["IL13RA2"], "EGFR_IL13RA2": ["EGFR", "IL13RA2"], "EGFR": ["EGFR"],
    "CD371": ["CLEC12A"], "CLEC12A": ["CLEC12A"], "HER2": ["ERBB2"], "GPNMB": ["GPNMB"], "CD7": ["CD7"],
}

CLINICAL_TRANSITIONS: list[tuple[str, str]] = [
    ("pre", "infusion"), ("infusion", "cd19_stim"), ("infusion", "early_post"),
    ("infusion", "d28"), ("infusion", "m3"), ("infusion", "late_post"), ("infusion", "relapse"),
    ("pre", "early_post"), ("pre", "d28"), ("pre", "m3"), ("pre", "late_post"), ("pre", "relapse"),
    ("early_post", "d28"), ("d28", "m3"), ("d28", "relapse"), ("m3", "relapse"),
]
DECODER_TASK_OH = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

PRIORITY_IMMUNE_PERTURB_GENES: frozenset[str] = frozenset(
    {
        "CDKN1B", "RASA2", "SOCS1", "PTPN2", "ZC3H12A", "RC3H1", "IL2RA", "TGFBR2",
        "CBLB", "LCP2", "TCEB2", "CD5", "SUV39H1", "ID3", "SOX4", "FOXO1", "YBX1",
        "BATF", "TFAP4", "PRDM1", "TOX", "TOX2", "PDCD1", "LAG3", "HAVCR2", "TIGIT",
        "CTLA4", "ENTPD1", "TCF7", "LEF1", "BACH2", "MYB", "MED12", "CCNC", "RHOG",
        "FAS", "ARID1A", "DNMT3A", "TET2", "NR4A1", "NR4A2", "NR4A3", "IRF4", "BCL6",
        "STAT3", "STAT5A", "STAT5B", "JAK1", "JAK2", "IFNGR1", "IFNGR2", "B2M", "CD58",
        "ICAM1", "TNFRSF17", "CD19", "MS4A1", "GZMB", "PRF1", "IFNG", "IL2", "TNF",
        "ZAP70", "LCK", "CD3E", "CD3D", "CD28", "TNFRSF9", "VAV1", "MAP4K1", "FOXQ1",
        "MUC1", "TNFRSF1A", "TNFRSF1B", "MYC", "CREM", "FOXO3", "IKZF1", "IKZF3",
    }
)

BUILTIN_LOCO_GROUPS_V2: dict[str, str] = {
    "Zenodo14732727": "leipzig_bcma", "GSE234261": "leipzig_bcma",
    "GSE241783": "mdacc_axicel_ip", "GSE216005": "mdacc_axicel_ip",
    "GSE160174": "Good_June_2021", "GSE189924": "Good_June_2021",
    "GSE290061": "navarra_ari0002h", "GSE210079": "emory_bcma_dhodapkar",
    "GSE197268": "mgh_broad_cd19_haradhvala", "GSE290722": "bidmc_zuma1_cheloni",
    "GSE235760": "barcelona_varnicel_menendez", "GSE253352": "bcm_gpc3_steffin",
    "GSE304878": "sle_dual_bcma_cd19_wang", "GSE273170": "dfci_nygc_axicel_maurer",
    "GSE267097": "weizmann_sheba_dlbcl_amit", "GSE262072": "upenn_ctl019_all",
    "GSE168940": "stanford_axicel_good", "GSE224550": "unsw_cartell_louie",
    "E-MTAB-14549": "monza_carcik_ponzo", "GSE125881": "fredhutch_cd19_sheih",
    "GSE207192": "uchicago_axicel_cao", "GSE153697": "marseille_ball_rabilloud",
    "GSE274187": "ucsf_bcma_ledergor", "GSE230033": "dfci_karmma_frede",
    "GSE271915": "beijing_bcma_yang", "GSE330627": "mskcc_cilta_ide_herrera",
    "GSE143317": "wuerzburg_bcma_davia", "GSE164551": "dfci_bcma_samur",
    "GSE226335": "calgary_bcma_gprc5d", "GSE151310": "zhejiang_bcma_li2021",
    "GSE284343": "bcm_gd2_neuroblastoma_heslop", "GSE263931": "erlangen_sle_cd19_wilhelm",
}
LOCO_GROUP_MAP_V3_1: dict[str, str] = {**BUILTIN_LOCO_GROUPS_V2, **V3_1_LOCO_GROUP_MAP}

COHORT_COSTIM_DOMAIN_V3_1: dict[str, str] = {
    "GSE241783": "CD28z", "GSE216005": "CD28z", "GSE290722": "CD28z", "GSE197268": "CD28z",
    "GSE168940": "CD28z", "GSE207192": "CD28z", "GSE273170": "CD28z", "GSE284343": "CD28z",
    "GSE262072": "4-1BBz", "GSE235760": "4-1BBz", "GSE125881": "4-1BBz", "GSE224550": "4-1BBz",
    "GSE153697": "4-1BBz", "GSE267097": "4-1BBz", "GSE263931": "4-1BBz", "GSE304878": "4-1BBz",
    "GSE210079": "4-1BBz", "GSE230033": "4-1BBz", "GSE271915": "4-1BBz", "GSE274187": "4-1BBz",
    "GSE290061": "4-1BBz", "GSE330627": "4-1BBz", "Zenodo14732727": "4-1BBz", "GSE143317": "4-1BBz",
    "GSE151310": "4-1BBz", "GSE164551": "4-1BBz", "GSE226335": "4-1BBz", "E-MTAB-14549": "dual",
    "GSE253352": "IL15_armored", "GSE314342": "none", "GSE119450": "none", "GSE190604": "none",
    "S-BSST2978": "none", "GSE272474": "none", "SCP1064_FrangiehIzar2021": "none",
    "E-MTAB-13204": "none", "GSE153056": "none", "GSE309443": "none", "GSE160174": "4-1BBz",
    "GSE189924": "4-1BBz", "GSE232822": "CD28z", "GSE244028": "CD28z", "GSE263156": "4-1BBz",
    "GSE263256": "CD28z", "GSE289395": "CD28z", "GSE302504": "4-1BBz", "GSE259352": "other",
    "GSE262686": "other",
    # v3.1 clinical defaults (overridden by .h5ad obs['costim_domain'] & verified sidecars)
    "GSE255850": "4-1BBz", "GSE261235": "4-1BBz", "GSE296419": "4-1BBz", "GSE223071": "IL15_armored",
    "GSE224915": "IL15_armored", "GSE345979": "4-1BBz", "GSE294601": "CD28z", "GSE324824": "4-1BBz",
    "GSE297676": "CD28z", "GSE309375": "4-1BBz", "GSE288357": "4-1BBz", "GSE295634": "4-1BBz",
    "GSE246490": "CD28z", "GSE266486": "4-1BBz", "GSE217245": "4-1BBz", "GSE306092": "none",
    "GSE301286": "none", "GSE322796": "4-1BBz", "GSE309403": "4-1BBz", "GSE275947": "CD28z",
    "GSE283144": "4-1BBz", "GSE311890": "4-1BBz", "GSE298012": "4-1BBz",
}

BMMC_COHORTS_V3_1: frozenset[str] = frozenset(
    {
        "GSE143317", "GSE151310", "GSE153697", "GSE164551", "GSE210079", "GSE226335",
        "GSE230033", "GSE271915", "GSE274187", "GSE290061", "GSE330627", "Zenodo14732727",
        "GSE217245", "GSE288357", "GSE283144", "GSE301286",
    }
)

ALL_GOF_COHORTS_V3_1: frozenset[str] = frozenset({"GSE190604", "GSE232822", "GSE263156", "GSE263256"}) | V3_1_GOF_COHORTS
ALL_CONSTRUCT_COHORTS_V3_1: frozenset[str] = frozenset(
    {
        "GSE259352", "GSE262686", "GSE289201", "GSE310399", "GSE216286", "GSE313971",
        "GSE351007", "GSE305987", "GSE192998", "GSE179767", "GSE228127", "GSE234347",
    }
)


def assert_rule0_safe_project_root(project_root: Path) -> None:
    """Hard Rule 0 write-protection guard: blocks v1, v2, and running v3.0 directories."""
    p = project_root.resolve()
    forbidden = [
        Path("./workspace").resolve(),
        Path("./workspace/v2").resolve(),
        Path("./workspace/v3").resolve(),
    ]
    for fb in forbidden:
        if p == fb or (fb != Path("./workspace").resolve() and fb in p.parents):
            raise RuntimeError(f"Rule 0 violation: --project-root ({p}) targets protected tree ({fb})!")
    for sub in ("data/processed", "corpus", "checkpoints", "eval/v1_benchmark"):
        fb_v1 = (Path("./workspace") / sub).resolve()
        if p == fb_v1 or fb_v1 in p.parents:
            raise RuntimeError(f"Rule 0 violation: --project-root ({p}) targets protected v1 path ({fb_v1})!")


def as_bool_array(ser: pd.Series) -> np.ndarray:
    """Safely converts bool/int/object/Categorical Series to bool array (handles string 'False' accurately)."""
    if pd.api.types.is_bool_dtype(ser.dtype):
        return ser.to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(ser.dtype):
        return (ser.fillna(0).to_numpy() != 0)
    return ser.astype("object").fillna("").astype(str).str.strip().str.lower().isin(["true", "1", "yes"]).to_numpy(dtype=bool)


def is_technical_artifact_gene(gene_symbol: str) -> bool:
    gu = str(gene_symbol).strip().upper()
    return gu.startswith("MT-") or gu in ERYTHROCYTE_ARTIFACT_GENES


def stable_hash_float(key: str, seed: int) -> float:
    h = hashlib.sha256(f"{seed}::{key}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / float(1 << 64)


def json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=json_default) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".jsonl.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=json_default) + "\n")
    os.replace(tmp, path)


def write_table_csv_and_parquet(df: pd.DataFrame, base_no_ext: Path) -> None:
    base_no_ext.parent.mkdir(parents=True, exist_ok=True)
    csv_tmp = base_no_ext.with_suffix(f".csv.{os.getpid()}.tmp")
    df.to_csv(csv_tmp, index=False)
    os.replace(csv_tmp, base_no_ext.with_suffix(".csv"))
    pq_tmp = base_no_ext.with_suffix(f".parquet.{os.getpid()}.tmp")
    try:
        df.to_parquet(pq_tmp, index=False)
        os.replace(pq_tmp, base_no_ext.with_suffix(".parquet"))
    except ImportError as exc:
        if pq_tmp.exists():
            pq_tmp.unlink()
        print(f"[v3.1] WARN: skipped {base_no_ext.name}.parquet ({exc}); CSV written cleanly.")


def aggregate_profile(adata: ad.AnnData, cell_indices: np.ndarray) -> np.ndarray:
    """CellGemma-native aggregation: sum raw counts -> CP10K -> log1p (or expm1 fallback)."""
    if len(cell_indices) == 0:
        return np.zeros(adata.n_vars, dtype=np.float32)
    has_raw = bool(adata.uns.get("has_raw_counts", False)) and ("counts" in adata.layers)
    if has_raw:
        sub = adata.layers["counts"][cell_indices, :]
        c = np.asarray(sub.sum(axis=0)).ravel().astype(np.float64)
        tot = float(c.sum())
        return np.log1p(1e4 * c / tot).astype(np.float32) if tot > 0.0 else np.zeros(adata.n_vars, dtype=np.float32)
    sub_x = adata.X[cell_indices, :]
    if sp.issparse(sub_x):
        lin = sub_x.copy()
        lin.data = np.expm1(np.clip(lin.data, 0.0, 15.0))
        c = np.asarray(lin.sum(axis=0)).ravel().astype(np.float64)
    else:
        c = np.expm1(np.clip(np.asarray(sub_x, dtype=np.float64), 0.0, 15.0)).sum(axis=0)
    tot = float(c.sum())
    return np.log1p(1e4 * c / tot).astype(np.float32) if tot > 0.0 else np.zeros(adata.n_vars, dtype=np.float32)


def top_genes_sentence(vec: np.ndarray, genes: list[str], k: int = 1000) -> str:
    pos_idx = np.flatnonzero(vec > 0.0)
    if pos_idx.size == 0:
        return ""
    order = pos_idx[np.argsort(-vec[pos_idx], kind="stable")]
    return " ".join(genes[int(i)] for i in order[:k])


def build_prompt(perturbation_text: str, source_sentence: str, baseline_sentence: str) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {source_sentence}\n\n"
        f"Mean Global prediction: {baseline_sentence}\n"
        "Target: "
    )


def build_prompt_v3_context(rec: dict[str, Any]) -> str:
    base_prompt = str(rec["prompt"])
    if rec.get("is_replay", False) or "\n\nSource: " not in base_prompt:
        return base_prompt
    hdr, rest = base_prompt.split("\n\nSource: ", 1)
    if "\n\n" not in hdr:
        return base_prompt
    pre_part, ptext = hdr.split("\n\n", 1)
    costim = str(rec.get("costim_domain", "none"))
    comp = str(rec.get("compartment_type", "unknown"))
    car_t = str(rec.get("car_target", "NONE"))
    if ptext.startswith("Treatment: ") and ptext.endswith(")"):
        ctx_ptext = f"{ptext[:-1]}; costim_domain: {costim}; compartment_type: {comp})"
    elif costim not in ("none", "unknown", ""):
        ctx_ptext = f"{ptext}\nCAR context: target={car_t}; costim_domain={costim}; compartment_type={comp}"
    else:
        ctx_ptext = ptext
    out = f"{pre_part}\n\n{ctx_ptext}\n\nSource: {rest}"
    m = FORBIDDEN_PROMPT_HEADER_RE.search(f"{pre_part}\n\n{ctx_ptext}")
    assert m is None, f"Forbidden token '{m.group(0)}' in prompt_v3_context for {rec.get('example_id')}"
    return out


def classify_task_bucket_v3_1(rec: dict[str, Any]) -> tuple[str, str]:
    """Routes any v3.1 SFT/GRPO record into the exact 5-bucket polarity taxonomy (+ replay)."""
    if rec.get("is_replay", False) or str(rec.get("task_type", "")).lower() == "replay_general":
        return "replay", "replay"
    tt = str(rec.get("task_type", "")).strip().lower()
    pt = str(rec.get("perturbation_type", "")).strip().lower()
    cid = str(rec.get("cohort_id", "")).strip()
    pname = str(rec.get("perturbation_name", "")).strip().upper()

    if tt == "clinical_evolution" or pt == "clinical_car":
        return "clinical_car", "clinical"
    if pt == "car_construct" or tt == "perturbation_construct" or cid in ALL_CONSTRUCT_COHORTS_V3_1:
        return "car_construct", "construct"
    if pt in ("crispr_a", "crispr_ki", "orf_oe"):
        return "crispr_gof", "gof"
    if pt == "crispr_combo":
        if cid == "GSE232822" or re.search(r"(?:^|_)(?:OE|OE_RESCUE|OVEREXPRESS|ACTIVAT)", pname):
            return "crispr_gof", "gof"
        return "crispr_lof", "lof"
    if pt in ("crispr_ko", "crispr_i", "tumor_sensitization"):
        if re.search(r"(?:^|_)(?:OE|OE_RESCUE|OVEREXPRESS)(?:$|_)", pname):
            return "crispr_gof", "gof"
        return "crispr_lof", "lof"
    if pt in ("cytokine", "drug", "chronic_stim") or tt in ("perturbation_cytokine", "perturbation_drug", "perturbation_chronic"):
        return "cytokine_drug", "cytokine_drug"
    if cid in ALL_GOF_COHORTS_V3_1:
        return "crispr_gof", "gof"
    return ("crispr_lof", "lof") if tt == "perturbation_crispr" else ("cytokine_drug", "cytokine_drug")


def infer_costim_domain_v3_1(rec: dict[str, Any], pat_costim: dict[str, str]) -> str:
    if rec.get("is_replay", False):
        return "none"
    cid, pid = str(rec.get("cohort_id", "")), str(rec.get("patient_id", ""))
    obs_cd = str(rec.get("costim_domain", "")).strip()
    if pid and pid in pat_costim and pat_costim[pid] not in ("", "other", "unknown"):
        return pat_costim[pid]
    if obs_cd in ("CD28z", "4-1BBz", "dual", "IL15_armored", "1st_gen"):
        return obs_cd
    pt = str(rec.get("perturbation_type", "")).lower()
    pname = str(rec.get("perturbation_name", ""))
    dose = str(rec.get("perturbation_dose_or_construct", ""))
    if pt == "car_construct" or cid in ALL_CONSTRUCT_COHORTS_V3_1:
        p_up = pname.upper().replace("_", "-")
        m3 = re.match(r"^([A-Z0-9]+)-([A-Z0-9]+)-Z$", p_up)
        if m3:
            active = [d for d in (m3.group(1), m3.group(2)) if d not in ("NA", "NONE", "0", "NULL")]
            if not active:
                return "1st_gen"
            if len(active) >= 2:
                return "dual"
            return "4-1BBz" if active[0] in ("41BB", "4-1BB", "TNFRSF9", "BB") else ("CD28z" if active[0] in ("CD28", "28") else "other")
        probe_c = f"{pname} {dose}"
        if re.search(r"IL15|IL-15|15\.CAR", probe_c, re.I):
            return "IL15_armored"
        if re.search(r"4-?1BB.*CD28|CD28.*4-?1BB|CD28.*OX40|4-?1BB.*4-?1BB|CD28.*CD28", probe_c, re.I):
            return "dual"
        if re.search(r"4-?1BB|BBZ|TNFRSF9", probe_c, re.I):
            return "4-1BBz"
        if re.search(r"CD28|28Z", probe_c, re.I):
            return "CD28z"
        if re.search(r"1ST|FIRST|CD3Z_ONLY|Z_ONLY", probe_c, re.I):
            return "1st_gen"
        return "other"
    probe = re.sub(r"[_\-]+", " ", f"{dose} {pid}".lower())
    if re.search(r"\b(il\s*15|15\.car|armored)\b", probe):
        return "IL15_armored"
    if re.search(r"\b(1928z|cd28z|28z|axicabtagene|axi\s*cel|axi\s*\d+)\b", probe):
        return "CD28z"
    if re.search(r"\b(4\s*1bb|4\s*1bbz|bbz|tisagen\w*|tisa\s*cel|tis\s*\d+|ctl019|ide\s*cel|cilta\s*cel|varnecabtagene)\b", probe):
        return "4-1BBz"
    if re.search(r"\b(carcik|cd28\s+ox40)\b", probe):
        return "dual"
    if obs_cd in ("none", "other"):
        return obs_cd
    return COHORT_COSTIM_DOMAIN_V3_1.get(cid, "other")


def resolve_compartment_type_v3_1(cohort_id: str, timepoint: str, raw_comp: str, sample_id: str) -> str:
    if timepoint == "infusion":
        return "IP"
    comp_l = re.sub(r"[_\-]+", " ", f"{raw_comp} {sample_id}".lower())
    if re.search(r"\b(bx|biopsy|tumor|lesion|metastasis|csf|pleural|colon|ln\d*|lymph node)\b", comp_l) and "bmmc" not in comp_l:
        return "Tumor_Biopsy"
    if re.search(r"\b(pbmc|blood|pb|apheresis|aph\d+|leukapheresis|peripheral)\b", comp_l):
        return "PBMC"
    if re.search(r"\b(bmmc|bm\d*|bone\s+marrow|marrow)\b", comp_l):
        return "BMMC"
    if cohort_id in BMMC_COHORTS_V3_1:
        return "BMMC"
    return "PBMC"


def compute_5bucket_domain_weights_v3(
    train_rows: list[dict[str, Any]],
    temperature: float = 0.5,
    min_w: float = 0.15,
    max_w: float = 10.0,
) -> dict[str, Any]:
    """2-level polarity x cohort temperature-balanced domain_weight_v3 (30/25/18/15/12%, mean=1.0)."""
    non_replay = [r for r in train_rows if not r.get("is_replay", False)]
    n_tot = len(non_replay)
    if n_tot == 0:
        return {}
    t = max(0.05, min(1.0, float(temperature)))
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in non_replay:
        by_bucket[str(r["task_bucket_v3"])].append(r)
    present_mass_sum = sum(BUCKET_TARGET_MASS.get(b, 0.0) for b in by_bucket)
    if present_mass_sum <= 0.0:
        raise RuntimeError(f"No recognized v3 buckets in train rows: {sorted(by_bucket.keys())}")
    summary: dict[str, Any] = {}
    for b, b_rows in sorted(by_bucket.items()):
        target_frac = BUCKET_TARGET_MASS[b] / present_mass_sum
        target_total_w = target_frac * float(n_tot)
        coh_counts = Counter(str(r.get("cohort_id", "unknown")) for r in b_rows)
        raw_u = np.array([float(coh_counts[str(r.get("cohort_id", "unknown"))]) ** (t - 1.0) for r in b_rows], dtype=np.float64)
        w = raw_u * (target_total_w / max(float(raw_u.sum()), 1e-12))
        eff_max = max(max_w, target_total_w / max(1.0, float(len(b_rows))) * 1.05)
        eff_min = min(min_w, target_total_w / max(1.0, float(len(b_rows))) * 0.95)
        for _ in range(15):
            w = np.clip(w, eff_min, eff_max)
            s_w = float(w.sum())
            if abs(s_w - target_total_w) <= 1e-6 * target_total_w:
                break
            free = (w < (eff_max - 1e-9)) if s_w < target_total_w else (w > (eff_min + 1e-9))
            if not np.any(free):
                w = w * (target_total_w / max(s_w, 1e-12))
                break
            w[free] = w[free] * (max(1e-9, target_total_w - float(w[~free].sum())) / max(float(w[free].sum()), 1e-12))
        for r, wv in zip(b_rows, w):
            r["domain_weight_v3"] = round(float(wv), 6)
        summary[b] = {
            "n_rows": len(b_rows),
            "raw_share": round(len(b_rows) / float(n_tot), 5),
            "target_mass_share": round(target_frac, 5),
            "achieved_mass_share": round(float(w.sum()) / float(n_tot), 5),
            "weight_min": round(float(w.min()), 5),
            "weight_median": round(float(np.median(w)), 5),
            "weight_max": round(float(w.max()), 5),
            "n_cohorts": len(coh_counts),
        }
    g_mean = float(np.mean([float(r["domain_weight_v3"]) for r in non_replay]))
    if g_mean > 0.0 and abs(g_mean - 1.0) > 1e-5:
        for r in non_replay:
            r["domain_weight_v3"] = round(float(r["domain_weight_v3"]) / g_mean, 6)
    for r in train_rows:
        if r.get("is_replay", False):
            r["domain_weight_v3"] = 1.0
    return summary


def compute_temperature_domain_weights(train_rows: list[dict[str, Any]], temperature: float = 0.5) -> None:
    """Computes v2-compatible domain_weight (mean=1.0) alongside domain_weight_v3."""
    non_replay = [r for r in train_rows if not r.get("is_replay", False)]
    if not non_replay:
        return
    t = max(0.05, min(1.0, float(temperature)))
    def _tg(tt: str) -> str:
        return "clinical_car" if tt == "clinical_evolution" else ("genetic_perturb" if tt == "perturbation_crispr" else ("car_construct" if tt == "perturbation_construct" else "cytokine_drug_chronic"))
    gc_map = Counter((_tg(str(r.get("task_type", ""))), str(r.get("cohort_id", ""))) for r in non_replay)
    tc_map = Counter(_tg(str(r.get("task_type", ""))) for r in non_replay)
    raw_ws = [(float(gc_map[(_tg(str(r.get("task_type", ""))), str(r.get("cohort_id", "")))]) ** (t - 1.0)) * (float(tc_map[_tg(str(r.get("task_type", "")))]) ** (0.5 * (t - 1.0))) for r in non_replay]
    mw = float(np.mean(raw_ws)) if raw_ws else 1.0
    clipped = [min(10.0, max(0.1, w / max(mw, 1e-12))) for w in raw_ws]
    nm = float(np.mean(clipped)) if clipped else 1.0
    for r, cw in zip(non_replay, clipped):
        r["domain_weight"] = round(float(cw / max(nm, 1e-12)), 5)
    for r in train_rows:
        if r.get("is_replay", False):
            r["domain_weight"] = 1.0


def compute_hallmark_scores(expr_vec: np.ndarray, hallmark_indices: dict[str, np.ndarray], measured_mask: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for mod in HALLMARK_ORDER:
        idxs = hallmark_indices.get(mod)
        if idxs is None or len(idxs) == 0:
            out[mod] = 0.0
            continue
        valid = idxs[measured_mask[idxs]]
        out[mod] = round(float(np.mean(expr_vec[valid])), 5) if len(valid) > 0 else 0.0
    return out


def zero_tme_summary() -> dict[str, float]:
    return {k: 0.0 for k in TME_SUMMARY_KEYS}


def sparse_col_mean(X_sub: Any, idxs: list[int] | np.ndarray) -> np.ndarray:
    n = X_sub.shape[0]
    if n == 0 or len(idxs) == 0:
        return np.zeros(n, dtype=np.float32)
    sub = X_sub[:, idxs]
    if sp.issparse(sub):
        return np.asarray(sub.mean(axis=1)).ravel().astype(np.float32)
    return np.asarray(sub, dtype=np.float32).mean(axis=1).ravel()
