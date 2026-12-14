#!/usr/bin/env python3
"""CAR-CellGemma v3.1 QC, Vocab Alignment, Canonical Standardization & All 14 Forensic Rules.

Implements:
  - Strict Homo sapiens purity & dual-genome xenograft filtering (GRCh38/mm10, ENSG/ENSMUSG, case check)
  - Exact 20,273-gene CellGemma vocabulary alignment + log1p_CP10K normalization (X) + raw counts layer
  - Canonical v3.1 + v2-compatible obs schema (patient_id, sample_id, cohort_id, loco_group, disease,
    car_target, costim_domain, compartment_type, timepoint_group, perturbation_name, perturbation_bucket,
    is_clinical, is_healthy_donor, is_ex_vivo, exclude_from_baseline_mil, split_v3_1, etc.)
  - Explicit enforcement & audit receipts for ALL forensic catches (#229/#231/#232)
"""

from __future__ import annotations

import json
import re
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from v3_1_cohort_specs import (
    ALL_TEST_LOCO_V3_1,
    GSE179767_HTO_MAP,
    SCHEMA_VERSION_V3_1,
    V3_1_CAR_CONSTRUCT_CONTROLS,
    V3_1_CLINICAL_METADATA_OVERRIDES,
    V3_1_DUAL_POLARITY_COHORTS,
    V3_1_EXACT_GSM_MAP,
    V3_1_EXTRA_CONTROL_TOKENS,
    V3_1_GOF_COHORTS,
    V3_1_LOCO_GROUP_MAP,
    V3_1_DEFAULT_TIMEPOINT,
    extract_gsm_id,
    infer_v3_1_donor_from_sample,
    infer_v3_1_sample_perturbation,
    normalize_v3_1_perturbation_name,
)
from v3_1_readers import detect_expression_scale, to_csr_float32

ENSEMBL_RE = re.compile(r"^ENSG\d+(\.\d+)?$", re.IGNORECASE)
ENSMUSG_RE = re.compile(r"^ENSMUSG\d+(\.\d+)?$", re.IGNORECASE)
MOUSE_TITLE_RE = re.compile(r"^[A-Z][a-z][a-z0-9\-]{1,}$")

HGNC_ALIASES: dict[str, str] = {
    "BCMA": "TNFRSF17", "CD269": "TNFRSF17", "PD1": "PDCD1", "PD-1": "PDCD1",
    "PDL1": "CD274", "TIM3": "HAVCR2", "4-1BB": "TNFRSF9", "41BB": "TNFRSF9",
    "OX40": "TNFRSF4", "CD3Z": "CD247", "CD39": "ENTPD1", "CD62L": "SELL",
    "CD127": "IL7R", "CD138": "SDC1", "CD20": "MS4A1", "HER2": "ERBB2",
    "B7H3": "CD276", "B7-H3": "CD276", "CS1": "SLAMF7", "IL8": "CXCL8",
    "H2AFZ": "H2AZ1", "H3F3B": "H3-3B", "H3F3A": "H3-3A", "FAM46C": "TENT5C",
    "MLL2": "KMT2D", "MLL3": "KMT2C", "C10ORF54": "VSIR", "VISTA": "VSIR",
}

CONTROL_TOKENS: frozenset[str] = frozenset(
    {
        "NT", "NTC", "NT_CTRL", "NON-TARGETING", "NONTARGETING", "NON_TARGETING",
        "NO-TARGET", "NO_TARGET", "SAFE", "SAFE_HARBOR", "INTERGENIC", "AAVS1",
        "CTRL", "CONTROL", "DMSO", "PBS", "UNSTIM", "UNSTIMULATED", "REST",
        "RESTING", "BASAL", "VEHICLE", "VEH", "NEG", "NEGATIVE", "MOCK", "WT",
        "EMPTY", "EV", "NGFR", "TNGFR", "GFP", "UTD", "UNTRANSDUCED", "SCRAMBLE",
        "UNTREATED", "UNPERTURBED", "MEDIA", "MEDIUM",
    }
) | V3_1_EXTRA_CONTROL_TOKENS

GSE322796_HEALTHY_GSMS: frozenset[str] = frozenset(f"GSM{n}" for n in range(9558952, 9558963))
GSE295634_DECITABINE_GSMS: frozenset[str] = frozenset(f"GSM{n}" for n in range(9615706, 9615716))

VALID_TIMEPOINTS = {"pre", "infusion", "cd19_stim", "early_post", "d28", "m3", "late_post", "relapse", "in_vitro", "unknown"}


def canonicalize_gene(raw_sym: str, alias_map: dict[str, str]) -> str:
    s = str(raw_sym).strip()
    if ENSMUSG_RE.match(s):
        return ""
    u = s.upper()
    if u.startswith(("MM10_", "MM10-", "MM39_", "MM39-", "MOUSE_", "MOUSE-")):
        return ""
    for pref in ("GRCH38_", "GRCH38-", "HG38_", "HG38-", "HG19_", "HG19-", "HUMAN_", "HUMAN-"):
        if u.startswith(pref):
            u = u[len(pref) :]
            break
    if u.startswith("ENSG") and "." in u:
        u = u.split(".", 1)[0]
    return alias_map.get(u, u)


def pick_obs_col(obs: pd.DataFrame, candidates: tuple[str, ...], prefer_multi: bool = False) -> pd.Series | None:
    low_map = {c.lower(): c for c in obs.columns}
    first: pd.Series | None = None
    for cand in candidates:
        if cand.lower() in low_map:
            ser = obs[low_map[cand.lower()]]
            valid = ser.dropna().astype(str).str.strip()
            valid = valid[~valid.str.lower().isin(["", "na", "nan", "none", "unknown"])]
            if valid.empty:
                continue
            if first is None:
                first = ser
            if not prefer_multi or valid.nunique() > 1:
                return ser
    return first


def map_timepoint(raw_val: str, cohort_id: str = "") -> str:
    s0 = str(raw_val).strip()
    if s0 in VALID_TIMEPOINTS:
        return s0
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s0).lower()
    if not s or s in ("na", "nan", "none"):
        return "unknown"
    tok = re.sub(r"[_-]+", " ", s)
    if cohort_id == "GSE223071":
        if "repeated" in tok or "killing" in tok or "challeng" in tok:
            return "in_vitro"
        if "pre" in tok and "infusion" in tok:
            return "infusion"
        if "post" in tok and "infusion" in tok:
            return "early_post"
    if cohort_id == "GSE266486":
        if s0.lower() in ("bag", "product") or re.search(r"\b(bag|product)\b", tok):
            return "infusion"
        if s0.lower() in ("carpos", "carneg", "tcells") or re.search(r"\b(car\s*pos|car\s*neg|t\s*cells)\b", tok):
            return "early_post"
        if s0.lower() == "pbmc" or re.search(r"\bpbmc\b", tok):
            return "unknown"
    if cohort_id == "GSE283144":
        if "aphnb" in s0.lower() or "aph" in tok:
            return "pre"
        if re.search(r"p22(?:48|49|64)", s0.lower()):
            return "late_post"
    if cohort_id == "GSE311890":
        sl = s0.lower()
        if sl == "p" or "peak" in tok:
            return "early_post"
        if sl == "9" or "9yr" in sl or "yr9" in sl:
            return "late_post"
    if cohort_id == "GSE296419":
        sl = s0.lower()
        m_pd = re.search(r"p\d+[_\-]?d(\d+)", sl)
        if m_pd:
            d = int(m_pd.group(1))
            if d == 0:
                return "pre"
            if d <= 20:
                return "early_post"
            if d <= 35:
                return "d28"
            return "late_post"
        if re.search(r"(?:^|[_\-\s])(ip[_\-]?p\d+|p\d+[_\-]?ip)\b", sl):
            return "infusion"
    if re.search(r"\b(eop|end of production|infusion product|car product|bag|d0 ip)\b", tok):
        return "infusion"
    if re.search(r"\b(pre infusion|preinfusion|pre|baseline|screen\w*|apheresis|aph\d+|leukapheresis|d0|day 0|day0|t0)\b", tok):
        return "pre"
    if re.search(r"\b(relaps\w*|progress\w*|recur\w*|pd)\b", tok):
        return "relapse"
    if re.search(r"\b(late post|m6|m12|month 6|month 12|year ?\d|yr|d5[0-9]|d6\d|d9\d|d1\d\d|d2\d\d)\b", tok):
        return "late_post"
    if re.search(r"\b(m3|month 3|3 months|3mo)\b", tok):
        return "m3"
    if re.search(r"\b(d2[1-9]|d3[0-5]|day ?(?:2[1-9]|3[0-5])|m1|month 1|w4|wk4)\b", tok):
        return "d28"
    if re.search(r"\b(d0?[1-9]|d1\d|d20|day ?(?:0?[1-9]|1\d|20)|w1|w2|w3|peak|early|early post)\b", tok):
        return "early_post"
    if re.search(r"\b(infusion|ip)\b", tok) and not re.search(r"\b(post|after)\b", tok):
        return "infusion"
    if re.search(r"\b(in vitro|vitro|culture)\b", tok):
        return "in_vitro"
    if re.search(r"\b(post\d*|after|remission|timepoint\d+)\b", tok):
        return "early_post" if "timepoint1" in tok else "late_post"
    return "unknown"


def map_compartment_type(raw_val: str, timepoint: str, default_comp: str, cohort_id: str) -> str:
    if cohort_id == "GSE306092":
        return "ex_vivo_spheroid"
    s = re.sub(r"[_\-\s]+", " ", str(raw_val or "").strip().lower())
    if "ex vivo" in s or "pdls" in s or "spheroid" in s:
        return "ex_vivo_spheroid"
    if timepoint == "in_vitro":
        return "in_vitro"
    if timepoint == "infusion" or re.search(r"\b(ip|infusion product|bag|eop|product)\b", s):
        return "IP"
    if re.search(r"\b(csf|cerebrospinal)\b", s):
        return "CSF"
    if re.search(r"\b(bmmc|bm\d*|bone marrow|marrow)\b", s):
        return "BMMC"
    if re.search(r"\b(pbmc|blood|apheresis|aphnb|aph\d+|peripheral)\b", s):
        return "PBMC"
    if re.search(r"\b(colon|biopsy|tumor|bx|til|ln\d*|lymph node|spleen)\b", s):
        return "Tumor_Biopsy"
    if re.search(r"\b(in vitro|vitro)\b", s):
        return "in_vitro"
    return default_comp or "unknown"


def map_costim_domain(raw_val: str, default_costim: str) -> str:
    s = str(raw_val or "").strip().lower()
    if "axi" in s or "cd28" in s or "28z" in s:
        return "CD28z"
    if "tisa" in s or "ide" in s or "cilta" in s or "4-1bb" in s or "41bb" in s or "bbz" in s or "ctl019" in s or "cart19" in s or "cart22" in s:
        return "4-1BBz"
    if "il15" in s or "il-15" in s:
        return "IL15_armored"
    if "dual" in s or "bicis" in s:
        return "dual"
    if s in ("none", "tce", "bispecific"):
        return "none"
    d = str(default_costim or "other").strip()
    if d in ("CD28z", "4-1BBz", "dual", "IL15_armored", "1st_gen", "none", "other"):
        return d
    if "4-1bb" in d.lower():
        return "4-1BBz"
    if "cd28" in d.lower():
        return "CD28z"
    return "other"


def map_response(raw_val: str) -> str:
    s = str(raw_val or "").strip().upper()
    if not s or s in ("NA", "NAN", "NONE", "UNKNOWN"):
        return "NA"
    tok = re.sub(r"[_\-/()]+", " ", s).strip()
    if re.search(r"\b(NR|SD|PD|NON ?RESP\w*|NON ?CR|NO ?RESP\w*|PROGR\w*|REFRACT\w*|RELAPS\w*|FAIL\w*)\b", tok):
        return "NR"
    if re.search(r"\b(CR|CRI|SCR|MRD ?NEG\w*|COMPLETE ?RESP\w*|COMPLETE ?REMISSION)\b", tok):
        return "CR"
    if re.search(r"\b(VGPR|PR|PARTIAL ?RESP\w*)\b", tok):
        return "PR"
    if re.search(r"\b(R|RESP|RESPONDER|LTR|DURABLE|REMISSION)\b", tok):
        return "RESP"
    return "NA"


def map_cell_type_coarse(raw_val: str) -> str:
    tok = re.sub(r"[\s/_-]+", " ", str(raw_val or "").strip().lower()).strip()
    if not tok or tok in ("na", "nan", "none", "unknown", "doublet", "doublets"):
        return "Other"
    if re.search(r"\b(plasma|plasmablast|myeloma|mm cell)\b", tok):
        return "Tumor_Plasma"
    if re.search(r"\b(malignant b|dlbcl|b all|cll|leukemia|lymphoma|nalm6|k562)\b", tok):
        return "Tumor_B"
    if re.search(r"\b(tumor|malignant|cancer|glioma|gbm|neuroblastoma|ovarian|jhos2|pdc\d)\b", tok):
        return "Tumor_Solid"
    if re.search(r"\b(car nk|carnk)\b", tok):
        return "NK_CAR_NK"
    if re.search(r"\b(car m|carm)\b", tok):
        return "Myeloid_Macrophage"
    if re.search(r"\b(car t|cart|car\+|carpos)\b", tok):
        return "CAR_T"
    if re.search(r"\b(nkt|treg|gdt|mait|cycling t|prolif|dnt)\b", tok):
        return "T_Other"
    if re.search(r"\bcd8\b|cd8\+", tok):
        return "CD8_T"
    if re.search(r"\bcd4\b|cd4\+", tok):
        return "CD4_T"
    if re.search(r"\b(t cell|tcell|t cells|t)\b", tok):
        return "T_Other"
    if re.search(r"\b(nk|natural killer)\b", tok):
        return "NK_CAR_NK"
    if re.search(r"\b(macrophage|monocyte|mono|myeloid|microglia|dc|dendritic)\b", tok):
        return "Myeloid_Macrophage"
    if re.search(r"\b(msc|stroma|fibroblast|endothelial)\b", tok):
        return "Stromal_MSC"
    if re.search(r"\b(b|b cell|b cells)\b", tok):
        return "B_Normal"
    return "Other"


def marker_fallback_cell_types(X_log1p: sp.csr_matrix, vocab_to_idx: dict[str, int], modality: str, disease: str) -> list[str]:
    if modality == "tumor_line":
        return ["Tumor_Plasma" if disease.upper() == "MM" else ("Tumor_B" if disease.upper() in ("B_ALL", "DLBCL", "CLL") else "Tumor_Solid")] * X_log1p.shape[0]
    if modality == "CAR_M":
        return ["Myeloid_Macrophage"] * X_log1p.shape[0]

    def _sc(gs: list[str]) -> np.ndarray:
        idx = [vocab_to_idx[g] for g in gs if g in vocab_to_idx]
        return np.asarray(X_log1p[:, idx].mean(axis=1)).ravel() if idx else np.zeros(X_log1p.shape[0], dtype=np.float32)

    scores = np.vstack([
        _sc(["CD3D", "CD3E", "CD8A", "CD8B"]),
        _sc(["CD3D", "CD3E", "CD4", "IL7R"]),
        _sc(["NCAM1", "KLRD1", "GNLY", "NKG7"]) - _sc(["CD3D", "CD3E"]),
        _sc(["SDC1", "TNFRSF17", "MZB1", "XBP1"]),
        _sc(["MS4A1", "CD19", "CD79A", "CD79B"]),
        _sc(["LYZ", "CD14", "FCGR3A", "S100A8", "CD68"]),
        _sc(["COL1A1", "COL1A2", "DCN", "CXCL12"]),
    ])
    labels = ["CD8_T", "CD4_T", "NK_CAR_NK", "Tumor_Plasma", "B_Normal", "Myeloid_Macrophage", "Stromal_MSC"]
    if modality in ("CAR_T", "CAR_T_allogeneic"):
        labels[0] = labels[1] = "CAR_T"
    elif modality == "CAR_NK":
        labels[2] = "NK_CAR_NK"
    bi, bv = np.argmax(scores, axis=0), np.max(scores, axis=0)
    return [labels[i] if bv[c] >= 0.35 else "Other" for c, i in enumerate(bi)]


def route_perturbation_bucket(ptype: str, is_clinical: bool, cohort_id: str) -> str:
    pt = str(ptype or "").strip().lower()
    if pt == "clinical_car" or (is_clinical and pt not in ("drug", "cytokine", "chronic_stim", "crispr_ko", "crispr_i", "crispr_a", "crispr_ki", "orf_oe", "car_construct", "crispr_combo")):
        return "clinical_car"
    if pt in ("crispr_a", "crispr_ki", "orf_oe"):
        return "crispr_gof"
    if pt in ("crispr_ko", "crispr_i", "crispr_combo", "tumor_sensitization"):
        return "crispr_lof"
    if pt == "car_construct":
        return "car_construct"
    if pt in ("drug", "cytokine", "chronic_stim"):
        return "cytokine_drug"
    if cohort_id in V3_1_GOF_COHORTS:
        return "crispr_gof"
    return "unknown"


def _normalize_pert_generic(raw_pn: str, cohort_id: str, ptype: str, vocab_set: set[str], alias_map: dict[str, str]) -> str:
    s = normalize_v3_1_perturbation_name(raw_pn, cohort_id)
    if not s or s.lower() in ("nan", "none", "na", "unknown", "multi", "multiplet", "unassigned", "multi_guide", "doublet"):
        return "UNKNOWN"
    if "|" in s or ";" in s:
        return "UNKNOWN"
    u = s.upper()
    if u in CONTROL_TOKENS or any(u.startswith(p) for p in ("NTC", "NON-TARGET", "NONTARGET", "NON_TARGET", "SAFE_", "INTERGENIC", "NO-TARGET", "NO_TARGET")):
        return "NT_CTRL"
    if re.match(r"^NT[_\-.]?G?\d+$", u):
        return "NT_CTRL"
    if ptype in ("crispr_ko", "crispr_i", "crispr_a", "crispr_ki", "orf_oe", "crispr_combo"):
        exact = canonicalize_gene(u, alias_map)
        if exact in vocab_set:
            return exact
        cand = re.sub(r"(?:[_\-.](?:sg|g|guide|cr|lib|rep|v)?\d+|g\d+)$", "", u, flags=re.IGNORECASE)
        if cand in CONTROL_TOKENS or cand.startswith(("NTC", "NON-TARGET", "NONTARGET", "INTERGENIC")):
            return "NT_CTRL"
        canon = canonicalize_gene(cand, alias_map)
        if canon in vocab_set:
            return canon
    return s


def align_and_standardize_v3_1(
    adata: ad.AnnData,
    cohort_id: str,
    vocab_genes: list[str],
    vocab_sha256: str,
    alias_map: dict[str, str],
    catalog_meta: dict[str, Any],
    source_files: list[str],
    in_dir_meta_log: list[dict[str, Any]],
    min_genes: int = 200,
    max_genes: int = 12000,
    min_counts: float = 500.0,
    max_mt_pct: float = 20.0,
    min_human_umi_frac: float = 0.95,
) -> tuple[ad.AnnData, dict[str, Any]]:
    """QC-filters, aligns to 20,273-gene vocab, normalizes to log1p_CP10K, and applies all 14 v3.1 forensic rules."""
    # Apply authoritative forensic metadata overrides (#229/#231) strictly on top of catalog_meta
    meta = dict(catalog_meta)
    if cohort_id in V3_1_CLINICAL_METADATA_OVERRIDES:
        meta.update(V3_1_CLINICAL_METADATA_OVERRIDES[cohort_id])

    X_in = to_csr_float32(adata.X)
    raw_var_names = [str(g).strip() for g in adata.var_names]
    vocab_set = set(vocab_genes)
    if raw_var_names and sum(1 for g in raw_var_names[:1000] if ENSEMBL_RE.match(g)) / min(len(raw_var_names), 1000) > 0.5:
        lv = {c.lower(): c for c in adata.var.columns}
        for sc in ("feature_name", "gene_symbols", "gene_symbol", "gene_name", "symbol", "hgnc_symbol"):
            if sc in lv:
                prom = adata.var[lv[sc]].astype(str).str.strip().tolist()
                if any(not ENSEMBL_RE.match(x) and x not in ("", "nan", "None") for x in prom[:500]):
                    raw_var_names = [p if p not in ("", "nan", "None") else o for p, o in zip(prom, raw_var_names)]
                    break

    scale_info = detect_expression_scale(X_in)
    if scale_info["scale"] == "scaled_negative":
        raise ValueError(f"{cohort_id}: negative/scaled matrix detected (min={scale_info['min']}).")

    # Strict Homo sapiens purity & xenograft dual-genome filtering
    mm_pref = np.array([g.upper().startswith(("MM10_", "MM10-", "MM39_", "MM39-", "MOUSE_", "MOUSE-")) or bool(ENSMUSG_RE.match(g)) for g in raw_var_names], dtype=bool)
    hs_pref = np.array([g.upper().startswith(("GRCH38_", "GRCH38-", "HG38_", "HG38-", "HG19_", "HG19-", "HUMAN_", "HUMAN-")) or bool(ENSEMBL_RE.match(g)) for g in raw_var_names], dtype=bool)
    title_mm = np.zeros(len(raw_var_names), dtype=bool)
    upper_hs = np.zeros(len(raw_var_names), dtype=bool)
    if not (mm_pref.any() and hs_pref.any()):
        ru = {g for g in raw_var_names if g == g.upper() and g in vocab_set}
        if len(ru) >= 500 and sum(1 for g in raw_var_names if MOUSE_TITLE_RE.match(g) and g.upper() in ru) >= 500:
            title_mm = np.array([bool(MOUSE_TITLE_RE.match(g)) and g.upper() in vocab_set for g in raw_var_names], dtype=bool)
            upper_hs = np.array([g == g.upper() and g in vocab_set for g in raw_var_names], dtype=bool)
    mm_mask, hs_mask = mm_pref | title_mm, hs_pref | upper_hs

    if len(raw_var_names) > 0 and sum(1 for g in raw_var_names if ENSMUSG_RE.match(g)) / len(raw_var_names) > 0.50:
        raise ValueError(f"{cohort_id}: Mus musculus ENSMUSG matrix rejected.")

    human_keep = np.ones(X_in.shape[0], dtype=bool)
    dual_info: dict[str, Any] = {"is_dual_genome": False}
    if mm_mask.any() and hs_mask.any():
        hsu = np.asarray(X_in[:, hs_mask].sum(axis=1)).ravel().astype(np.float64)
        mmu = np.asarray(X_in[:, mm_mask].sum(axis=1)).ravel().astype(np.float64)
        human_keep = (hsu / np.maximum(hsu + mmu, 1e-6)) >= float(min_human_umi_frac)
        dual_info = {"is_dual_genome": True, "n_mouse_genes_excluded": int(mm_mask.sum()), "n_cells_human": int(human_keep.sum()), "n_cells_before": int(X_in.shape[0])}

    # QC filtering
    mt_mask = np.array([(not mm_mask[i]) and canonicalize_gene(g, alias_map).startswith("MT-") for i, g in enumerate(raw_var_names)], dtype=bool)
    n_genes_vec = np.asarray((X_in > 0).sum(axis=1)).ravel().astype(np.int32)
    if scale_info["scale"] == "already_log_normalized":
        lin = X_in.copy()
        lin.data = np.expm1(np.clip(lin.data, 0.0, 15.0))
        tot_cnt = np.asarray(lin.sum(axis=1)).ravel().astype(np.float32)
        mt_cnt = np.asarray(lin[:, mt_mask].sum(axis=1)).ravel() if mt_mask.any() else np.zeros(X_in.shape[0])
    else:
        tot_cnt = np.asarray(X_in.sum(axis=1)).ravel().astype(np.float32)
        mt_cnt = np.asarray(X_in[:, mt_mask].sum(axis=1)).ravel() if mt_mask.any() else np.zeros(X_in.shape[0])
    pct_mt = (100.0 * mt_cnt / np.maximum(tot_cnt, 1e-6)).astype(np.float32)

    qc_keep = human_keep & (n_genes_vec >= min_genes) & (n_genes_vec <= max_genes) & (tot_cnt >= min_counts) & (pct_mt <= max_mt_pct)
    n_before = int(X_in.shape[0])
    if int(qc_keep.sum()) == 0:
        raise RuntimeError(f"{cohort_id}: QC filtered out 100% of {n_before} cells.")
    X_qc = X_in[qc_keep, :]
    obs_qc = adata.obs.iloc[np.where(qc_keep)[0]].copy()
    ng_qc, tc_qc, mt_qc = n_genes_vec[qc_keep], tot_cnt[qc_keep], pct_mt[qc_keep]

    # Vocab projection + log1p_CP10K normalization
    v2i = {g: i for i, g in enumerate(vocab_genes)}
    n_vocab = len(vocab_genes)
    src_c, dst_c = [], []
    meas = np.zeros(n_vocab, dtype=bool)
    orig_sym = [""] * n_vocab
    for ci, rs in enumerate(raw_var_names):
        if mm_mask[ci]:
            continue
        cg = canonicalize_gene(rs, alias_map)
        if cg and cg in v2i:
            vi = v2i[cg]
            src_c.append(ci)
            dst_c.append(vi)
            if not meas[vi]:
                meas[vi] = True
                orig_sym[vi] = rs
    if int(meas.sum()) < 500:
        raise ValueError(f"{cohort_id}: only {int(meas.sum())} genes mapped to 20,273-gene human vocab (targeted panel?).")

    proj = sp.csr_matrix((np.ones(len(src_c), dtype=np.float32), (src_c, dst_c)), shape=(len(raw_var_names), n_vocab), dtype=np.float32)
    if scale_info["scale"] == "raw_counts":
        X_counts = (X_qc @ proj).tocsr().astype(np.float32)
        ls = np.asarray(X_counts.sum(axis=1)).ravel()
        X_norm = (sp.diags(np.where(ls > 0, 1e4 / np.maximum(ls, 1e-8), 0.0).astype(np.float32)) @ X_counts).tocsr().astype(np.float32)
        X_norm.data = np.log1p(np.maximum(X_norm.data, 0.0))
        has_raw, norm_note = True, "raw_counts_to_log1p_CP10K"
    else:
        X_tmp = X_qc.copy()
        if scale_info["scale"] == "already_log_normalized":
            X_tmp.data = np.expm1(np.clip(X_tmp.data, 0.0, 15.0))
        X_lin = (X_tmp @ proj).tocsr().astype(np.float32)
        ls = np.asarray(X_lin.sum(axis=1)).ravel()
        X_norm = (sp.diags(np.where(ls > 0, 1e4 / np.maximum(ls, 1e-8), 0.0).astype(np.float32)) @ X_lin).tocsr().astype(np.float32)
        X_norm.data = np.log1p(np.maximum(X_norm.data, 0.0))
        X_counts = sp.csr_matrix(X_norm.shape, dtype=np.float32)
        has_raw, norm_note = False, f"{scale_info['scale']}_rescaled_to_log1p_CP10K"

    # Build canonical v3.1 + v2-compatible obs DataFrame + enforce all 14 forensic rules
    n_out = X_norm.shape[0]
    raw_cids = obs_qc.index.astype(str).tolist()
    cids = [c if c.startswith(f"{cohort_id}__") else f"{cohort_id}__{c}" for c in raw_cids]
    std = pd.DataFrame(index=pd.Index(cids, name="cell_id"))
    if not std.index.is_unique:
        std.index = pd.Index([f"{c}_{i}" for i, c in enumerate(cids)], name="cell_id")

    is_clinical = str(meta.get("_catalog_kind") or ("clinical" if not meta.get("perturbation_type") else "perturb")).lower() == "clinical"
    loco_group = str(V3_1_LOCO_GROUP_MAP.get(cohort_id) or meta.get("loco_group") or cohort_id)
    split_v3_1 = "test_loco" if cohort_id in ALL_TEST_LOCO_V3_1 else str(meta.get("split_role") or "train")
    if split_v3_1 not in ("train", "test_loco"):
        split_v3_1 = "test_loco" if "loco" in split_v3_1.lower() else "train"

    raw_sids = obs_qc["raw_sample_id"].astype(str).tolist() if "raw_sample_id" in obs_qc.columns else [cohort_id] * n_out
    raw_bcs = obs_qc["raw_barcode"].astype(str).tolist() if "raw_barcode" in obs_qc.columns else raw_cids

    # Resolve patient_id & sample_id (authoritative patient columns never overridden by orig.ident!)
    pid_col = pick_obs_col(obs_qc, ("UPN", "patient_number", "donor_assign", "patient_id", "patient"), prefer_multi=True)
    if pid_col is None:
        pid_col = pick_obs_col(obs_qc, ("donor_id", "donor", "subject_id", "model", "orig.ident"), prefer_multi=True)
    raw_pids: list[str] = []
    if cohort_id == "GSE311890":
        raw_pids = ["Patient_21"] * n_out
    elif cohort_id == "GSE283144":
        raw_pids = ["P1"] * n_out
    elif cohort_id == "GSE288357":
        raw_pids = [(bc.split("/", 1)[1].strip() if "/" in bc else "P0") for bc in raw_bcs]
    elif cohort_id == "GSE224915":
        raw_pids = [(m.group(1).lower() if (m := re.search(r"(patient\d+)", bc, re.IGNORECASE)) else "patient0") for bc in raw_bcs]
    elif cohort_id == "GSE294601":
        sg_vals = obs_qc["sample_geo"].astype(str).tolist() if "sample_geo" in obs_qc.columns else [""] * n_out
        raw_pids = [
            (m.group(1).upper() if (m := re.search(r"(CLEAR\d+)", sg, re.IGNORECASE) or re.search(r"(CLEAR\d+)", s, re.IGNORECASE)) else "CLEAR0")
            for sg, s in zip(sg_vals, raw_sids)
        ]
    elif cohort_id == "GSE111014":
        raw_pids = [(m.group(1).upper() if (m := re.search(r"(CLL\d+)", bc, re.IGNORECASE)) else "CLL0") for bc in raw_bcs]
    elif cohort_id == "GSE297676" and "orig.ident" in obs_qc.columns:
        raw_pids = obs_qc["orig.ident"].astype(str).str.strip().tolist()
    elif pid_col is not None and cohort_id not in ("GSE217245", "GSE301286", "GSE354023", "GSE252998", "GSE313971", "GSE349791", "GSE288434", "GSE249316", "GSE218985"):
        raw_pids = [
            (re.sub(r"\s+", "_", str(v).strip()) if pd.notna(v) and str(v).strip().lower() not in ("", "nan", "none") else "UNASSIGNED")
            for v in pid_col
        ]
    else:
        for s in raw_sids:
            inf = infer_v3_1_donor_from_sample(s, cohort_id)
            raw_pids.append(inf or (re.sub(r"^GSM\d+[_\-]", "", s, flags=re.IGNORECASE).split("_")[0] or "P0"))

    sid_col = pick_obs_col(obs_qc, ("sample_id", "formatted_sample_name", "sample", "orig.ident", "raw_sample_id"), prefer_multi=True)
    if sid_col is not None:
        raw_sid_vals = []
        for i, v in enumerate(sid_col):
            sv = "" if pd.isna(v) else re.sub(r"\s+", "_", str(v).strip())
            if not sv or sv.lower() in ("none", "nan", "na"):
                sv = raw_sids[i]
            raw_sid_vals.append(sv or "S0")
    else:
        raw_sid_vals = raw_sids
    if cohort_id == "GSE288357":
        raw_sid_vals = list(raw_pids)

    std["cohort_id"] = cohort_id
    std["patient_id"] = [v if v.startswith(f"{cohort_id}__") else f"{cohort_id}__{v}" for v in raw_pids]
    std["sample_id"] = [v if v.startswith(f"{cohort_id}__") else f"{cohort_id}__{v}" for v in raw_sid_vals]
    std["loco_group"] = loco_group
    std["split_v3_1"] = split_v3_1
    std["split_role"] = split_v3_1
    std["is_clinical"] = bool(is_clinical)

    # Disease, modality, car_target, costim_domain
    def_dis = str(meta.get("disease") or "unknown").strip()
    def_mod = str(meta.get("modality") or ("CAR_T" if is_clinical else "primary_T")).strip()
    def_tgt = str(meta.get("car_target") or "UNKNOWN").strip().upper()
    def_costim = map_costim_domain(str(meta.get("costim_domain") or "other"), "other")

    dis_list = [def_dis] * n_out
    mod_list = [def_mod] * n_out
    tgt_list = [def_tgt] * n_out
    costim_list = [def_costim] * n_out
    if cohort_id == "GSE297676" and "Products" in obs_qc.columns:
        costim_list = [map_costim_domain(v, def_costim) for v in obs_qc["Products"].astype(str)]
    elif cohort_id == "GSE345979":
        tgt_list = ["BCMA" if "allo715" in s.lower() else "CD19" for s in raw_sids]
        dis_list = ["MM" if "allo715" in s.lower() else "LBCL" for s in raw_sids]
    elif cohort_id == "GSE217245":
        for i, (s, p) in enumerate(zip(raw_sids, raw_pids)):
            if p.upper().startswith("CART") or "cart" in s.lower():
                mod_list[i], tgt_list[i], costim_list[i] = "CAR_T", "BCMA", "4-1BBz"
            else:
                mod_list[i], tgt_list[i], costim_list[i] = "Bispecific_TCE", "BCMA_and_GPRC5D", "none"

    std["disease"] = dis_list
    std["modality"] = mod_list
    std["car_target"] = tgt_list
    std["costim_domain"] = costim_list

    # Timepoint & compartment_type
    def_tp = V3_1_DEFAULT_TIMEPOINT.get(cohort_id) or ("in_vitro" if not is_clinical else "unknown")
    tp_col = pick_obs_col(obs_qc, ("timepoint", "time_point", "sample_title_xlsx", "cell_source", "time", "stage", "visit"))
    tp_list = []
    for i in range(n_out):
        gsm = extract_gsm_id(raw_sids[i])
        gsm_tp = V3_1_EXACT_GSM_MAP.get(cohort_id, {}).get(gsm, {}).get("timepoint", "")
        if gsm_tp:
            tp = gsm_tp
        elif tp_col is not None:
            tp = map_timepoint(str(tp_col.iloc[i]), cohort_id)
            if tp == "unknown":
                tp = map_timepoint(raw_sids[i], cohort_id)
        else:
            tp = map_timepoint(raw_sids[i], cohort_id)
        if cohort_id == "GSE311890" and tp == "unknown":
            tp = map_timepoint(raw_sid_vals[i], cohort_id)
        if cohort_id == "GSE224915" and tp == "unknown":
            tp = map_timepoint(raw_bcs[i], cohort_id)
        if tp == "unknown" and def_tp != "unknown":
            tp = def_tp
        tp_list.append(tp)
    std["timepoint"] = tp_list
    std["timepoint_group"] = tp_list

    cat_comps = meta.get("compartments")
    def_comp = str(meta.get("compartment_type") or meta.get("default_compartment") or (cat_comps[0] if isinstance(cat_comps, list) and cat_comps else "unknown"))
    comp_col = pick_obs_col(obs_qc, ("sample_type", "compartment_type", "compartment", "cell_source", "tissue", "origin"))
    comp_list = [
        map_compartment_type(str(comp_col.iloc[i]) if comp_col is not None else raw_sids[i], tp_list[i], def_comp, cohort_id)
        for i in range(n_out)
    ]
    std["compartment_type"] = comp_list
    std["compartment"] = comp_list

    # Forensic boolean flags (healthy donors, ex-vivo PDLS, MIL exclusions, v2 overlap, GSE295634 decitabine pairs)
    is_healthy = np.zeros(n_out, dtype=bool)
    is_ex_vivo = np.full(n_out, bool(cohort_id == "GSE306092" or meta.get("is_ex_vivo_spheroid", False)), dtype=bool)
    excl_mil = np.array(is_ex_vivo, dtype=bool)
    hyg_flags = ["ex_vivo_pdls_excluded_from_clinical_pfs" if cohort_id == "GSE306092" else "none"] * n_out
    overlap_v2 = ["none"] * n_out
    decit_arm = ["clinical_standard"] * n_out

    if cohort_id == "GSE296419":
        p1d0_re = re.compile(str(meta.get("exclude_baseline_pre_sample_regex", r"(?:^|[_\-])P1D0(?:$|[_\-])")), re.IGNORECASE)
        for i, s in enumerate(raw_sids):
            if p1d0_re.search(s) or extract_gsm_id(s) == "GSM8970097":
                excl_mil[i] = True
                hyg_flags[i] = "P1D0_stopcock_contaminated_exclude_baseline_pre"
    elif cohort_id == "GSE322796":
        nv_re = re.compile(r"(?:^|[_\-])(nv\d*|normal|volunteer|healthy)", re.IGNORECASE)
        for i, (s, p) in enumerate(zip(raw_sids, raw_pids)):
            if extract_gsm_id(s) in GSE322796_HEALTHY_GSMS or nv_re.search(s) or nv_re.search(p):
                is_healthy[i] = True
                excl_mil[i] = True
                hyg_flags[i] = "healthy_normal_volunteer_exclude_clinical_mil"
    elif cohort_id == "GSE217245":
        for i, (s, p) in enumerate(zip(raw_sids, raw_pids)):
            if "p1759" in s.lower() or p.upper() == "CART_5" or extract_gsm_id(s) == "GSM6710033":
                excl_mil[i] = True
                overlap_v2[i] = "GSE226335"
                hyg_flags[i] = "CART_5_P1759_overlaps_v2_GSE226335_dedup_mil"
    elif cohort_id == "GSE295634":
        for i, s in enumerate(raw_sids):
            sl = s.lower()
            if "dcart" in sl:
                decit_arm[i] = "dCART_EM"
            elif "cart_em" in sl or extract_gsm_id(s) in GSE295634_DECITABINE_GSMS:
                decit_arm[i] = "CART_EM"

    std["is_healthy_donor"] = is_healthy
    std["is_ex_vivo"] = is_ex_vivo
    std["exclude_from_baseline_mil"] = excl_mil
    std["sample_hygiene_flag"] = hyg_flags
    std["overlap_v2_cohort"] = overlap_v2
    if cohort_id == "GSE295634":
        std["decitabine_arm"] = decit_arm

    # Perturbation name, type & 5-bucket routing (strict anti-leakage guard on clinical cohorts; GSE324824 prior-DMT guard!)
    cat_ptype = str(meta.get("perturbation_type") or ("clinical_car" if is_clinical else "unknown")).strip().lower()
    pnames, ptypes, arms, pbuckets = [], [], [], []
    if is_clinical:
        for i in range(n_out):
            if cohort_id == "GSE295634" and decit_arm[i] == "dCART_EM":
                pnames.append("Decitabine"); ptypes.append("drug"); pbuckets.append("cytokine_drug"); arms.append("decitabine_pair")
            elif cohort_id == "GSE295634" and decit_arm[i] == "CART_EM":
                pnames.append("NT_CTRL"); ptypes.append("control"); pbuckets.append("cytokine_drug"); arms.append("decitabine_pair")
            else:
                pnames.append(f"{tgt_list[i]}_{mod_list[i]}"); ptypes.append("clinical_car"); pbuckets.append("clinical_car"); arms.append(comp_list[i])
    else:
        p_col = pick_obs_col(
            obs_qc,
            ("_crispr_guide_call", "_orf_call", "ki_gene_call", "sm_name", "treatment_group", "treat", "car", "hash.id", "hashing_assignment", "assignment", "_hto_call", "perturbation_name", "gene", "construct"),
            prefer_multi=True,
        )
        ctrl_flag_col = obs_qc["control"] if "control" in obs_qc.columns else None
        for i in range(n_out):
            s_pn, s_pt, s_arm = infer_v3_1_sample_perturbation(raw_sids[i], cohort_id, cat_ptype)
            eff_pt = s_pt or cat_ptype
            raw_v = str(p_col.iloc[i]) if p_col is not None else s_pn
            if cohort_id == "GSE192998":
                bc_s = raw_bcs[i].strip()
                if bc_s.endswith("-1"):
                    raw_v, eff_pt, s_arm = "SNIP_CAR", "car_construct", "SNIP_TIL"
                elif bc_s.endswith("-2"):
                    raw_v, eff_pt, s_arm = "NT_CTRL", "control", "SNIP_TIL"
                else:
                    raw_v, eff_pt, s_arm = "UNKNOWN", "unknown", "SNIP_TIL"
            elif cohort_id == "GSE111014":
                dm = re.search(r"_(d\d+)$", raw_bcs[i], re.IGNORECASE)
                raw_v = "NT_CTRL" if (dm and dm.group(1).lower() == "d0") else "Ibrutinib"
                s_arm = "CLL_PBMC"
            elif cohort_id == "GSE179767" and raw_v.upper() in GSE179767_HTO_MAP:
                raw_v, eff_pt = GSE179767_HTO_MAP[raw_v.upper()]
            elif cohort_id == "GSE279945" and ctrl_flag_col is not None and str(ctrl_flag_col.iloc[i]).strip().lower() in ("true", "1"):
                raw_v = "NT_CTRL"
            elif s_pn and (p_col is None or cohort_id in V3_1_EXACT_GSM_MAP and cohort_id not in V3_1_DUAL_POLARITY_COHORTS):
                raw_v = s_pn
            pn = _normalize_pert_generic(raw_v, cohort_id, eff_pt, vocab_set, alias_map)
            if pn == "UNKNOWN":
                pt_final = "unknown"
            elif pn == "NT_CTRL":
                pt_final = "control"
            else:
                pt_final = eff_pt
            # Arm-consistent bucket (keeps GSE218985 CRISPRa vs CRISPRi controls AND sample-level control GSMs in their true bucket)
            arm_pt = s_pt if (s_pt and s_pt != "control") else cat_ptype
            pb = route_perturbation_bucket(arm_pt if pt_final == "control" else pt_final, False, cohort_id)
            pnames.append(pn); ptypes.append(pt_final); arms.append(s_arm or "default"); pbuckets.append(pb)

    std["perturbation_name"] = pnames
    std["perturbation_type"] = ptypes
    std["perturbation_bucket"] = pbuckets
    std["perturbation_dose_or_construct"] = [str(meta.get("product_name") or meta.get("construct_or_product") or "NA")[:80] if is_clinical else a for a in arms]
    if is_clinical and cohort_id == "GSE295634":
        std["batch_id"] = [f"{p}__decitabine_pair" if d != "clinical_standard" else s for p, d, s in zip(raw_pids, decit_arm, std["sample_id"])]
    else:
        std["batch_id"] = std["sample_id"] if is_clinical else [f"{p}__{a}" for p, a in zip(raw_pids, arms)]
    if "SMILES" in obs_qc.columns or "smiles" in obs_qc.columns:
        sc = "SMILES" if "SMILES" in obs_qc.columns else "smiles"
        std["smiles"] = obs_qc[sc].astype("object").fillna("").astype(str).tolist()

    # Cell types, CAR positivity, clinical response, toxicity, QC
    ct_col = pick_obs_col(obs_qc, ("Major", "cell_type_level3", "level1", "adt_celltype", "CB_CellType_l1", "cell_type_orig", "cell_type", "celltype", "annotation"), prefer_multi=True)
    if ct_col is not None:
        mapped_ct = [map_cell_type_coarse(v) for v in ct_col]
        ct_ok = sum(1 for m in mapped_ct if m != "Other") / max(1, len(mapped_ct)) >= 0.05
        std["cell_type_coarse"] = mapped_ct if ct_ok else marker_fallback_cell_types(X_norm, v2i, def_mod, def_dis)
        ct_src = f"author:{ct_col.name}" if ct_ok else "marker_fallback"
    else:
        std["cell_type_coarse"] = marker_fallback_cell_types(X_norm, v2i, def_mod, def_dis)
        ct_src = "marker_fallback"

    car_pos = ["unknown"] * n_out
    if "_car_feature_umi" in obs_qc.columns:
        car_pos = ["pos" if float(v) > 0 else "neg" for v in obs_qc["_car_feature_umi"].fillna(0.0)]
    elif cohort_id == "GSE297676" and ("axi-cel CAR" in obs_qc.columns or "tisa-cel CAR" in obs_qc.columns):
        ax = obs_qc["axi-cel CAR"].astype(str).tolist() if "axi-cel CAR" in obs_qc.columns else [""] * n_out
        ti = obs_qc["tisa-cel CAR"].astype(str).tolist() if "tisa-cel CAR" in obs_qc.columns else [""] * n_out
        car_pos = ["pos" if (a == "CAR+" or t == "CAR+") else ("neg" if ("CAR-" in (a, t)) else "unknown") for a, t in zip(ax, ti)]
    elif cohort_id == "GSE266486" and "Cell_Source" in obs_qc.columns:
        car_pos = ["pos" if str(v) in ("CARPos", "Bag") else ("neg" if str(v) in ("CARNeg", "TCells") else "unknown") for v in obs_qc["Cell_Source"]]
    elif cohort_id == "GSE246490" and "timepoint" in obs_qc.columns:
        car_pos = ["pos" if ("cart" in str(v).lower() or "infusion" in str(v).lower()) else ("neg" if "carneg" in str(v).lower() else "unknown") for v in obs_qc["timepoint"]]
    elif cohort_id == "GSE294601" and "sample_geo" in obs_qc.columns:
        car_pos = ["pos" if "car_flow_pos" in str(v).lower() else ("neg" if "car_flow_neg" in str(v).lower() else "unknown") for v in obs_qc["sample_geo"]]
    elif (cc := pick_obs_col(obs_qc, ("CAR_Status", "car_positive", "car_status"))) is not None:
        car_pos = ["pos" if str(v).strip().lower() in ("1", "true", "yes", "pos", "car+", "car_pos", "carpos") else ("neg" if str(v).strip().lower() in ("0", "false", "no", "neg", "car-", "car_neg") else "unknown") for v in cc]
    std["car_positive"] = car_pos

    resp_col = pick_obs_col(obs_qc, ("Respond", "clinical_response", "response", "best_response", "outcome"))
    std["clinical_response"] = [map_response(v) for v in resp_col] if (is_clinical and resp_col is not None) else "NA"
    std["pfs_group"] = "NA"
    std["pfs_months"] = np.full(n_out, np.nan, dtype=np.float32)
    std["pfs_event"] = np.full(n_out, -1, dtype=np.int8)
    crs_c = pick_obs_col(obs_qc, ("CRS", "crs_grade", "crs"))
    ic_c = pick_obs_col(obs_qc, ("ICANS", "icans_grade", "icans"))
    std["crs_grade"] = pd.to_numeric(crs_c, errors="coerce").fillna(-1).astype(np.int8).to_numpy() if (is_clinical and crs_c is not None) else np.full(n_out, -1, dtype=np.int8)
    std["icans_grade"] = pd.to_numeric(ic_c, errors="coerce").fillna(-1).astype(np.int8).to_numpy() if (is_clinical and ic_c is not None) else np.full(n_out, -1, dtype=np.int8)
    std["n_genes_by_counts"] = ng_qc.astype(np.int32)
    std["total_counts"] = tc_qc.astype(np.float32)
    std["pct_counts_mt"] = mt_qc.astype(np.float32)

    # Preserve raw metadata preview columns for clinical patient_id dump without bloating h5ad obs
    meta_preview_cols = [c for c in obs_qc.columns if c not in ("raw_barcode", "_car_feature_umi")][:25]

    keep_typed = {"is_clinical", "is_healthy_donor", "is_ex_vivo", "exclude_from_baseline_mil", "pfs_months", "pfs_event", "crs_grade", "icans_grade", "n_genes_by_counts", "total_counts", "pct_counts_mt"}
    for col in std.columns:
        if col not in keep_typed:
            std[col] = std[col].astype("object").fillna("NA").astype(str)

    out_ad = ad.AnnData(
        X=X_norm,
        obs=std,
        var=pd.DataFrame({"measured_in_cohort": meas, "original_symbol": pd.Series(orig_sym, dtype="object").astype(str).to_numpy()}, index=pd.Index(vocab_genes, name="gene_symbol")),
    )
    out_ad.layers["counts"] = X_counts
    out_ad.uns = {
        "schema_version": SCHEMA_VERSION_V3_1,
        "cohort_id": cohort_id,
        "loco_group": loco_group,
        "is_clinical": bool(is_clinical),
        "has_raw_counts": has_raw,
        "normalization": "log1p_CP10K",
        "normalization_note": norm_note,
        "gene_vocab_sha256": vocab_sha256,
        "cell_type_source": ct_src,
        "dual_genome_info": json.dumps(dual_info),
        "in_dir_metadata_joined": json.dumps(in_dir_meta_log),
        "raw_metadata_cols_seen": meta_preview_cols,
        "source_files": [str(s) for s in source_files],
    }

    summary = {
        "cohort_id": cohort_id,
        "is_clinical": bool(is_clinical),
        "loco_group": loco_group,
        "split_v3_1": split_v3_1,
        "n_cells_before_qc": n_before,
        "n_cells_after_qc": int(out_ad.n_obs),
        "n_genes_measured": int(meas.sum()),
        "gene_coverage_pct": round(100.0 * float(meas.sum()) / max(1, n_vocab), 2),
        "n_patients": int(std["patient_id"].nunique()),
        "n_samples": int(std["sample_id"].nunique()),
        "n_healthy_donor_cells": int(is_healthy.sum()),
        "n_ex_vivo_cells": int(is_ex_vivo.sum()),
        "n_excluded_from_baseline_mil": int(excl_mil.sum()),
        "has_raw_counts": has_raw,
        "modalities": std["modality"].value_counts().to_dict(),
        "diseases": std["disease"].value_counts().to_dict(),
        "costim_domains": std["costim_domain"].value_counts().to_dict(),
        "compartment_types": std["compartment_type"].value_counts().to_dict(),
        "timepoint_groups": std["timepoint_group"].value_counts().to_dict(),
        "perturbation_buckets": std["perturbation_bucket"].value_counts().to_dict(),
        "perturbation_types": std["perturbation_type"].value_counts().to_dict(),
        "hygiene_flags": std["sample_hygiene_flag"].value_counts().to_dict(),
        "raw_metadata_cols_seen": meta_preview_cols,
    }
    return out_ad, summary
