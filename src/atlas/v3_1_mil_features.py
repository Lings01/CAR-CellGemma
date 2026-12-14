#!/usr/bin/env python3
"""CAR-CellGemma v3.1 Stream-1 87-Feature Composition Extractor, Multi-Dir Sidecar Merger & LOCO Fold Builder."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from v3_1_corpus_core import (
    ANTIGEN_GENES,
    B_COMPARTMENTS,
    CAR_TARGET_TO_GENES,
    COHORT_COSTIM_DOMAIN_V3_1,
    COMP_STATE_COLS,
    DAYS_PER_MONTH,
    FORBIDDEN_PROMPT_HEADER_RE,
    HALLMARK_ORDER_V3,
    MYELOID_COMPARTMENTS,
    NK_COMPARTMENTS,
    PREAMBLE,
    STROMAL_COMPARTMENTS,
    T_CAR_COMPARTMENTS,
    TUMOR_COMPARTMENTS,
    aggregate_profile,
    sparse_col_mean,
    stable_hash_float,
    top_genes_sentence,
)

LANDMARK_DEFAULT_DAYS: dict[str, float] = {"early_post": 21.0, "d28": 35.0}


def map_response_v3_1(raw_val: Any) -> str:
    if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
        return "NA"
    s = str(raw_val).strip().upper()
    if not s or s in ("NA", "NAN", "NONE", "UNKNOWN", "???", "HEALTHY", "NE", "NOT EVALUABLE"):
        return "NA"
    tok = re.sub(r"[_\-/()]+", " ", s).strip()
    if re.search(r"\b(NR|SD|PD|STABLE ?DISEASE|NON ?RESP\w*|NON ?CR|NO ?RESP\w*|PROGR\w*|REFRACT\w*|RELAPS\w*|FAIL\w*)\b", tok):
        return "NR"
    if re.search(r"\b(CR|CRI|SCR|MRD ?NEG\w*|COMPLETE ?RESP\w*|COMPLETE ?REMISSION)\b", tok) or s in ("MRD-", "MRD-CR"):
        return "CR"
    if re.search(r"\b(VGPR|PR|PARTIAL ?RESP\w*|PARTIAL ?REMISSION)\b", tok):
        return "PR"
    if re.search(r"\b(R|RESP|RESPONDER|LTR|LONG ?TERM ?RESP\w*|DURABLE|LONG ?REMISSION|BCA ?LONG|REMISSION)\b", tok):
        return "RESP"
    return "NA"


def map_pfs_group_v3_1(raw_val: Any) -> str:
    if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
        return "NA"
    s = str(raw_val).strip().lower()
    if not s or s in ("na", "nan", "none", "unknown", "???", "healthy"):
        return "NA"
    tok = re.sub(r"[_\-]+", " ", s)
    if re.search(r"\b(unfavorable|short|non durable|no remission|early relapse|early progress\w*|progress\w*|refract\w*|relaps\w*)\b|<\s*6\s*m", tok) and not re.search(r"\b(no relapse|non relaps\w*|relapse free|progression free)\b", tok):
        return "short"
    if re.search(r"\b(favorable|long|ltr|long term resp\w*|durable|remission|no relapse|non relaps\w*|relapse free|progression free|bca|8 year)\b|>\s*(?:6\s*m|1\s*yr|1\s*year)", tok):
        return "long"
    return "NA"


def normalize_pid_variants(cohort_id: str, raw_pid: str) -> list[str]:
    s = str(raw_pid).strip()
    if not s or s.lower() in ("nan", "none", "na"):
        return []
    core = s.split("__", 1)[1] if s.lower().startswith(f"{cohort_id.lower()}__") else s
    core_u = re.sub(r"\s+", "_", core).upper()
    core_clean = re.sub(r"[\-_]+", "", core_u)
    out = [f"{cohort_id.upper()}__{core_u}", core_u, core_clean]
    m_num = re.match(r"^0*(\d+)$", core_u)
    if m_num:
        n = m_num.group(1)
        out.extend([n, f"P{n}", f"PT{n}", f"PAT{n}", f"PATIENT{n}", f"UPN{n}", f"UPN-{n}", f"{cohort_id.upper()}__{n}"])
    m = re.match(r"^([A-Z]+)[_\-]?0*(\d+)([A-Z]?)$", core_u)
    if m:
        pref, num, suf = m.group(1), m.group(2), m.group(3)
        canon = f"{pref}{num}{suf}"
        out.extend([canon, f"{pref}-{num}{suf}", f"{pref}_{num}{suf}", f"{cohort_id.upper()}__{canon}"])
        if pref in ("PATIENT", "PAT", "PT", "P", "UPN"):
            out.extend([f"P{num}{suf}", f"PT{num}{suf}", f"PAT{num}{suf}", f"PATIENT{num}{suf}", f"UPN{num}{suf}", f"UPN-{num}{suf}"])
            if not suf:
                out.append(num)
    return list(dict.fromkeys(out))


def infer_costim_for_mil(cohort_id: str, pid: str, sample_id: str, obs_costim: str, sidecar_costim: str, sidecar_product: str) -> str:
    if sidecar_costim:
        return sidecar_costim
    if obs_costim in ("CD28z", "4-1BBz", "dual", "IL15_armored", "1st_gen"):
        return obs_costim
    probe = re.sub(r"[_\-]+", " ", f"{sidecar_product} {pid} {sample_id}".lower())
    if re.search(r"\b(axi\d*|axi\s+\d+|axicel|axi\s+cel|yescarta|cd28z)\b", probe):
        return "CD28z"
    if re.search(r"\b(tis\d*|tis\s+\d+|tisacel|tisa\s+cel|kymriah|ctl019|ide\s*cel|cilta\s*cel|ari0002h|4\s*1bbz)\b", probe):
        return "4-1BBz"
    if re.search(r"\b(il15|il\s*15|15\.car|armored)\b", probe):
        return "IL15_armored"
    if obs_costim in ("none", "other"):
        return obs_costim
    return COHORT_COSTIM_DOMAIN_V3_1.get(cohort_id, "other")


def load_multi_dir_survival_sidecars(sidecar_dirs: list[Path], allow_staged: bool = False) -> tuple[dict[str, dict[str, dict[str, Any]]], list[dict[str, Any]]]:
    """Loads top-level verified sidecars across multiple directories (later dirs take precedence; skips subfolders/audit/summary/staged)."""
    by_cohort_key: dict[str, dict[str, dict[str, Any]]] = {}
    file_log: list[dict[str, Any]] = []
    skip_tokens = ("audit", "summary") if allow_staged else ("audit", "summary", "staged")
    for sdir in sidecar_dirs:
        if not sdir.is_dir():
            continue
        files = sorted(
            f for f in sdir.glob("*")
            if f.is_file()
            and f.suffix.lower() in (".csv", ".tsv")
            and not f.name.startswith(".")
            and not any(tok in f.name.lower() for tok in skip_tokens)
        )
        for fp in files:
            sep = "\t" if fp.suffix.lower() == ".tsv" else ","
            try:
                df = pd.read_csv(fp, sep=sep, low_memory=False)
            except Exception as exc:
                file_log.append({"file": str(fp), "status": f"read_error: {exc}", "rows_loaded": 0})
                continue
            if df.empty:
                file_log.append({"file": str(fp), "status": "empty", "rows_loaded": 0})
                continue
            lmap = {str(c).strip().lower(): c for c in df.columns}
            if "patient_id" not in lmap:
                file_log.append({"file": str(fp), "status": "missing_patient_id_col", "rows_loaded": 0})
                continue
            def_cid = re.sub(r"_(?:survival(?:_staged)?|clinical|patient_meta|meta)$", "", fp.stem, flags=re.IGNORECASE)
            cid_col, pid_col = lmap.get("cohort_id"), lmap["patient_id"]
            n_loaded = n_miss = 0

            def _vs(row: pd.Series, k: str) -> str:
                if k not in lmap:
                    return ""
                v = row[lmap[k]]
                if pd.isna(v):
                    return ""
                s = str(v).strip()
                return "" if s.lower() in ("nan", "none", "na") else s

            def _vf(row: pd.Series, k: str) -> float | None:
                if k not in lmap:
                    return None
                v = pd.to_numeric(row[lmap[k]], errors="coerce")
                return float(v) if (pd.notna(v) and math.isfinite(float(v))) else None

            def _v01(row: pd.Series, k: str) -> int:
                fv = _vf(row, k)
                return int(round(fv)) if (fv is not None and int(round(fv)) in (0, 1)) else -1

            def _vg(row: pd.Series, k: str) -> int:
                fv = _vf(row, k)
                return int(round(fv)) if (fv is not None and 0 <= int(round(fv)) <= 5) else -1

            for _, row in df.iterrows():
                cid = _vs(row, "cohort_id") if cid_col else def_cid
                pid_raw = str(row[pid_col]).strip() if pd.notna(row[pid_col]) else ""
                if not cid or not pid_raw or pid_raw.lower() in ("nan", "none"):
                    continue
                scit, surl = _vs(row, "source_citation"), _vs(row, "source_url")
                if not scit or not surl:
                    n_miss += 1
                pfs_m = _vf(row, "pfs_months")
                if pfs_m is None and (pfs_d := _vf(row, "pfs_days")) is not None:
                    pfs_m = pfs_d / DAYS_PER_MONTH
                os_m = _vf(row, "os_months")
                if os_m is None and (os_d := _vf(row, "os_days")) is not None:
                    os_m = os_d / DAYS_PER_MONTH
                efs_m = _vf(row, "efs_months")
                if efs_m is None and (efs_d := _vf(row, "efs_days")) is not None:
                    efs_m = efs_d / DAYS_PER_MONTH
                rec = {
                    "cohort_id": cid, "sidecar_patient_id": pid_raw, "sidecar_file": fp.name, "sidecar_dir": str(sdir),
                    "source_citation": scit, "source_url": surl, "provenance_note": _vs(row, "provenance_note"),
                    "clinical_response": map_response_v3_1(_vs(row, "clinical_response") or _vs(row, "best_response_raw")),
                    "best_response_raw": _vs(row, "best_response_raw") or _vs(row, "clinical_response"),
                    "pfs_months": pfs_m, "pfs_event": _v01(row, "pfs_event"),
                    "os_months": os_m, "os_event": _v01(row, "os_event"),
                    "efs_months": efs_m, "efs_event": _v01(row, "efs_event"),
                    "pfs_group": map_pfs_group_v3_1(_vs(row, "pfs_group")),
                    "crs_grade": _vg(row, "crs_grade"), "icans_grade": _vg(row, "icans_grade"),
                    "product_name": _vs(row, "product_name"), "costim_domain": _vs(row, "costim_domain"),
                    "disease_subtype": _vs(row, "disease_subtype"), "prior_lines": _vf(row, "prior_lines"),
                    "baseline_ldh": _vf(row, "baseline_ldh"), "baseline_crp": _vf(row, "baseline_crp"),
                    "baseline_ferritin": _vf(row, "baseline_ferritin"), "tumor_burden": _vf(row, "tumor_burden"),
                    "age": _vf(row, "age"), "sex": _vs(row, "sex").upper(),
                }
                cmap = by_cohort_key.setdefault(cid, {})
                for k in normalize_pid_variants(cid, pid_raw):
                    cmap[k] = rec
                n_loaded += 1
            file_log.append({"file": str(fp), "status": "ok", "rows_loaded": n_loaded, "rows_missing_provenance": n_miss})
    return by_cohort_key, file_log


def parse_collection_day(sample_id: str) -> float | None:
    s = re.sub(r"[_-]+", " ", str(sample_id).lower())
    if m := re.search(r"\b(?:d|day\s*)0*([1-9]\d{0,2})\b", s):
        val = float(m.group(1))
        if 1.0 <= val <= 400.0:
            return val
    if m := re.search(r"\b([1-9]\d?)\s*(?:wk|w|weeks?)\b|\b(?:wk|w)0*([1-9]\d?)\b", s):
        val = float(m.group(1) or m.group(2)) * 7.0
        if 7.0 <= val <= 400.0:
            return val
    if m := re.search(r"\b([1-9]\d?)\s*(?:mo|months?)\b|\b(?:m)([1-9]\d?)\b", s):
        val = float(m.group(1) or m.group(2)) * DAYS_PER_MONTH
        if 20.0 <= val <= 730.0:
            return val
    return None


def build_counterfactual_prompt(
    car_target: str, modality: str, disease: str, cell_type_coarse: str,
    source_timepoint: str, target_timepoint: str, ctrl_expr: np.ndarray,
    md_vec: np.ndarray, vocab_genes: list[str], source_top_k: int = 1000,
) -> str:
    pname = f"{car_target}_{modality}"
    ptext = f"Treatment: {car_target} {modality} clinical therapy ({pname}; transition: {source_timepoint} to {target_timepoint}; compartment: {cell_type_coarse}; disease: {disease})"
    baseline = np.maximum(0.0, ctrl_expr + md_vec)
    prompt = f"{PREAMBLE}\n\n{ptext}\n\nSource: {top_genes_sentence(ctrl_expr, vocab_genes, source_top_k)}\n\nMean Global prediction: {top_genes_sentence(baseline, vocab_genes, source_top_k)}\nTarget: "
    m = FORBIDDEN_PROMPT_HEADER_RE.search(prompt.split("\n\nSource: ", 1)[0])
    assert m is None, f"Forbidden token '{m.group(0)}' in counterfactual prompt header!"
    return prompt


def compute_stream1_sample_features_v3_1(
    adata: ad.AnnData,
    cell_indices: np.ndarray,
    cts_arr: np.ndarray,
    car_pos_arr: np.ndarray,
    gene_to_idx: dict[str, int],
    measured_mask: np.ndarray,
    hallmark_idx_v3: dict[str, np.ndarray],
    car_target: str,
) -> tuple[dict[str, float], dict[str, Any], np.ndarray, np.ndarray]:
    """Computes EXACT 87 Stream-1 whole-sample features across 100% of QC-passed cells (byte-exact v3 order)."""
    n_tot = int(len(cell_indices))
    X_sub = adata.X[cell_indices, :]
    if sp.issparse(X_sub):
        X_sub = X_sub.tocsr()
    _vi = lambda gl: np.array([gene_to_idx[g] for g in gl if g in gene_to_idx and measured_mask[gene_to_idx[g]]], dtype=np.int32)
    idx_stem, idx_eff = _vi(["TCF7", "LEF1", "CCR7", "SELL", "IL7R", "BACH2"]), _vi(["GZMB", "GZMA", "PRF1", "NKG7", "GNLY", "IFNG", "CX3CR1"])
    idx_exh, idx_treg = _vi(["PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX", "TOX2", "ENTPD1", "CTLA4"]), _vi(["FOXP3", "IL2RA", "IKZF2", "CTLA4", "TIGIT"])
    idx_foxp3, idx_prolif = _vi(["FOXP3", "IKZF2"]), _vi(["MKI67", "TOP2A", "CDK1", "PCNA", "UBE2C", "STMN1"])
    idx_il1b_m, idx_il1b_1 = _vi(["IL1B", "CXCL8", "S100A8", "S100A9", "NLRP3"]), _vi(["IL1B"])
    idx_cd4, idx_cd8 = _vi(["CD4"]), _vi(["CD8A", "CD8B"])

    is_t, is_nk = np.isin(cts_arr, list(T_CAR_COMPARTMENTS)), np.isin(cts_arr, list(NK_COMPARTMENTS))
    is_myel, is_b = np.isin(cts_arr, list(MYELOID_COMPARTMENTS)), np.isin(cts_arr, list(B_COMPARTMENTS))
    is_tumor, is_strom = np.isin(cts_arr, list(TUMOR_COMPARTMENTS)), np.isin(cts_arr, list(STROMAL_COMPARTMENTS))

    counts = {k: 0 for k in COMP_STATE_COLS}
    t_pos = np.flatnonzero(is_t)
    if t_pos.size > 0:
        Xt, ct_t = X_sub[t_pos, :], cts_arr[t_pos]
        s_st, s_ef, s_ex = sparse_col_mean(Xt, idx_stem), sparse_col_mean(Xt, idx_eff), sparse_col_mean(Xt, idx_exh)
        s_tr, s_pr, s_fx = sparse_col_mean(Xt, idx_treg), sparse_col_mean(Xt, idx_prolif), sparse_col_mean(Xt, idx_foxp3)
        m_pr = s_pr >= 0.40
        m_tr = (~m_pr) & (ct_t != "CD8_T") & (s_tr >= 0.35) & (s_fx > 0.0)
        rem = (~m_pr) & (~m_tr)
        counts["frac_T_proliferating"], counts["frac_Treg"] = int(m_pr.sum()), int(m_tr.sum())
        if rem.any():
            st_r, ef_r, ex_r = s_st[rem], s_ef[rem], s_ex[rem]
            q = np.maximum(np.maximum(st_r, ef_r), ex_r) < 0.15
            exh_w = (~q) & (ex_r >= ef_r) & (ex_r > st_r)
            eff_w = (~q) & (~exh_w) & (ef_r >= st_r)
            counts["frac_T_exhausted"], counts["frac_T_effector"], counts["frac_T_stem_memory"] = int(exh_w.sum()), int(eff_w.sum()), int((q | ((~exh_w) & (~eff_w))).sum())

    myel_pos = np.flatnonzero(is_myel)
    if myel_pos.size > 0:
        Xmy = X_sub[myel_pos, :]
        hi = (sparse_col_mean(Xmy, idx_il1b_1) > 0.5) | (sparse_col_mean(Xmy, idx_il1b_m) >= 1.0)
        counts["frac_Myeloid_IL1B_high"], counts["frac_Myeloid_other"] = int(hi.sum()), int((~hi).sum())
    counts["frac_NK"], counts["frac_B_cell"], counts["frac_Malignant_Tumor"], counts["frac_Stromal_MSC"] = int(is_nk.sum()), int(is_b.sum()), int(is_tumor.sum()), int(is_strom.sum())
    counts["frac_Other"] = max(0, n_tot - sum(counts.values()))

    feats: dict[str, float] = {k: round(counts[k] / float(max(1, n_tot)), 6) for k in COMP_STATE_COLS}
    n4a, n8a = int(np.sum(cts_arr == "CD4_T")), int(np.sum(cts_arr == "CD8_T"))
    if (n4a + n8a) >= max(5, int(0.10 * max(1, t_pos.size))):
        n4, n8 = n4a, n8a
    elif t_pos.size > 0:
        v4, v8 = sparse_col_mean(X_sub[t_pos, :], idx_cd4), sparse_col_mean(X_sub[t_pos, :], idx_cd8)
        n4, n8 = int(np.sum((v4 > 0.0) & (v8 <= 0.0))), int(np.sum(v8 > 0.0))
    else:
        n4, n8 = 0, 0
    td = float(max(1, t_pos.size))
    feats["cd4_frac_of_t"] = round(n4 / td, 6) if t_pos.size > 0 else float("nan")
    feats["cd8_frac_of_t"] = round(n8 / td, 6) if t_pos.size > 0 else float("nan")
    feats["log1p_cd4_cd8_ratio"] = round(math.log((n4 + 1.0) / (n8 + 1.0)), 6) if t_pos.size > 0 else 0.0
    ncp, ncn = int(np.sum(car_pos_arr == "pos")), int(np.sum(car_pos_arr == "neg"))
    feats["car_pos_frac"] = round(ncp / float(ncp + ncn), 6) if (ncp + ncn) >= 10 else float("nan")
    feats["has_car_pos_flag"] = 1.0 if (ncp + ncn) >= 10 else 0.0
    feats["log1p_n_total_cells"] = round(math.log1p(n_tot), 6)
    feats["log1p_n_t_cells"] = round(math.log1p(int(t_pos.size)), 6)
    feats["log1p_n_tumor_cells"] = round(math.log1p(int(is_tumor.sum())), 6)
    feats["log1p_n_myeloid_cells"] = round(math.log1p(int(myel_pos.size)), 6)

    tum_pos, b_pos = np.flatnonzero(is_tumor), np.flatnonzero(is_b)
    if tum_pos.size >= 10:
        ag_rows, ag_scope = tum_pos, "tumor"
    elif b_pos.size >= 10 and car_target.upper() in ("CD19", "CD22", "CD19_CD22", "BCMA_CD19", "CD20"):
        ag_rows, ag_scope = b_pos, "b_lineage"
    else:
        ag_rows, ag_scope = np.arange(n_tot, dtype=np.int32), "whole_sample"
    X_ag = X_sub[ag_rows, :]

    def _ag_stats(g: str) -> tuple[float, float, float, float]:
        gi = gene_to_idx.get(g)
        if gi is None or not measured_mask[gi] or ag_rows.size == 0:
            return (float("nan"),) * 4
        cv = X_ag[:, gi]
        arr = np.asarray(cv.toarray() if sp.issparse(cv) else cv, dtype=np.float32).ravel()
        return (round(float(np.mean(arr)), 6), round(float(np.std(arr)), 6), round(float(np.mean(arr > 0.0)), 6), round(float(np.mean(arr < 0.5)), 6))

    ag_cache: dict[str, tuple[float, float, float, float]] = {}
    for ag in ANTIGEN_GENES:
        st = _ag_stats(ag)
        ag_cache[ag] = st
        feats[f"ag_{ag}_mean"], feats[f"ag_{ag}_std"], feats[f"ag_{ag}_pct_pos"], feats[f"ag_{ag}_low_tail_frac"] = st
    p_vals = [ag_cache[pg] if pg in ag_cache else _ag_stats(pg) for pg in CAR_TARGET_TO_GENES.get(car_target.upper(), [])]
    p_valid = [v for v in p_vals if not math.isnan(v[0])]
    for idx_k, suf in enumerate(("mean", "std", "pct_pos", "low_tail_frac")):
        feats[f"ag_primary_{suf}"] = round(float(np.mean([v[idx_k] for v in p_valid])), 6) if p_valid else float("nan")

    t_or_nk, t_only, tum_idx = cell_indices[is_t | is_nk], cell_indices[is_t], cell_indices[is_tumor]
    t_prof = aggregate_profile(adata, t_only if len(t_only) > 0 else t_or_nk)
    all_prof = aggregate_profile(adata, cell_indices)
    tum_prof = aggregate_profile(adata, tum_idx) if len(tum_idx) > 0 else all_prof
    for mod in HALLMARK_ORDER_V3:
        idxs = hallmark_idx_v3[mod]
        val = idxs[measured_mask[idxs]] if len(idxs) > 0 else np.array([], dtype=np.int32)
        feats[f"hm_t_{mod}"] = round(float(np.mean(t_prof[val])), 6) if (len(val) > 0 and len(t_or_nk) > 0) else float("nan")
        feats[f"hm_all_{mod}"] = round(float(np.mean(all_prof[val])), 6) if len(val) > 0 else float("nan")

    assert len(feats) == 87, f"Expected exact 87 Stream-1 features, got {len(feats)}"
    aux = {"n_total_cells": n_tot, "n_t_cells": int(t_pos.size), "n_nk_cells": int(is_nk.sum()), "n_tumor_cells": int(is_tumor.sum()), "n_myeloid_cells": int(myel_pos.size), "antigen_eval_scope": ag_scope}
    return feats, aux, t_prof, tum_prof


def build_metacell_sentences(adata: ad.AnnData, cell_indices: np.ndarray, vocab_genes: list[str], source_top_k: int, max_instances: int, metacell_size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if len(cell_indices) == 0:
        return np.array([], dtype=str), np.zeros((0,), dtype=np.int32)
    tot = int(len(cell_indices))
    if tot <= max_instances:
        chunks = [np.array([i], dtype=int) for i in cell_indices]
    else:
        perm = rng.permutation(cell_indices)
        eff = max(1, min(metacell_size, max(1, tot // max_instances)))
        chunks = [c for c in np.array_split(perm, min(max_instances, max(1, tot // eff))) if len(c) > 0]
    return np.array([top_genes_sentence(aggregate_profile(adata, ch), vocab_genes, source_top_k) for ch in chunks], dtype=str), np.asarray([len(ch) for ch in chunks], dtype=np.int32)


def build_loco_folds_generic(rows: list[dict[str, Any]], endpoint_name: str, strat_key_fn: Any, sft_exposed_cohorts: set[str], designated_loco: set[str], min_val_patients: int, seed: int) -> dict[str, Any]:
    folds: list[dict[str, Any]] = []
    for test_c in sorted({str(r["cohort_id"]) for r in rows}):
        test_rows = [r for r in rows if str(r["cohort_id"]) == test_c]
        test_grp = str(test_rows[0]["loco_group"])
        other_rows = [r for r in rows if str(r["cohort_id"]) != test_c and str(r["loco_group"]) != test_grp]
        test_pats = sorted({str(r["patient_id"]) for r in test_rows})
        other_strat: dict[str, tuple[str, Any]] = {}
        for r in other_rows:
            other_strat.setdefault(str(r["patient_id"]), (str(r["cohort_id"]), strat_key_fn(r)))
        other_pats = sorted(other_strat)
        if len(other_pats) < 4 or len(test_pats) < 1:
            continue
        nv = min(max(min_val_patients, int(round(0.15 * len(other_pats)))), len(other_pats) - 6) if len(other_pats) >= min_val_patients + 6 else max(2, len(other_pats) // 4)
        by_s: dict[tuple[str, Any], list[str]] = {}
        for p in other_pats:
            by_s.setdefault(other_strat[p], []).append(p)
        qs = [sorted(by_s[k], key=lambda p: stable_hash_float(f"{endpoint_name}::loco_{test_c}::{p}", seed)) for k in sorted(by_s, key=str)]
        inter = [q[pos] for pos in range(max(len(q) for q in qs)) for q in qs if pos < len(q)]
        val_pats = sorted(inter[:nv])
        val_set = set(val_pats)
        train_pats = sorted(p for p in other_pats if p not in val_set)
        assert set(train_pats).isdisjoint(val_set) and set(train_pats).isdisjoint(set(test_pats)) and val_set.isdisjoint(set(test_pats))
        if len(other_pats) >= min_val_patients + 6:
            assert len(val_pats) >= min_val_patients
        folds.append({
            "fold_id": f"loco_{test_c}", "endpoint": endpoint_name, "test_cohort": test_c, "loco_group": test_grp,
            "car_target": str(test_rows[0].get("car_target", "UNKNOWN")), "disease": str(test_rows[0].get("disease", "unknown")),
            "designated_test_loco": bool(test_c in designated_loco), "blind_external_loco": bool(test_c not in sft_exposed_cohorts),
            "n_train_patients": len(train_pats), "n_val_patients": len(val_pats), "n_test_patients": len(test_pats),
            "train_patients": train_pats, "val_patients": val_pats, "test_patients": test_pats,
            "train_bag_ids": sorted({str(r["primary_bag_id"]) for r in other_rows if str(r["patient_id"]) not in val_set and r.get("primary_bag_id")}),
            "val_bag_ids": sorted({str(r["primary_bag_id"]) for r in other_rows if str(r["patient_id"]) in val_set and r.get("primary_bag_id")}),
            "test_bag_ids": sorted({str(r["primary_bag_id"]) for r in test_rows if r.get("primary_bag_id")}),
        })
    return {
        "endpoint": endpoint_name, "n_folds": len(folds),
        "n_blind_external_folds": sum(1 for f in folds if f["blind_external_loco"]),
        "blind_external_cohorts": sorted(f["test_cohort"] for f in folds if f["blind_external_loco"]),
        "n_unique_patients": len({str(r["patient_id"]) for r in rows}),
        "min_va_pts_observed": min((f["n_val_patients"] for f in folds), default=0), "folds": folds,
    }
