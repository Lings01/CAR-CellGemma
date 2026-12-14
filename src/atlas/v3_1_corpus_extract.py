#!/usr/bin/env python3
"""CAR-CellGemma v3.1 Backed Split Assignment, Parallel Pair/TME Extraction & 10/10 Zero-Leakage Gate."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from v3_1_corpus_core import (
    ALL_CLINICAL_TEST_LOCO_V3_1,
    ALL_CONSTRUCT_COHORTS_V3_1,
    ALL_GOF_COHORTS_V3_1,
    ALL_PERTURB_TEST_LOCO_V3_1,
    ALL_TEST_LOCO_V3_1,
    BUCKET_TARGET_MASS,
    BUCKET_TO_POLARITY,
    CAR_TARGET_TO_GENES,
    CLINICAL_TRANSITIONS,
    FIVE_BUCKETS,
    FORBIDDEN_PROMPT_HEADER_RE,
    HARD_EXCLUDED_COHORTS_V3_1,
    LOCO_GROUP_MAP_V3_1,
    MYELOID_COMPARTMENTS,
    PREAMBLE,
    PRETRAIN_OVERLAP_PATTERNS,
    PRIORITY_IMMUNE_PERTURB_GENES,
    SCHEMA_VERSION_V3_1,
    T_CAR_COMPARTMENTS,
    T_OR_NK_COMPARTMENTS,
    TME_SUMMARY_KEYS,
    TUMOR_COMPARTMENTS,
    aggregate_profile,
    as_bool_array,
    build_prompt,
    is_technical_artifact_gene,
    resolve_compartment_type_v3_1,
    sparse_col_mean,
    stable_hash_float,
    top_genes_sentence,
    zero_tme_summary,
)


@dataclass
class RawPair:
    example_id: str
    split: str
    loco_cohort: str
    task_type: str
    decoder_domain: str
    sampling_unit: str
    cohort_id: str
    patient_id: str
    cell_type_coarse: str
    car_target: str
    modality: str
    disease: str
    perturbation_type: str
    perturbation_name: str
    perturbation_dose_or_construct: str
    source_timepoint: str
    target_timepoint: str
    n_source_cells: int
    n_target_cells: int
    ctrl_expr: np.ndarray
    target_expr: np.ndarray
    is_clinical: bool = False
    smiles: str = ""
    costim_domain: str = ""
    compartment_type: str = ""


def pert_gene_tokens(pname: str) -> list[str]:
    return [g.strip().upper() for g in re.split(r"[+;,/\s]+", str(pname)) if g.strip()]


def format_perturbation_text(pair: RawPair, kg: dict[str, str], vocab_set: set[str], invariance_variant: bool = False) -> str:
    pt = pair.perturbation_type.lower()
    pname = pair.perturbation_name.strip()
    dose = pair.perturbation_dose_or_construct.strip()

    def _kg_line(gene: str) -> str:
        sym = gene.strip().upper()
        sent = kg[sym].strip() if (sym in kg and kg[sym].strip()) else f"{sym} is a human protein-coding gene."
        if invariance_variant:
            lines = sent.splitlines()
            if len(lines) > 2:
                lines[1], lines[2] = lines[2], lines[1]
                sent = "\n".join(lines)
        return sent

    if pt == "tumor_sensitization":
        toks = pert_gene_tokens(pname)
        if toks and all(t in kg or t in vocab_set for t in toks):
            pt = "crispr_combo" if len(toks) > 1 else "crispr_ko"
    if pt in ("crispr_ko", "crispr_i"):
        sym = pert_gene_tokens(pname)[0] if pert_gene_tokens(pname) else pname.upper()
        return f"Gene knockdown: {_kg_line(sym)}"
    if pt in ("crispr_a", "crispr_ki", "orf_oe"):
        genes = sorted(set(pert_gene_tokens(pname))) or [pname.upper()]
        if invariance_variant and len(genes) >= 2:
            genes = list(reversed(genes))
        return "\n".join(f"Gene activation: {_kg_line(g)}" for g in genes)
    if pt == "crispr_combo":
        genes = sorted(set(pert_gene_tokens(pname)))
        if invariance_variant and len(genes) >= 2:
            genes = list(reversed(genes))
        verb = "Gene activation" if pair.cohort_id == "GSE232822" else "Gene knockdown"
        return "\n".join(f"{verb}: {_kg_line(g)}" for g in genes)
    if pt in ("drug", "tumor_sensitization"):
        lines = [f"Drug name: {pname}"]
        if pair.smiles:
            lines.append(f"Drug SMILES: {pair.smiles}")
        if dose and dose.upper() != "NA":
            lines.append(f"Concentration: {dose}")
        if invariance_variant and len(lines) >= 2:
            lines = [lines[0]] + list(reversed(lines[1:]))
        return "\n".join(lines)
    if pt == "cytokine":
        gene_toks = [t for t in pert_gene_tokens(pname) if t in kg or t in vocab_set]
        if gene_toks:
            if invariance_variant and len(gene_toks) >= 2:
                gene_toks = list(reversed(gene_toks))
            blocks = [f"{sym}\n{_kg_line(sym)}" for sym in gene_toks]
            if dose and dose.upper() != "NA":
                blocks.append(f"Concentration: {dose}")
            return "\n".join(blocks)
        return (
            f"Treatment: Cytokine stimulation (compartment: {pair.cell_type_coarse}; condition: {dose}; {pname})"
            if invariance_variant
            else f"Treatment: Cytokine stimulation ({pname}; condition: {dose}; compartment: {pair.cell_type_coarse})"
        )
    if pt == "car_construct":
        return (
            f"Treatment: CAR construct (compartment: {pair.cell_type_coarse}; domain: {dose}; construct: {pname}; {pair.car_target}-targeted {pair.modality})"
            if invariance_variant
            else f"Treatment: CAR construct ({pair.car_target}-targeted {pair.modality}; construct: {pname}; domain: {dose}; compartment: {pair.cell_type_coarse})"
        )
    if pt == "chronic_stim":
        return (
            f"Treatment: Chronic antigen stimulation (target: {pair.car_target}; compartment: {pair.cell_type_coarse}; condition: {dose}; {pname})"
            if invariance_variant
            else f"Treatment: Chronic antigen stimulation ({pname}; condition: {dose}; compartment: {pair.cell_type_coarse}; target: {pair.car_target})"
        )
    return (
        f"Treatment: {pair.car_target} {pair.modality} clinical therapy (disease: {pair.disease}; compartment: {pair.cell_type_coarse}; transition: {pair.source_timepoint} to {pair.target_timepoint}; {pname})"
        if invariance_variant
        else f"Treatment: {pair.car_target} {pair.modality} clinical therapy ({pname}; transition: {pair.source_timepoint} to {pair.target_timepoint}; compartment: {pair.cell_type_coarse}; disease: {pair.disease})"
    )


def task_type_for_pair(pair: RawPair, vocab_set: set[str], kg: dict[str, str]) -> str:
    pt = pair.perturbation_type.lower()
    if pt in ("crispr_ko", "crispr_i", "crispr_a", "crispr_ki", "orf_oe", "crispr_combo"):
        return "perturbation_crispr"
    if pt == "tumor_sensitization":
        toks = pert_gene_tokens(pair.perturbation_name)
        return "perturbation_crispr" if (toks and all(t in kg or t in vocab_set for t in toks)) else "perturbation_drug"
    return {
        "car_construct": "perturbation_construct", "drug": "perturbation_drug",
        "cytokine": "perturbation_cytokine", "chronic_stim": "perturbation_chronic",
    }.get(pt, "clinical_evolution")


def _active_cell_mask(obs: pd.DataFrame, cid: str) -> np.ndarray:
    """Excludes healthy donors, v2-overlapping GSE217245 CART_5_P1759, GSE296419 P1D0 pre, and unassigned pools."""
    keep = np.ones(len(obs), dtype=bool)
    if "is_healthy_donor" in obs.columns:
        keep &= ~as_bool_array(obs["is_healthy_donor"])
    if "overlap_v2_cohort" in obs.columns:
        ov = obs["overlap_v2_cohort"].astype(str).str.lower().to_numpy()
        keep &= np.isin(ov, ["none", "", "nan", "na"])
    if "sample_hygiene_flag" in obs.columns:
        fl = obs["sample_hygiene_flag"].astype(str).str.lower().to_numpy()
        keep &= ~np.array([("p1d0_stopcock" in x or "overlaps_v2" in x or "healthy_normal_volunteer" in x) for x in fl], dtype=bool)
    if cid == "GSE217245":
        if "patient_id" in obs.columns:
            keep &= ~obs["patient_id"].astype(str).str.contains(r"CART_5|P1759", case=False, regex=True).to_numpy()
        if "sample_id" in obs.columns:
            keep &= ~obs["sample_id"].astype(str).str.contains(r"P1759|GSM6710033", case=False, regex=True).to_numpy()
    if cid == "GSE296419" and "sample_id" in obs.columns:
        tp_col = "timepoint" if "timepoint" in obs.columns else ("timepoint_group" if "timepoint_group" in obs.columns else "")
        is_pre = (obs[tp_col].astype(str) == "pre").to_numpy() if tp_col else np.ones(len(obs), dtype=bool)
        is_p1d0 = obs["sample_id"].astype(str).str.contains(r"(?:^|[_\-])P1D0(?:$|[_\-])", case=False, regex=True).to_numpy()
        keep &= ~(is_pre & is_p1d0)
    if "patient_id" in obs.columns:
        bad_short = {"UNASSIGNED", "UNKNOWN", "NA", "NONE", "AMBIGUOUS", "DOUBLET"}
        short_pids = obs["patient_id"].astype(str).map(lambda s: s.split("__", 1)[1].strip().upper() if "__" in s else s.strip().upper())
        keep &= ~short_pids.isin(bad_short).to_numpy()
    return keep


def scan_and_assign_splits_v3_1(
    h5ad_files: list[Path],
    vocab_genes: list[str],
    extra_loco: set[str],
    catalog_hints: dict[str, dict[str, Any]],
    val_frac: float,
    test_frac: float,
    seed: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Path]]:
    """Backed read-only scan of all 102 .h5ad cohorts -> deterministic leak-free split_manifest.json."""
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_V3_1, "seed": seed, "val_frac": val_frac, "test_frac": test_frac,
        "loco_cohorts": [], "clinical_loco_cohorts": [], "perturb_loco_cohorts": [], "cohorts": {},
    }
    measured_by_cohort: dict[str, np.ndarray] = {}
    cohort_paths: dict[str, Path] = {}
    loco_groups_train, loco_groups_test = set(), set()

    for hf in sorted(h5ad_files):
        cid = hf.stem
        if cid in HARD_EXCLUDED_COHORTS_V3_1:
            print(f"[03_v3.1] Skipping quarantined/excluded cohort {cid}")
            continue
        bk = ad.read_h5ad(hf, backed="r")
        try:
            if list(bk.var_names) != vocab_genes:
                raise ValueError(f"Vocab misalignment in {hf.name}!")
            measured = bk.var["measured_in_cohort"].to_numpy(dtype=bool) if "measured_in_cohort" in bk.var.columns else np.ones(len(vocab_genes), dtype=bool)
            obs = bk.obs.copy()
            uns_kind = str(bk.uns.get("catalog_kind", ""))
            uns_lg = str(bk.uns.get("loco_group", ""))
        finally:
            bk.file.close()

        measured_by_cohort[cid] = measured
        cohort_paths[cid] = hf
        obs_active = obs.loc[_active_cell_mask(obs, cid)]
        hint = catalog_hints.get(cid, {})
        is_overlap = any(pat in cid.lower() for pat in PRETRAIN_OVERLAP_PATTERNS)
        split_col = "split_v3_1" if "split_v3_1" in obs.columns else ("split_role" if "split_role" in obs.columns else "")
        is_loco = (
            cid in extra_loco
            or cid in ALL_TEST_LOCO_V3_1
            or hint.get("split_role") == "test_loco"
            or (bool(split_col) and (obs[split_col].astype(str) == "test_loco").all())
        )
        if is_overlap and is_loco:
            raise ValueError(f"Cohort {cid} overlaps CellGemma pretraining and MUST NOT be in test_loco.")

        ptypes = set(obs["perturbation_type"].astype(str).unique()) if "perturbation_type" in obs.columns else set()
        if "is_clinical" in obs.columns:
            is_clinical = bool(as_bool_array(obs["is_clinical"]).all())
        else:
            is_clinical = (hint.get("catalog_kind") == "clinical") or (uns_kind == "clinical") or (ptypes <= {"clinical_car", "control"} and "clinical_car" in ptypes)
        if cid in ALL_PERTURB_TEST_LOCO_V3_1 or cid == "GSE272474":
            is_clinical = False
        if cid in ALL_CLINICAL_TEST_LOCO_V3_1:
            is_clinical = True

        loco_group = str(LOCO_GROUP_MAP_V3_1.get(cid) or hint.get("loco_group") or uns_lg or cid)
        (loco_groups_test if is_loco else loco_groups_train).add(loco_group)
        if is_loco:
            (manifest["clinical_loco_cohorts"] if is_clinical else manifest["perturb_loco_cohorts"]).append(cid)

        entry: dict[str, Any] = {
            "cohort_id": cid, "is_clinical": is_clinical, "is_loco": is_loco, "loco_group": loco_group,
            "is_pretrain_overlap": is_overlap, "held_out_donor": None, "patient_splits": {}, "perturbation_splits": {},
        }
        use_obs = obs_active if not obs_active.empty else obs
        if is_loco:
            entry["patient_splits"] = {str(p): "test_loco" for p in sorted(use_obs["patient_id"].astype(str).unique())}
            entry["perturbation_splits"] = {str(p): "test_loco" for p in sorted(use_obs["perturbation_name"].astype(str).unique())}
        elif is_overlap:
            entry["patient_splits"] = {str(p): "train" for p in sorted(use_obs["patient_id"].astype(str).unique())}
            entry["perturbation_splits"] = {str(p): "train" for p in sorted(use_obs["perturbation_name"].astype(str).unique())}
        elif is_clinical:
            pat_df = use_obs[["patient_id", "clinical_response"]].drop_duplicates("patient_id").sort_values("patient_id") if "clinical_response" in use_obs.columns else pd.DataFrame({"patient_id": sorted(use_obs["patient_id"].astype(str).unique()), "clinical_response": "NA"})
            pids = pat_df["patient_id"].astype(str).tolist()
            if len(pids) < 4:
                entry["patient_splits"] = {p: "train" for p in pids}
            else:
                by_s: dict[str, list[str]] = {}
                for p, r in zip(pat_df["patient_id"].astype(str), pat_df["clinical_response"].astype(str)):
                    by_s.setdefault(r, []).append(p)
                qs = [sorted(by_s[k], key=lambda x: stable_hash_float(x, seed)) for k in sorted(by_s)]
                ordered = [q[pos] for pos in range(max(len(q) for q in qs)) for q in qs if pos < len(q)]
                nv, nt = max(1, int(round(len(pids) * val_frac))), max(1, int(round(len(pids) * test_frac)))
                if nv + nt >= len(pids):
                    nv, nt = 1, 1
                for i, p in enumerate(ordered):
                    entry["patient_splits"][p] = "test_internal" if i < nt else ("val" if i < nt + nv else "train")
        else:
            non_ctrl = use_obs[(~use_obs["perturbation_type"].astype(str).isin(["control", "unknown"])) & (~use_obs["perturbation_name"].astype(str).isin(["UNKNOWN", "MULTI_GUIDE", "NA", ""]))]
            pnames = sorted(non_ctrl["perturbation_name"].astype(str).unique())
            if len(pnames) < 5:
                entry["perturbation_splits"] = {p: "train" for p in pnames}
            else:
                ranked = sorted(pnames, key=lambda x: stable_hash_float(f"{cid}::{x}", seed))
                nv, nt = max(1, int(round(len(pnames) * val_frac))), max(1, int(round(len(pnames) * test_frac)))
                if nv + nt >= len(pnames):
                    nv, nt = 1, 1
                for i, pn in enumerate(ranked):
                    entry["perturbation_splits"][pn] = "test_internal" if i < nt else ("val" if i < nt + nv else "train")
            uniq_d = sorted(use_obs["patient_id"].astype(str).unique())
            if cid == "GSE314342" and len(uniq_d) >= 3:
                d4 = next((d for d in uniq_d if re.search(r"(?:__|_)d4$", d, re.IGNORECASE)), uniq_d[-1])
                entry["held_out_donor"] = d4
                entry["patient_splits"] = {p: ("held_out_donor" if p == d4 else "train") for p in uniq_d}
            else:
                entry["patient_splits"] = {p: "train" for p in uniq_d}
        manifest["cohorts"][cid] = entry

    cross = loco_groups_train & loco_groups_test
    if cross:
        raise RuntimeError(f"INSTITUTIONAL LOCO_GROUP LEAKAGE across train & test_loco: {sorted(cross)}")
    manifest["loco_cohorts"] = sorted(set(manifest["clinical_loco_cohorts"]) | set(manifest["perturb_loco_cohorts"]))
    return manifest, measured_by_cohort, cohort_paths


def _assign_ctrl_splits(idxs: np.ndarray, cids: np.ndarray, is_loco: bool, is_hd: bool, vf: float, tf: float, seed: int, is_pb: bool) -> dict[int, str]:
    if is_loco:
        return {int(i): "test_loco" for i in idxs}
    if is_hd:
        ord_i = idxs[np.argsort([stable_hash_float(str(c), seed) for c in cids])]
        if len(ord_i) == 1:
            return {int(ord_i[0]): "test_internal"}
        nv = max(1, len(ord_i) // 3)
        return {int(i): ("val" if p < nv else "test_internal") for p, i in enumerate(ord_i)}
    if len(idxs) < 30:
        ord_i = idxs[np.argsort([stable_hash_float(str(c), seed) for c in cids])]
        nt, nv = (max(2, int(round(len(ord_i) * tf))), max(2, int(round(len(ord_i) * vf)))) if len(ord_i) >= 6 else ((1, 1) if len(ord_i) >= 3 else (0, 0))
        if nt + nv >= len(ord_i) and len(ord_i) >= 3:
            nt, nv = 1, 1
        return {int(i): ("test_internal" if p < nt else ("val" if p < nt + nv else "train")) for p, i in enumerate(ord_i)}
    return {int(i): ("test_internal" if (h := stable_hash_float(str(c), seed)) < tf else ("val" if h < tf + vf else "train")) for i, c in zip(idxs, cids)}


def _compute_baseline_tme_for_adata(adata: ad.AnnData, obs: pd.DataFrame, is_clinical: bool, cid: str) -> tuple[dict[tuple[str, str], dict[str, float]], dict[str, dict[str, float]], dict[str, float]]:
    """Computes strictly baseline/control-only 7-float TME summary (0% post-infusion!)."""
    if is_clinical:
        base_mask = obs["timepoint"].astype(str).isin(["pre", "infusion"]).to_numpy()
    else:
        base_mask = (obs["perturbation_type"].astype(str) == "control").to_numpy()
    b_idx = np.flatnonzero(base_mask)
    if b_idx.size == 0:
        return {}, {}, zero_tme_summary()
    genes = [str(g).upper() for g in adata.var_names]
    g2i = {g: i for i, g in enumerate(genes)}
    meas = adata.var["measured_in_cohort"].to_numpy(dtype=bool) if "measured_in_cohort" in adata.var.columns else np.ones(adata.n_vars, dtype=bool)
    def _vi(gl: list[str]) -> list[int]:
        return [g2i[g] for g in gl if g in g2i and meas[g2i[g]]]
    car_t = str(obs.iloc[b_idx[0]]["car_target"]).upper() if "car_target" in obs.columns else "NONE"
    stem_g, eff_g, exh_g = ["TCF7", "LEF1", "CCR7", "SELL", "IL7R", "BACH2"], ["GZMB", "GZMA", "PRF1", "NKG7", "GNLY", "IFNG", "CX3CR1"], ["PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX", "TOX2", "ENTPD1", "CTLA4"]
    il1b_g, pt_g = ["IL1B", "CXCL8", "S100A8", "S100A9", "NLRP3"], CAR_TARGET_TO_GENES.get(car_t, [])
    needed = sorted(set(_vi(stem_g) + _vi(eff_g) + _vi(exh_g) + _vi(il1b_g) + _vi(["IL1B", "CD4", "CD8A", "CD8B"]) + _vi(pt_g)))
    Xb = adata.X[b_idx, :][:, needed] if needed else np.zeros((len(b_idx), 0), dtype=np.float32)
    if sp.issparse(Xb):
        Xb = Xb.tocsr()
    lm = {oi: li for li, oi in enumerate(needed)}
    li = lambda gl: [lm[i] for i in _vi(gl) if i in lm]
    l_st, l_ef, l_ex, l_im, l_i1, l_c4, l_c8, l_pt = li(stem_g), li(eff_g), li(exh_g), li(il1b_g), li(["IL1B"]), li(["CD4"]), li(["CD8A", "CD8B"]), li(pt_g)
    cts_b = obs.iloc[b_idx]["cell_type_coarse"].astype(str).to_numpy()
    pids_b = obs.iloc[b_idx]["patient_id"].astype(str).to_numpy()
    tps_b = obs.iloc[b_idx]["timepoint"].astype(str).to_numpy() if "timepoint" in obs.columns else np.full(len(b_idx), "control", dtype=object)

    def _summ(pos: np.ndarray) -> dict[str, float]:
        n = int(len(pos))
        if n == 0:
            return zero_tme_summary()
        Xs, cts = Xb[pos, :], cts_b[pos]
        is_t, is_my, is_tum = np.isin(cts, list(T_CAR_COMPARTMENTS)), np.isin(cts, list(MYELOID_COMPARTMENTS)), np.isin(cts, list(TUMOR_COMPARTMENTS))
        f_il1b = float(np.sum((sparse_col_mean(Xs[is_my, :], l_i1) > 0.5) | (sparse_col_mean(Xs[is_my, :], l_im) >= 1.0))) / n if is_my.any() else 0.0
        f_exh = f_stem = lr = 0.0
        if is_t.any():
            Xt = Xs[is_t, :]
            st, ef, ex = sparse_col_mean(Xt, l_st), sparse_col_mean(Xt, l_ef), sparse_col_mean(Xt, l_ex)
            q = np.maximum(np.maximum(st, ef), ex) < 0.15
            exh_w = (~q) & (ex >= ef) & (ex > st)
            eff_w = (~q) & (~exh_w) & (ef >= st)
            f_exh, f_stem = float(exh_w.sum()) / n, float((q | ((~exh_w) & (~eff_w))).sum()) / n
            n4a, n8a = int(np.sum(cts == "CD4_T")), int(np.sum(cts == "CD8_T"))
            if (n4a + n8a) >= max(5, int(0.10 * int(is_t.sum()))):
                n4, n8 = n4a, n8a
            else:
                v4, v8 = sparse_col_mean(Xt, l_c4), sparse_col_mean(Xt, l_c8)
                n4, n8 = int(np.sum((v4 > 0.0) & (v8 <= 0.0))), int(np.sum(v8 > 0.0))
            lr = math.log((n4 + 1.0) / (n8 + 1.0))
        return {
            "baseline_myeloid_frac": round(float(is_my.sum()) / n, 6), "baseline_il1b_myeloid_frac": round(f_il1b, 6),
            "baseline_tumor_frac": round(float(is_tum.sum()) / n, 6), "baseline_t_exhausted_frac": round(f_exh, 6),
            "baseline_t_stem_frac": round(f_stem, 6), "baseline_cd4_cd8_log_ratio": round(lr, 6),
            "baseline_primary_target_expr": round(float(np.mean(sparse_col_mean(Xs, l_pt))), 6) if l_pt else 0.0,
        }

    branch_tme, pat_tme = {}, {}
    for p in np.unique(pids_b):
        p_pos = np.flatnonzero(pids_b == p)
        pat_tme[str(p)] = _summ(p_pos)
        if is_clinical:
            for tp in ("pre", "infusion"):
                bt = p_pos[tps_b[p_pos] == tp]
                if bt.size > 0:
                    branch_tme[(str(p), tp)] = _summ(bt)
    return branch_tme, pat_tme, _summ(np.arange(len(b_idx), dtype=np.int32))


def extract_cohort_worker_v3_1(task: dict[str, Any]) -> dict[str, Any]:
    """Isolated CPU worker: extracts RawPairs + baseline TME + verifies exact cell/control split disjointness."""
    cid, h5_path = str(task["cohort_id"]), Path(task["h5ad_path"])
    c_man, vocab_set, kg = task["cohort_manifest"], set(task["vocab_genes"]), task["kg"]
    min_c, smode, mc_sz, max_mc, max_pairs = task["min_cells"], task["sampling_mode"], task["metacell_size"], task["max_metacells"], task["max_pairs_per_perturb"]
    vf, tf, seed = task["val_frac"], task["test_frac"], task["seed"]

    adata = ad.read_h5ad(h5_path)
    keep_m = _active_cell_mask(adata.obs, cid)
    if not keep_m.all():
        adata = adata[keep_m].copy()
    if adata.n_obs == 0:
        return {"cohort_id": cid, "pairs": [], "branch_tme": {}, "pat_tme": {}, "coh_tme": zero_tme_summary(), "pat_costim": {}, "cell_disjoint_ok": True}

    obs = adata.obs.reset_index(drop=True)
    cell_names = np.array([f"{cid}::{c}" for c in adata.obs_names.astype(str)], dtype=str)
    is_clin, is_loco, hd = bool(c_man["is_clinical"]), bool(c_man["is_loco"]), c_man.get("held_out_donor")
    branch_tme, pat_tme, coh_tme = _compute_baseline_tme_for_adata(adata, obs, is_clin, cid)
    pat_costim = {str(p): str(g["costim_domain"].iloc[0]) for p, g in obs.groupby("patient_id", observed=True)} if "costim_domain" in obs.columns else {}

    rng = np.random.default_rng(seed + int(hashlib.sha256(cid.encode()).hexdigest()[:8], 16) % (2**31))
    is_pb = bool(adata.uns.get("is_pre_pseudobulked", False))
    eff_min, eff_ctrl, eff_sm = (1 if is_pb else min_c), (1 if is_pb else max(3, min_c // 2)), ("pseudobulk" if is_pb else smode)
    pairs: list[RawPair] = []
    cells_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test_internal": set(), "test_loco": set()}

    def _part_mc(idxs: np.ndarray) -> list[np.ndarray]:
        if len(idxs) < 2 * mc_sz or max_mc <= 0:
            return []
        perm = rng.permutation(idxs)
        return [perm[i * mc_sz : (i + 1) * mc_sz] for i in range(min(max_mc, len(idxs) // mc_sz))]

    if is_clin:
        pat_splits = c_man["patient_splits"]
        for (pid, ct), grp in obs.groupby(["patient_id", "cell_type_coarse"], sort=True, observed=True):
            sp_k = pat_splits.get(str(pid), "train")
            tp_to_idx = {str(tp): sub.index.to_numpy(dtype=int) for tp, sub in grp.groupby("timepoint", sort=True, observed=True) if len(sub) >= eff_min}
            dom = "car_clinical_t" if str(ct) in T_OR_NK_COMPARTMENTS else "car_clinical_tumor"
            car_t, mod, dis = str(grp["car_target"].iloc[0]), str(grp["modality"].iloc[0]), str(grp["disease"].iloc[0])
            pn, dose = str(grp["perturbation_name"].iloc[0]), str(grp["perturbation_dose_or_construct"].iloc[0])
            cd = str(grp["costim_domain"].iloc[0]) if "costim_domain" in grp.columns else ""
            for src_tp, dst_tp in CLINICAL_TRANSITIONS:
                if src_tp not in tp_to_idx or dst_tp not in tp_to_idx:
                    continue
                s_i, d_i = tp_to_idx[src_tp], tp_to_idx[dst_tp]
                src_sub = obs.iloc[s_i]
                raw_comp = str(src_sub["compartment_type"].mode().iloc[0]) if "compartment_type" in src_sub.columns else (str(src_sub["compartment"].mode().iloc[0]) if "compartment" in src_sub.columns else "")
                sid0 = str(src_sub["sample_id"].mode().iloc[0]) if "sample_id" in src_sub.columns else str(pid)
                comp_t = resolve_compartment_type_v3_1(cid, src_tp, raw_comp, sid0)
                if eff_sm in ("pseudobulk", "both"):
                    pairs.append(RawPair(f"{pid}__{ct}__{src_tp}_to_{dst_tp}__pb0", sp_k, cid, "clinical_evolution", dom, "pseudobulk", cid, str(pid), str(ct), car_t, mod, dis, "clinical_car", pn, dose, src_tp, dst_tp, len(s_i), len(d_i), aggregate_profile(adata, s_i), aggregate_profile(adata, d_i), True, "", cd, comp_t))
                    cells_by_split[sp_k].update(cell_names[s_i].tolist()); cells_by_split[sp_k].update(cell_names[d_i].tolist())
                if eff_sm in ("metacell", "both"):
                    smcs, dmcs = _part_mc(s_i), _part_mc(d_i)
                    for mi in range(min(len(smcs), len(dmcs))):
                        pairs.append(RawPair(f"{pid}__{ct}__{src_tp}_to_{dst_tp}__mc{mi}", sp_k, cid, "clinical_evolution", dom, "metacell", cid, str(pid), str(ct), car_t, mod, dis, "clinical_car", pn, dose, src_tp, dst_tp, len(smcs[mi]), len(dmcs[mi]), aggregate_profile(adata, smcs[mi]), aggregate_profile(adata, dmcs[mi]), True, "", cd, comp_t))
                        cells_by_split[sp_k].update(cell_names[smcs[mi]].tolist()); cells_by_split[sp_k].update(cell_names[dmcs[mi]].tolist())
    else:
        pert_splits = c_man["perturbation_splits"]
        ctrl_mask = obs["perturbation_type"].astype(str) == "control"
        ctrl_obs = obs[ctrl_mask]
        if not ctrl_obs.empty:
            ctrl_sp: dict[int, str] = {}
            ctrl_hd = ctrl_obs[ctrl_obs["patient_id"].astype(str) == str(hd)] if hd is not None else ctrl_obs.iloc[0:0]
            ctrl_nh = ctrl_obs[ctrl_obs["patient_id"].astype(str) != str(hd)] if hd is not None else ctrl_obs
            if not ctrl_nh.empty:
                ex_sz = ctrl_nh.groupby(["patient_id", "batch_id", "cell_type_coarse"], observed=True).size()
                gcols = ["batch_id", "cell_type_coarse"] if (is_pb or (len(ex_sz) > 0 and float(ex_sz.median()) < 6.0)) else ["patient_id", "batch_id", "cell_type_coarse"]
                for _, sub in ctrl_nh.groupby(gcols, sort=True, observed=True):
                    gi = sub.index.to_numpy(dtype=int)
                    ctrl_sp.update(_assign_ctrl_splits(gi, cell_names[gi], is_loco, False, vf, tf, seed, is_pb))
            for _, sub in ctrl_hd.groupby(["batch_id", "cell_type_coarse"], sort=True, observed=True):
                gi = sub.index.to_numpy(dtype=int)
                ctrl_sp.update(_assign_ctrl_splits(gi, cell_names[gi], is_loco, True, vf, tf, seed, is_pb))
            def _sb(ixs: np.ndarray) -> dict[str, np.ndarray]:
                b: dict[str, list[int]] = {}
                for i in ixs:
                    b.setdefault(ctrl_sp[int(i)], []).append(int(i))
                return {k: np.array(v, dtype=int) for k, v in b.items()}
            arm_fn = lambda s: s.rsplit("__", 1)[1] if "__" in s else s
            cb_ex = {(str(p), str(b), str(c)): _sb(sub.index.to_numpy(dtype=int)) for (p, b, c), sub in ctrl_obs.groupby(["patient_id", "batch_id", "cell_type_coarse"], observed=True)}
            pool_c = ctrl_nh if not ctrl_nh.empty else ctrl_obs
            cb_ba = {(str(b), str(c)): _sb(sub.index.to_numpy(dtype=int)) for (b, c), sub in pool_c.groupby(["batch_id", "cell_type_coarse"], observed=True)}
            arm_col = pool_c["batch_id"].astype(str).map(arm_fn)
            cb_arm = {(str(a), str(c)): _sb(sub.index.to_numpy(dtype=int)) for (a, c), sub in pool_c.groupby([arm_col, "cell_type_coarse"], observed=True)}
            cb_ct = {str(c): _sb(sub.index.to_numpy(dtype=int)) for c, sub in pool_c.groupby("cell_type_coarse", observed=True)}
            arms_set = set(arm_col.astype(str).unique())

            pert_obs = obs[(~ctrl_mask) & (obs["perturbation_type"].astype(str) != "unknown") & (~obs["perturbation_name"].astype(str).isin(["UNKNOWN", "MULTI_GUIDE", "NA", ""]))]
            cands: list[tuple[RawPair, np.ndarray, np.ndarray]] = []
            for keys, sub in pert_obs.groupby(["patient_id", "batch_id", "cell_type_coarse", "perturbation_type", "perturbation_name", "perturbation_dose_or_construct"], sort=True, observed=True):
                pid, bid, ct, ptype, pname, dose = [str(x) for x in keys]
                d_i = sub.index.to_numpy(dtype=int)
                if len(d_i) < eff_min:
                    continue
                sp_k = "test_loco" if is_loco else pert_splits.get(pname, "train")
                if hd is not None and pid == str(hd) and sp_k == "train":
                    continue
                arm_s = arm_fn(bid)
                s_i = cb_ex.get((pid, bid, ct), {}).get(sp_k, np.array([], dtype=int))
                if len(s_i) < eff_ctrl and (hd is None or pid != str(hd)):
                    s_i = cb_ba.get((bid, ct), {}).get(sp_k, np.array([], dtype=int))
                if len(s_i) < eff_ctrl and (hd is None or pid != str(hd)):
                    s_i = cb_arm.get((arm_s, ct), {}).get(sp_k, np.array([], dtype=int))
                if len(s_i) < eff_ctrl and (arm_s not in arms_set or len(arms_set) <= 1) and (hd is None or pid != str(hd)):
                    s_i = cb_ct.get(ct, {}).get(sp_k, np.array([], dtype=int))
                if len(s_i) < eff_ctrl:
                    continue
                dom = "car_clinical_tumor" if (ptype == "tumor_sensitization" or ct in TUMOR_COMPARTMENTS) else "car_perturb_t"
                car_t, mod, dis = str(sub["car_target"].iloc[0]), str(sub["modality"].iloc[0]), str(sub["disease"].iloc[0])
                sm = str(sub["smiles"].iloc[0]) if "smiles" in sub.columns else ""
                cd = str(sub["costim_domain"].iloc[0]) if "costim_domain" in sub.columns else ""
                kh = hashlib.sha256(f"{pid}|{bid}|{ct}|{ptype}|{pname}|{dose}".encode()).hexdigest()[:8]
                base_id = f"{pid}__{bid}__{ct}__{re.sub(r'[^A-Za-z0-9._-]', '_', ptype)[:24]}__{re.sub(r'[^A-Za-z0-9._+-]', '_', pname)[:40]}__{re.sub(r'[^A-Za-z0-9._-]', '_', dose)[:24]}__{kh}"
                if eff_sm in ("pseudobulk", "both"):
                    pr = RawPair(f"{base_id}__pb0", sp_k, cid, "", dom, "pseudobulk", cid, pid, ct, car_t, mod, dis, ptype, pname, dose, "control", "perturbed", len(s_i), len(d_i), aggregate_profile(adata, s_i), aggregate_profile(adata, d_i), False, sm, cd, "in_vitro")
                    pr.task_type = task_type_for_pair(pr, vocab_set, kg)
                    cands.append((pr, s_i, d_i))
                if eff_sm in ("metacell", "both"):
                    smcs, dmcs = _part_mc(s_i), _part_mc(d_i)
                    for mi in range(min(len(smcs), len(dmcs))):
                        pr = RawPair(f"{base_id}__mc{mi}", sp_k, cid, "", dom, "metacell", cid, pid, ct, car_t, mod, dis, ptype, pname, dose, "control", "perturbed", len(smcs[mi]), len(dmcs[mi]), aggregate_profile(adata, smcs[mi]), aggregate_profile(adata, dmcs[mi]), False, sm, cd, "in_vitro")
                        pr.task_type = task_type_for_pair(pr, vocab_set, kg)
                        cands.append((pr, smcs[mi], dmcs[mi]))

            if max_pairs > 0 and len(cands) > max_pairs:
                by_sp: dict[str, list[tuple[RawPair, np.ndarray, np.ndarray]]] = {}
                for it in cands:
                    by_sp.setdefault(it[0].split, []).append(it)
                kept: list[tuple[RawPair, np.ndarray, np.ndarray]] = []
                for sp_k in sorted(by_sp):
                    sl = by_sp[sp_k]
                    q = max(25, int(round(max_pairs * len(sl) / len(cands))))
                    sl.sort(key=lambda it: (-(1 if any(t in PRIORITY_IMMUNE_PERTURB_GENES for t in pert_gene_tokens(it[0].perturbation_name)) else 0), -(1 if (hd is not None and it[0].patient_id == str(hd)) else 0), -round(float(np.linalg.norm(it[0].target_expr - it[0].ctrl_expr)), 4), stable_hash_float(it[0].example_id, seed)))
                    kept.extend(sl[:q])
                cands = kept
            for pr, si, di in cands:
                pairs.append(pr)
                cells_by_split[pr.split].update(cell_names[si].tolist()); cells_by_split[pr.split].update(cell_names[di].tolist())

    cell_ok = all(cells_by_split[a].isdisjoint(cells_by_split[b]) for a, b in (("train", "val"), ("train", "test_internal"), ("train", "test_loco"), ("val", "test_internal"), ("val", "test_loco"), ("test_internal", "test_loco")))
    del adata, obs
    gc.collect()
    return {"cohort_id": cid, "pairs": pairs, "branch_tme": branch_tme, "pat_tme": pat_tme, "coh_tme": coh_tme, "pat_costim": pat_costim, "cell_disjoint_ok": cell_ok}


def build_replay_prompt_bank_v3_1(cellgemma_dir: Path, source_top_k: int, max_cells_per_spec: int = 12) -> list[dict[str, Any]]:
    ctrl_p, kg_p = cellgemma_dir / "controls_sample.json", cellgemma_dir / "kg_sentences.json"
    if not (ctrl_p.is_file() and kg_p.is_file()):
        return []
    controls_all = json.loads(ctrl_p.read_text(encoding="utf-8"))
    kg = {k.upper(): v.strip() for k, v in json.loads(kg_p.read_text(encoding="utf-8")).items()}
    specs = [
        ("jurkat", "crispr_i", "MYC", ""), ("jurkat", "crispr_i", "CD3E", ""), ("jurkat", "crispr_i", "ZAP70", ""),
        ("k562", "crispr_i", "MYC", ""), ("k562", "crispr_i", "DNMT1", ""), ("k562", "crispr_i", "TP53", ""),
        ("rpe1", "crispr_i", "TP53", ""), ("hepg2", "crispr_i", "MYC", ""), ("norman", "crispr_a", "CEBPA", ""),
        ("parse", "cytokine", "IFNG", ""), ("parse", "cytokine", "IL2", ""), ("parse", "cytokine", "TNF", ""),
        ("parse", "cytokine", "IL15", ""), ("dong", "cytokine", "IFNA1", ""),
        ("tahoe", "drug", "Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1"),
        ("tahoe", "drug", "Dasatinib", "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1"),
        ("sciplex", "drug", "Trametinib", "CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1"),
    ]
    bank = []
    for ds, pt, pn, sm in specs:
        md_f = cellgemma_dir / "decoders" / ds / "mean_delta_global.json"
        if ds not in controls_all or not md_f.is_file():
            continue
        md_map = {k.upper(): float(v) for k, v in json.loads(md_f.read_text(encoding="utf-8")).items()}
        ds_g = [g.upper() for g in controls_all[ds]["genes"]]
        md_v = np.array([md_map.get(g, 0.0) for g in ds_g], dtype=np.float32)
        for ci, cobj in enumerate(controls_all[ds].get("cells", [])[:max_cells_per_spec]):
            ce = np.array(cobj["expression"], dtype=np.float32)
            ptext = f"Drug name: {pn}\nDrug SMILES: {sm}\nConcentration: 0.5 uM" if pt == "drug" else (f"{pn.upper()}\n{kg.get(pn.upper(), f'{pn.upper()} is a human cytokine.')}" if pt == "cytokine" else f"{'Gene activation' if pt == 'crispr_a' else 'Gene knockdown'}: {kg.get(pn.upper(), f'{pn.upper()} is a human protein-coding gene.')}")
            pr = build_prompt(ptext, top_genes_sentence(ce, ds_g, k=source_top_k), top_genes_sentence(np.maximum(0.0, ce + md_v), ds_g, k=source_top_k))
            bank.append({
                "example_id": f"replay__{ds}__{pt}__{pn}__cell{ci}", "schema_version": SCHEMA_VERSION_V3_1,
                "split": "train", "eval_axis": "train", "sub_axis": "replay", "loco_cohort": f"replay_{ds}",
                "task_type": "replay_general", "task_bucket_v3": "replay", "perturbation_polarity": "replay",
                "decoder_domain": ds, "is_replay": True, "is_blind_loco": False, "target_clean_bio_filtered": False,
                "domain_weight": 1.0, "domain_weight_v3": 1.0, "costim_domain": "none", "compartment_type": "in_vitro",
                "cohort_id": f"replay_{ds}", "perturbation_type": pt, "perturbation_name": pn,
                "tme_summary": zero_tme_summary(), "tme_summary_source": "none", "prompt": pr, "prompt_v3_context": pr,
            })
    return bank


def verify_10_assertions_v3_1(
    sft_by_file: dict[str, list[dict[str, Any]]],
    grpo_by_split: dict[str, list[dict[str, Any]]],
    dec_collectors: dict[tuple[str, str], dict[str, list[Any]]],
    vec_splits: dict[str, dict[str, Any]],
    split_manifest: dict[str, Any],
    cell_disjoint_by_cohort: dict[str, bool],
    mil_v3_dir: Path | None = None,
) -> dict[str, bool]:
    """Enforces ALL 10 hard zero-leakage, quarantine, polarity-purity & context-hygiene assertions."""
    loco_cohorts = set(split_manifest.get("loco_cohorts", [])) | ALL_TEST_LOCO_V3_1
    train_nr = [r for r in sft_by_file["train"] if not r.get("is_replay", False)]
    val_nr = [r for r in sft_by_file["val"] if not r.get("is_replay", False)]
    tr_va_c = {str(r["cohort_id"]) for r in train_nr + val_nr}

    # 1. LOCO isolation across SFT, GRPO, and Decoder train/val
    assert not (tr_va_c & loco_cohorts), f"Assertion 1 FAIL: LOCO in SFT train/val: {sorted(tr_va_c & loco_cohorts)}"
    for gk in ("train", "val"):
        assert not ({str(r["cohort_id"]) for r in grpo_by_split[gk]} & loco_cohorts), f"Assertion 1 FAIL: LOCO in GRPO {gk}"
    for (dom, dsp), dc in dec_collectors.items():
        if dsp in ("train", "val"):
            assert not (set(dc["cohort_ids"]) & loco_cohorts), f"Assertion 1 FAIL: LOCO in decoder {dom}/{dsp}"

    # 2. Clinical patient disjointness across all splits
    c_pats = lambda rows: {str(r["patient_id"]) for r in rows if r.get("task_bucket_v3") == "clinical_car"}
    cp = [c_pats(train_nr), c_pats(val_nr), c_pats(sft_by_file["test_internal"]), c_pats(sft_by_file["test_loco_clinical"])]
    for i in range(4):
        for j in range(i + 1, 4):
            assert cp[i].isdisjoint(cp[j]), f"Assertion 2 FAIL: clinical patient overlap ({i},{j})!"

    # 3. Unseen perturbation disjointness within each non-LOCO cohort
    hd_set = {(cid, str(info["held_out_donor"])) for cid, info in split_manifest["cohorts"].items() if info.get("held_out_donor")}
    def _pk(rows: list[dict[str, Any]], skip_hd: bool) -> set[tuple[str, str]]:
        return {(str(r["cohort_id"]), str(r["perturbation_name"])) for r in rows if r.get("task_bucket_v3") not in ("clinical_car", "replay") and str(r["cohort_id"]) not in loco_cohorts and (not skip_hd or (str(r["cohort_id"]), str(r["patient_id"])) not in hd_set)}
    assert _pk(train_nr, False).isdisjoint(_pk(sft_by_file["test_unseen_perturbations"], True)), "Assertion 3 FAIL: train/test pert leak"
    assert _pk(train_nr, False).isdisjoint(_pk(val_nr, True)), "Assertion 3 FAIL: train/val pert leak"

    # 4. Held-out donor & cell/control split disjointness
    for cid, hdp in hd_set:
        assert not any(str(r["cohort_id"]) == cid and str(r["patient_id"]) == hdp for r in train_nr), f"Assertion 4 FAIL: {hdp} in train"
    bad_cd = [c for c, ok in cell_disjoint_by_cohort.items() if not ok]
    assert not bad_cd, f"Assertion 4 FAIL: cell/control overlap in cohorts {bad_cd}"

    # 5. Global example_id uniqueness, axis purity & 1:1 vector alignment
    seen_eids: set[str] = set()
    for fk, rows in sft_by_file.items():
        nr_eids = []
        for r in rows:
            eid = str(r["example_id"])
            assert eid not in seen_eids, f"Assertion 5 FAIL: duplicate example_id {eid}"
            seen_eids.add(eid)
            if not r.get("is_replay", False):
                nr_eids.append(eid)
            if fk == "test_unseen_perturbations":
                assert str(r["task_type"]).startswith("perturbation_"), f"Assertion 5 FAIL: non-perturb in axis 1: {eid}"
            elif fk == "test_internal":
                assert str(r["task_type"]) == "clinical_evolution", f"Assertion 5 FAIL: non-clin in axis 2: {eid}"
            elif fk == "test_loco_clinical":
                assert bool(r["is_blind_loco"]) and str(r["task_type"]) == "clinical_evolution", f"Assertion 5 FAIL: invalid axis 3: {eid}"
        assert nr_eids == vec_splits[fk]["example_ids"], f"Assertion 5 FAIL: SFT vs vectors mismatch in {fk}"

    # 6. Exact prompt structure & zero outcome/response token leaks (SFT + GRPO, prompt + prompt_v3_context)
    for fk, rows in sft_by_file.items():
        for r in rows:
            for pf in ("prompt", "prompt_v3_context"):
                pr = str(r[pf])
                assert pr.startswith(PREAMBLE) and "\n\nSource: " in pr and "\n\nMean Global prediction: " in pr and pr.endswith("\nTarget: "), f"Assertion 6 FAIL: {pf} structure on {r['example_id']}"
                m = FORBIDDEN_PROMPT_HEADER_RE.search(pr.split("\n\nSource: ", 1)[0])
                assert m is None, f"Assertion 6 FAIL: forbidden '{m.group(0)}' in {pf} of {r['example_id']}"
    for gk, rows in grpo_by_split.items():
        for r in rows:
            for pf in ("prompt", "prompt_v3_context"):
                m = FORBIDDEN_PROMPT_HEADER_RE.search(str(r[pf]).split("\n\nSource: ", 1)[0])
                assert m is None, f"Assertion 6 FAIL (GRPO {gk}): forbidden '{m.group(0)}'"

    # 7. Clinical target zero artifact genes (^MT-, erythrocyte HB*)
    for rows in sft_by_file.values():
        for r in rows:
            if r.get("task_bucket_v3") == "clinical_car":
                for tok in str(r.get("response", "")).split():
                    assert not is_technical_artifact_gene(tok[1:] if tok[:1] in ("+", "-") else tok), f"Assertion 7 FAIL: {tok} in {r['example_id']}"

    # 8. Quarantine (GSE314616) & v2-overlap hygiene + optional MIL blind consistency
    all_nr = [r for rows in sft_by_file.values() for r in rows if not r.get("is_replay", False)]
    for r in all_nr:
        assert str(r["cohort_id"]) not in HARD_EXCLUDED_COHORTS_V3_1, f"Assertion 8 FAIL: quarantined {r['cohort_id']} leaked"
        assert not (str(r["cohort_id"]) == "GSE217245" and "CART_5" in str(r["patient_id"]).upper()), "Assertion 8 FAIL: GSE217245 CART_5 overlap leaked"
    if mil_v3_dir and (mil_v3_dir / "loco_folds_v3.json").is_file():
        lf = json.loads((mil_v3_dir / "loco_folds_v3.json").read_text(encoding="utf-8"))
        for ep in ("responder_folds", "cr_mm_folds", "survival_folds"):
            for fld in lf.get(ep, {}).get("folds", []):
                if fld.get("blind_external_loco", False):
                    assert str(fld["test_cohort"]) not in tr_va_c, f"Assertion 8 FAIL: blind cohort {fld['test_cohort']} in train/val"

    # 9. Five-bucket polarity purity & weight conservation
    tr_b = Counter(str(r["task_bucket_v3"]) for r in train_nr)
    present_b = [b for b in FIVE_BUCKETS if tr_b[b] > 0]
    assert len(present_b) == len(FIVE_BUCKETS), f"Assertion 9 FAIL: missing buckets in train.jsonl: {set(FIVE_BUCKETS) - set(present_b)}"
    for r in all_nr:
        cid, bk, pol = str(r["cohort_id"]), str(r["task_bucket_v3"]), str(r["perturbation_polarity"])
        assert bk in BUCKET_TO_POLARITY and pol == BUCKET_TO_POLARITY[bk], f"Assertion 9 FAIL: polarity mismatch {r['example_id']}"
        if cid in ALL_GOF_COHORTS_V3_1:
            assert bk == "crispr_gof", f"Assertion 9 FAIL: {cid} routed to {bk}, expected crispr_gof"
        if cid == "GSE289395" and ("OE" in str(r.get("perturbation_name", "")).upper() or str(r.get("perturbation_type", "")).lower() == "crispr_a"):
            assert bk == "crispr_gof", f"Assertion 9 FAIL: GSE289395 OE row routed to {bk}, expected crispr_gof"
        if cid in ALL_CONSTRUCT_COHORTS_V3_1:
            assert bk == "car_construct", f"Assertion 9 FAIL: {cid} routed to {bk}, expected car_construct"
    ws = np.array([float(r["domain_weight_v3"]) for r in train_nr], dtype=np.float64)
    assert np.all(np.isfinite(ws)) and np.all(ws > 0.0) and abs(float(ws.mean()) - 1.0) < 1e-3, "Assertion 9 FAIL: bad domain_weight_v3"
    tw = float(ws.sum())
    for b in FIVE_BUCKETS:
        bw = sum(float(r["domain_weight_v3"]) for r in train_nr if r["task_bucket_v3"] == b) / tw
        assert abs(bw - BUCKET_TARGET_MASS[b]) < 0.01, f"Assertion 9 FAIL: bucket {b} mass {bw:.4f} vs {BUCKET_TARGET_MASS[b]:.4f}"

    # 10. Baseline TME & context hygiene
    for r in all_nr:
        tme = r.get("tme_summary")
        assert isinstance(tme, dict) and set(tme.keys()) == set(TME_SUMMARY_KEYS), f"Assertion 10 FAIL: malformed tme_summary {r['example_id']}"
        assert all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in tme.values()), f"Assertion 10 FAIL: non-finite tme {r['example_id']}"
        assert str(r.get("tme_summary_source", "")) != "post_infusion", f"Assertion 10 FAIL: post_infusion TME on {r['example_id']}"

    return {
        "1_loco_cohort_isolation": True, "2_clinical_patient_disjointness": True,
        "3_unseen_perturbation_disjointness": True, "4_held_out_donor_and_cell_disjointness": True,
        "5_global_example_id_uniqueness_and_vector_alignment": True, "6_prompt_structure_and_zero_outcome_leak": True,
        "7_clinical_target_zero_artifact_genes": True, "8_quarantine_and_v2_overlap_hygiene": True,
        "9_five_bucket_polarity_purity_and_weight_balance": True, "10_baseline_tme_and_context_hygiene": True,
    }
