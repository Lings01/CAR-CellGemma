#!/usr/bin/env python3
"""CAR-CellGemma v3.1 Step 04: 102-Cohort Clinical Survival Merge, 87-Feature Composition & MIL Builder.

Strict Rule 0:
  - NEVER writes to v1, v2, or v3 directories. Reads v3/data/survival_sidecars/* strictly read-only.
  - Merges ALL 15 v3.0 verbatim sidecars + ALL 16 v3.1 verbatim sidecars (31 clinical sidecars total).
  - Enforces all v3.1 forensic exclusions/dedups:
      * Skips quarantined GSE314616 & HARD_EXCLUDED_COHORTS_V3_1
      * Skips ex-vivo GSE306092 (is_ex_vivo=True 3D PDLS)
      * Skips healthy donors (is_healthy_donor=True, e.g. GSE322796 11 NV)
      * Excludes exclude_from_baseline_mil=True (GSE296419 P1D0 stopcock contamination) from baseline bags
      * Deduplicates GSE217245 CART_5_P1759 (overlaps v2 GSE226335)
      * Excludes UNASSIGNED pooled cells (GSE255850 unhashed pools / GSE261235 undemuxed -FB)
      * Preserves GSE297676 (moffitt_jitc2025_yu) & GSE266486 (kaminski_blood2024_ball) LOCO groups
      * Enforces Immortal-Time Bias Guard (min_post_lm > 0) for Landmark Day 7/14-28 survival
  - Outputs to ./workspace/v3_1/corpus/mil_v3/ with exact 02_train_v3_tristream_survival.py schema parity.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import anndata as ad
import numpy as np
import pandas as pd

from v3_1_corpus_core import (
    ALL_CLINICAL_TEST_LOCO_V3_1,
    ANTIGEN_GENES,
    COMP_STATE_COLS,
    DAYS_PER_MONTH,
    ERYTHROCYTE_ARTIFACT_GENES,
    HALLMARK_MODULES_V3,
    HALLMARK_ORDER_V3,
    HARD_EXCLUDED_COHORTS_V3_1,
    LOCO_GROUP_MAP_V3_1,
    NK_COMPARTMENTS,
    SCHEMA_VERSION_V3_1,
    T_CAR_COMPARTMENTS,
    TUMOR_COMPARTMENTS,
    assert_rule0_safe_project_root,
    as_bool_array,
    atomic_write_json,
    atomic_write_jsonl,
    resolve_compartment_type_v3_1,
    write_table_csv_and_parquet,
)
from v3_1_mil_features import (
    LANDMARK_DEFAULT_DAYS,
    build_counterfactual_prompt,
    build_loco_folds_generic,
    build_metacell_sentences,
    compute_stream1_sample_features_v3_1,
    infer_costim_for_mil,
    load_multi_dir_survival_sidecars,
    map_pfs_group_v3_1,
    map_response_v3_1,
    normalize_pid_variants,
    parse_collection_day,
)

HEALTHY_PID_RE = re.compile(r"(?i)(?:^|[\-_])(?:healthy|donor|hd\d+|nd\d+|nv\d+|ctrl|control)(?:$|[\-_0-9])")


def _load_mean_delta_vec(json_path: Path, vocab_genes: list[str]) -> np.ndarray:
    vec = np.zeros(len(vocab_genes), dtype=np.float32)
    if not json_path.is_file():
        return vec
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    g2i = {g: i for i, g in enumerate(vocab_genes)}
    for k, v in raw.items():
        if (idx := g2i.get(str(k).upper())) is not None:
            vec[idx] = float(v)
    return vec


def _get_sft_exposed_cohorts(corpus_dir: Path) -> set[str]:
    exposed: set[str] = set()
    for fn in ("train.jsonl", "val.jsonl"):
        p = corpus_dir / "sft" / fn
        if not p.is_file():
            continue
        with open(p, "r", encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                rec = json.loads(ln)
                if not rec.get("is_replay", False) and rec.get("cohort_id"):
                    exposed.add(str(rec["cohort_id"]))
    return exposed


def _extract_clinical_cohort_worker(task: dict[str, Any]) -> dict[str, Any]:
    cid, h5_path = str(task["cohort_id"]), Path(task["h5ad_path"])
    vocab_genes = task["vocab_genes"]
    g2i = {g: i for i, g in enumerate(vocab_genes)}
    clean_bio_mask = task["clean_bio_mask"]
    md_t_vec, md_tum_vec = task["md_t_vec"], task["md_tum_vec"]
    cmap_sc = task["sidecar_map"]
    bags_dir = Path(task["bags_dir"])
    zero_sft_exp = bool(task["zero_sft_exp"])
    designated_loco = bool(task["designated_loco"])
    hallmark_idx_v3 = {m: np.array([g2i[g] for g in gl if g in g2i], dtype=np.int32) for m, gl in HALLMARK_MODULES_V3.items()}

    tc = time.perf_counter()
    adata = ad.read_h5ad(h5_path)
    obs = adata.obs.reset_index(drop=True)
    measured = adata.var["measured_in_cohort"].to_numpy(dtype=bool) if "measured_in_cohort" in adata.var.columns else np.ones(adata.n_vars, dtype=bool)
    loco_grp = str(LOCO_GROUP_MAP_V3_1.get(cid) or adata.uns.get("loco_group") or cid)

    exclusions: dict[str, int] = {"ex_vivo_cells": 0, "healthy_donor_cells": 0, "v2_overlap_dedup_cells": 0, "baseline_mil_excluded_cells": 0, "unassigned_pool_cells": 0}
    if cid == "GSE306092" or ("is_ex_vivo" in obs.columns and as_bool_array(obs["is_ex_vivo"]).all()):
        exclusions["ex_vivo_cells"] = int(len(obs))
        del adata, obs; gc.collect()
        return {"cohort_id": cid, "skipped_reason": "is_ex_vivo_pdls", "exclusions": exclusions, "sample_rows": [], "bag_rows": [], "audit": {"n_patients_total": 0, "skipped_reason": "is_ex_vivo_pdls"}}

    # Build patient-level .h5ad clinical metadata summary before grouping
    pat_h5: dict[str, dict[str, Any]] = {}
    for raw_pid, p_all in obs.groupby("patient_id", sort=False, observed=True):
        def _pm_s(col: str, default: str = "NA") -> str:
            if col not in p_all.columns:
                return default
            vs = [str(v).strip() for v in p_all[col].tolist() if pd.notna(v) and str(v).strip() not in ("", "NA", "nan", "None", "unknown", "UNKNOWN")]
            return str(pd.Series(vs).mode().iloc[0]) if vs else default
        def _pm_f(col: str) -> float | None:
            if col not in p_all.columns:
                return None
            s = pd.to_numeric(p_all[col], errors="coerce").dropna()
            return round(float(s.median()), 4) if not s.empty else None
        def _pm_i(col: str, sent: int = -1) -> int:
            if col not in p_all.columns:
                return sent
            s = pd.to_numeric(p_all[col], errors="coerce").dropna().astype(int)
            s = s[s != sent]
            return int(s.mode().iloc[0]) if not s.empty else sent
        pat_h5[str(raw_pid)] = {
            "clinical_response": map_response_v3_1(_pm_s("clinical_response")), "pfs_group": map_pfs_group_v3_1(_pm_s("pfs_group")),
            "pfs_months": _pm_f("pfs_months"), "pfs_event": _pm_i("pfs_event"), "crs_grade": _pm_i("crs_grade"), "icans_grade": _pm_i("icans_grade"),
        }

    rng = np.random.default_rng(task["seed"] + 31337 + int(hashlib.sha256(cid.encode()).hexdigest()[:8], 16) % (2**31))
    sample_rows, bag_rows, conflicts = [], [], []
    matched_pids, matched_sc_raw, unmatched_pids = set(), set(), set()
    s1_names: list[str] | None = None

    for (pid, tp), grp in obs.groupby(["patient_id", "timepoint"], sort=True, observed=True):
        pid_raw_s = str(pid)
        pid_s = pid_raw_s if pid_raw_s.startswith(f"{cid}__") else f"{cid}__{pid_raw_s}"
        tp_s = str(tp)
        pid_short = pid_s.split("__", 1)[1] if "__" in pid_s else pid_s

        # 1. Exclude UNASSIGNED multi-UPN pools (GSE255850 NA batches / GSE261235 undemuxed -FB)
        if pid_short.upper() in ("UNASSIGNED", "UNKNOWN", "NA", "NONE", "AMBIGUOUS", "DOUBLET"):
            exclusions["unassigned_pool_cells"] += int(len(grp))
            continue

        # 2. Exclude ex-vivo, healthy donors, and v2-overlapping GSE217245 CART_5_P1759 cells!
        keep = np.ones(len(grp), dtype=bool)
        if "is_ex_vivo" in grp.columns:
            ev = as_bool_array(grp["is_ex_vivo"])
            exclusions["ex_vivo_cells"] += int(ev.sum()); keep &= ~ev
        if "is_healthy_donor" in grp.columns:
            hd = as_bool_array(grp["is_healthy_donor"])
            exclusions["healthy_donor_cells"] += int(hd.sum()); keep &= ~hd
        if HEALTHY_PID_RE.search(pid_short):
            exclusions["healthy_donor_cells"] += int(keep.sum()); continue
        if "overlap_v2_cohort" in grp.columns:
            ov = ~np.isin(grp["overlap_v2_cohort"].astype(str).str.lower().to_numpy(), ["none", "", "nan", "na"])
            exclusions["v2_overlap_dedup_cells"] += int(ov.sum()); keep &= ~ov
        if cid == "GSE217245":
            if re.search(r"CART_5|P1759", pid_s, re.IGNORECASE):
                exclusions["v2_overlap_dedup_cells"] += int(keep.sum()); continue
            if "sample_id" in grp.columns:
                ov_s = grp["sample_id"].astype(str).str.contains(r"P1759|GSM6710033", case=False, regex=True).to_numpy()
                exclusions["v2_overlap_dedup_cells"] += int((ov_s & keep).sum()); keep &= ~ov_s
        # 3. Exclude exclude_from_baseline_mil=True (e.g. GSE296419 P1D0) STRICTLY on baseline branches!
        if tp_s in ("pre", "infusion"):
            if "exclude_from_baseline_mil" in grp.columns:
                eb = as_bool_array(grp["exclude_from_baseline_mil"])
                exclusions["baseline_mil_excluded_cells"] += int((eb & keep).sum()); keep &= ~eb
            if cid == "GSE296419" and tp_s == "pre" and "sample_id" in grp.columns:
                p1d0 = grp["sample_id"].astype(str).str.contains(r"(?:^|[_\-])P1D0(?:$|[_\-])", case=False, regex=True).to_numpy()
                exclusions["baseline_mil_excluded_cells"] += int((p1d0 & keep).sum()); keep &= ~p1d0

        grp_f = grp.loc[keep]
        idxs = grp_f.index.to_numpy(dtype=int)
        if len(idxs) < task["min_cells_per_sample"]:
            continue

        def _ms(col: str, default: str = "NA") -> str:
            if col not in grp_f.columns:
                return default
            vs = [str(v).strip() for v in grp_f[col].tolist() if pd.notna(v) and str(v).strip() not in ("", "NA", "nan", "None", "unknown", "UNKNOWN")]
            return str(pd.Series(vs).mode().iloc[0]) if vs else default

        car_target = _ms("car_target", "UNKNOWN").upper()
        modality, disease = _ms("modality", "CAR_T"), _ms("disease", "unknown")
        obs_costim = _ms("costim_domain", "")
        raw_comp = _ms("compartment_type", _ms("compartment", "unknown"))
        sid_mode = _ms("sample_id", pid_s)
        comp_type = resolve_compartment_type_v3_1(cid, tp_s, raw_comp, sid_mode)
        p_days = [d for s in (grp_f["sample_id"].dropna().astype(str).unique() if "sample_id" in grp_f.columns else [sid_mode]) if (d := parse_collection_day(s)) is not None]
        coll_day = max(p_days) if p_days else None

        pm = pat_h5.get(pid_raw_s, {})
        sc_rec = next((cmap_sc[k] for k in normalize_pid_variants(cid, pid_s) if k in cmap_sc), None)
        if sc_rec is not None:
            matched_pids.add(pid_s); matched_sc_raw.add(str(sc_rec["sidecar_patient_id"]))
        else:
            unmatched_pids.add(pid_s)

        resp_h5 = pm.get("clinical_response", "NA")
        resp_final, best_resp_raw = resp_h5, resp_h5
        if sc_rec is not None:
            if sc_rec["clinical_response"] != "NA":
                if resp_h5 != "NA" and resp_h5 != sc_rec["clinical_response"]:
                    if not (resp_h5 == "RESP" and sc_rec["clinical_response"] in ("CR", "PR")):
                        conflicts.append({"patient_id": pid_s, "field": "clinical_response", "h5ad": resp_h5, "sidecar": sc_rec["clinical_response"]})
                    resp_final = sc_rec["clinical_response"]
                elif resp_h5 == "NA":
                    resp_final = sc_rec["clinical_response"]
            if sc_rec["best_response_raw"]:
                best_resp_raw = sc_rec["best_response_raw"]

        pfs_m_h5 = pm.get("pfs_months")
        pfs_m = sc_rec["pfs_months"] if (sc_rec and sc_rec["pfs_months"] is not None) else pfs_m_h5
        pfs_e = sc_rec["pfs_event"] if (sc_rec and sc_rec["pfs_event"] in (0, 1)) else pm.get("pfs_event", -1)
        if sc_rec and pfs_m_h5 is not None and sc_rec["pfs_months"] is not None and abs(pfs_m_h5 - sc_rec["pfs_months"]) > 0.5:
            conflicts.append({"patient_id": pid_s, "field": "pfs_months", "h5ad": pfs_m_h5, "sidecar": sc_rec["pfs_months"]})
        os_m, os_e = (sc_rec["os_months"], sc_rec["os_event"]) if sc_rec else (None, -1)
        efs_m, efs_e = (sc_rec["efs_months"], sc_rec["efs_event"]) if sc_rec else (None, -1)
        pfs_g = sc_rec["pfs_group"] if (sc_rec and sc_rec["pfs_group"] != "NA") else pm.get("pfs_group", "NA")
        crs_g = sc_rec["crs_grade"] if (sc_rec and sc_rec["crs_grade"] >= 0) else pm.get("crs_grade", -1)
        ic_g = sc_rec["icans_grade"] if (sc_rec and sc_rec["icans_grade"] >= 0) else pm.get("icans_grade", -1)
        prod = sc_rec["product_name"] if (sc_rec and sc_rec["product_name"]) else ""
        costim = infer_costim_for_mil(cid, pid_s, sid_mode, obs_costim, sc_rec["costim_domain"] if sc_rec else "", prod)
        dis_sub = sc_rec["disease_subtype"] if (sc_rec and sc_rec["disease_subtype"]) else disease

        if pfs_m is not None and pfs_e in (0, 1):
            prim_m, prim_e, prim_ep = pfs_m, pfs_e, "PFS"
        elif efs_m is not None and efs_e in (0, 1):
            prim_m, prim_e, prim_ep = efs_m, efs_e, "EFS"
        else:
            prim_m, prim_e, prim_ep = None, -1, "NA"
        resp_bin = 1 if resp_final in ("CR", "PR", "RESP") else (0 if resp_final == "NR" else -1)
        cr_bin = 1 if resp_final == "CR" else (0 if resp_final in ("PR", "NR") else -1)

        cts_arr = grp_f["cell_type_coarse"].astype(str).to_numpy()
        cp_arr = grp_f["car_positive"].astype(str).str.lower().to_numpy() if "car_positive" in grp_f.columns else np.full(len(idxs), "unknown", dtype=object)
        s1_feats, s1_aux, t_prof, tum_prof = compute_stream1_sample_features_v3_1(adata, idxs, cts_arr, cp_arr, g2i, measured, hallmark_idx_v3, car_target)
        if s1_names is None:
            s1_names = list(s1_feats.keys())

        bag_id, bag_rel = "", ""
        if tp_s in ("pre", "infusion"):
            t_m, tum_m = np.isin(cts_arr, list(T_CAR_COMPARTMENTS | NK_COMPARTMENTS)), np.isin(cts_arr, list(TUMOR_COMPARTMENTS))
            t_i, tum_i = idxs[t_m], idxs[tum_m]
            if len(t_i) > 0 or len(tum_i) > 0:
                bag_id = re.sub(r"[^A-Za-z0-9._\-]", "_", f"{pid_s}__{tp_s}")
                bag_rel = f"corpus/mil_v3/bags/{bag_id}.npz"
                t_s, t_c = build_metacell_sentences(adata, t_i, vocab_genes, task["source_top_k"], task["max_instances"], task["metacell_size"], rng)
                m_s, m_c = build_metacell_sentences(adata, tum_i, vocab_genes, task["source_top_k"], task["max_instances"], task["metacell_size"], rng)
                dom_t = str(pd.Series(cts_arr[t_m]).mode().iloc[0]) if t_m.any() else "CAR_T"
                dom_m = str(pd.Series(cts_arr[tum_m]).mode().iloc[0]) if tum_m.any() else "Tumor_Plasma"
                t_pr = build_counterfactual_prompt(car_target, modality, disease, dom_t, tp_s, "early_post", t_prof, md_t_vec, vocab_genes, task["source_top_k"]) if len(t_i) > 0 else ""
                m_pr = build_counterfactual_prompt(car_target, modality, disease, dom_m, tp_s, "early_post", tum_prof, md_tum_vec, vocab_genes, task["source_top_k"]) if len(tum_i) >= 10 else ""
                np.savez_compressed(
                    bags_dir / f"{bag_id}.npz",
                    t_sentences=t_s, tumor_sentences=m_s, t_cell_counts=t_c, tumor_cell_counts=m_c,
                    baseline_t_expr=t_prof.astype(np.float32), baseline_tumor_expr=tum_prof.astype(np.float32),
                    measured_mask=measured, clean_bio_mask=clean_bio_mask,
                    stream1_vector=np.array([s1_feats[k] for k in s1_names], dtype=np.float32),
                    t_prompt_for_counterfactual=np.array(t_pr, dtype=str), tumor_prompt_for_counterfactual=np.array(m_pr, dtype=str),
                    t_dominant_cell_type=np.array(dom_t, dtype=str), tumor_dominant_cell_type=np.array(dom_m, dtype=str),
                )
                bag_rows.append({
                    "bag_id": bag_id, "schema_version": SCHEMA_VERSION_V3_1, "cohort_id": cid, "loco_group": loco_grp,
                    "designated_test_loco": designated_loco, "blind_external_loco": zero_sft_exp, "patient_id": pid_s,
                    "baseline_branch": tp_s, "compartment_type": comp_type, "car_target": car_target, "modality": modality,
                    "disease": disease, "disease_subtype": dis_sub, "costim_domain": costim, "clinical_response": resp_final,
                    "responder_binary": resp_bin, "cr_binary": cr_bin, "pfs_months": pfs_m, "pfs_event": pfs_e,
                    "os_months": os_m, "os_event": os_e, "efs_months": efs_m, "efs_event": efs_e,
                    "primary_surv_months": prim_m, "primary_surv_event": prim_e, "primary_surv_endpoint": prim_ep,
                    "pfs_group": pfs_g, "crs_grade": crs_g, "icans_grade": ic_g,
                    "has_t_compartment": bool(len(t_s) > 0), "has_tumor_compartment": bool(len(m_s) > 0),
                    "n_t_instances": int(len(t_s)), "n_tumor_instances": int(len(m_s)), "n_total_cells": s1_aux["n_total_cells"], "npz_path": bag_rel,
                })

        sample_rows.append({
            "schema_version": SCHEMA_VERSION_V3_1, "cohort_id": cid, "loco_group": loco_grp,
            "designated_test_loco": designated_loco, "blind_external_loco": zero_sft_exp, "patient_id": pid_s,
            "is_healthy_donor": False, "sample_id": sid_mode, "timepoint": tp_s,
            "is_baseline": bool(tp_s in ("pre", "infusion")), "baseline_branch": tp_s if tp_s in ("pre", "infusion") else "post",
            "compartment_type": comp_type, "collection_day_parsed": coll_day, "car_target": car_target,
            "modality": modality, "disease": disease, "disease_subtype": dis_sub, "product_name": prod,
            "costim_domain": costim, "clinical_response": resp_final, "best_response_raw": best_resp_raw,
            "responder_binary": resp_bin, "cr_binary": cr_bin, "pfs_months": pfs_m, "pfs_event": pfs_e,
            "os_months": os_m, "os_event": os_e, "efs_months": efs_m, "efs_event": efs_e,
            "primary_surv_months": prim_m, "primary_surv_event": prim_e, "primary_surv_endpoint": prim_ep,
            "pfs_group": pfs_g, "crs_grade": crs_g, "icans_grade": ic_g,
            "prior_lines": sc_rec["prior_lines"] if sc_rec else None, "baseline_ldh": sc_rec["baseline_ldh"] if sc_rec else None,
            "baseline_crp": sc_rec["baseline_crp"] if sc_rec else None, "baseline_ferritin": sc_rec["baseline_ferritin"] if sc_rec else None,
            "tumor_burden": sc_rec["tumor_burden"] if sc_rec else None, "age": sc_rec["age"] if sc_rec else None,
            "sex": sc_rec["sex"] if sc_rec else "", "sidecar_matched": bool(sc_rec is not None),
            "sidecar_source_citation": sc_rec["source_citation"] if sc_rec else "", "sidecar_source_url": sc_rec["source_url"] if sc_rec else "",
            "bag_id": bag_id, "npz_path": bag_rel, **s1_aux, **s1_feats,
        })

    all_sc = sorted({str(r["sidecar_patient_id"]) for r in cmap_sc.values()})
    audit = {
        "n_patients_total": len(matched_pids | unmatched_pids), "n_patients_sidecar_matched": len(matched_pids),
        "n_patients_unmatched": len(unmatched_pids), "n_sidecar_unique_patients": len(all_sc),
        "n_sidecar_rows_unused": len(set(all_sc) - matched_sc_raw), "unused_sidecar_pids_sample": sorted(set(all_sc) - matched_sc_raw)[:15],
        "n_conflicts": len(conflicts), "conflicts_sample": conflicts[:10], "exclusions": exclusions, "elapsed_s": round(time.perf_counter() - tc, 2),
    }
    del adata, obs; gc.collect()
    return {"cohort_id": cid, "skipped_reason": None, "exclusions": exclusions, "sample_rows": sample_rows, "bag_rows": bag_rows, "audit": audit, "s1_names": s1_names}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CAR-CellGemma v3.1 Step 04: 102-Cohort Clinical MIL Survival & 87-Feature Composition Builder")
    p.add_argument("--project-root", type=Path, default=Path("./workspace/v3_1"))
    p.add_argument("--processed-dir", type=Path, default=None, help="Defaults to <project-root>/data/processed")
    p.add_argument("--corpus-dir", type=Path, default=None, help="Defaults to <project-root>/corpus")
    p.add_argument(
        "--survival-sidecars-dirs", type=Path, nargs="+",
        default=[Path("./workspace/v3/data/survival_sidecars"), Path("./workspace/v3_1/data/survival_sidecars")],
    )
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--source-top-k", type=int, default=1000)
    p.add_argument("--max-instances", type=int, default=32)
    p.add_argument("--metacell-size", type=int, default=16)
    p.add_argument("--min-val-patients", type=int, default=5)
    p.add_argument("--min-cells-per-sample", type=int, default=10)
    p.add_argument("--only-cohorts", type=str, nargs="*", default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    t0 = time.perf_counter()
    args = parse_args()
    assert_rule0_safe_project_root(args.project_root)

    proc_dir = args.processed_dir or (args.project_root / "data" / "processed")
    corp_dir = args.corpus_dir or (args.project_root / "corpus")
    mil_dir, bags_dir = corp_dir / "mil_v3", corp_dir / "mil_v3" / "bags"
    audit_dir = args.project_root / "data" / "survival_sidecars"
    bags_dir.mkdir(parents=True, exist_ok=True); audit_dir.mkdir(parents=True, exist_ok=True)

    vocab_payload = json.loads((proc_dir / "gene_vocab.json").read_text(encoding="utf-8"))
    vocab_genes = [str(g).upper() for g in vocab_payload["genes"]]
    clean_bio_mask = np.array(vocab_payload.get("clean_bio_mask") or [not (g.startswith("MT-") or g in ERYTHROCYTE_ARTIFACT_GENES) for g in vocab_genes], dtype=bool)
    md_t_vec = _load_mean_delta_vec(corp_dir / "mean_delta_global" / "car_clinical_t.json", vocab_genes)
    md_tum_vec = _load_mean_delta_vec(corp_dir / "mean_delta_global" / "car_clinical_tumor.json", vocab_genes)
    sft_exposed = _get_sft_exposed_cohorts(corp_dir)
    split_man = json.loads((corp_dir / "split_manifest.json").read_text(encoding="utf-8")) if (corp_dir / "split_manifest.json").is_file() else {"cohorts": {}}
    designated_loco = set(split_man.get("clinical_loco_cohorts") or ALL_CLINICAL_TEST_LOCO_V3_1)
    sidecars_by_cohort, sidecar_file_log = load_multi_dir_survival_sidecars(args.survival_sidecars_dirs)

    clinical_paths: list[tuple[str, Path]] = []
    for p in sorted(proc_dir.glob("*.h5ad")):
        cid = p.stem
        if cid in HARD_EXCLUDED_COHORTS_V3_1 or (args.only_cohorts and cid not in set(args.only_cohorts)):
            continue
        ce = split_man.get("cohorts", {}).get(cid)
        if ce is not None:
            is_c = bool(ce.get("is_clinical", False))
        else:
            bk = ad.read_h5ad(p, backed="r")
            try:
                is_c = bool(as_bool_array(bk.obs["is_clinical"]).all()) if "is_clinical" in bk.obs.columns else (str(bk.uns.get("catalog_kind", "")).lower() == "clinical" or ("perturbation_type" in bk.obs.columns and (bk.obs["perturbation_type"].astype(str) == "clinical_car").all()))
            finally:
                bk.file.close()
        if is_c:
            clinical_paths.append((cid, p))

    tasks = [
        {
            "cohort_id": cid, "h5ad_path": str(hp), "vocab_genes": vocab_genes, "clean_bio_mask": clean_bio_mask,
            "md_t_vec": md_t_vec, "md_tum_vec": md_tum_vec, "sidecar_map": sidecars_by_cohort.get(cid, {}),
            "bags_dir": str(bags_dir), "zero_sft_exp": cid not in sft_exposed, "designated_loco": cid in designated_loco,
            "source_top_k": args.source_top_k, "max_instances": args.max_instances, "metacell_size": args.metacell_size,
            "min_cells_per_sample": args.min_cells_per_sample, "seed": args.seed,
        }
        for cid, hp in clinical_paths
    ]
    results: dict[str, dict[str, Any]] = {}
    if args.workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            r = _extract_clinical_cohort_worker(t); results[r["cohort_id"]] = r
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for fut in as_completed({pool.submit(_extract_clinical_cohort_worker, t): t["cohort_id"] for t in tasks}):
                r = fut.result(); results[r["cohort_id"]] = r

    sample_rows, bag_rows = [], []
    merge_audit, excl_summary = {}, {}
    s1_names: list[str] | None = None
    for cid in sorted(results):
        r = results[cid]
        sample_rows.extend(r["sample_rows"]); bag_rows.extend(r["bag_rows"])
        merge_audit[cid] = r["audit"]; excl_summary[cid] = r["exclusions"]
        if s1_names is None and r.get("s1_names"):
            s1_names = r["s1_names"]
    assert s1_names is not None and len(s1_names) == 87 and len(sample_rows) > 0, "Expected 87 Stream-1 features & >=1 clinical sample!"

    atomic_write_json(mil_dir / "stream1_feature_names.json", {"schema_version": SCHEMA_VERSION_V3_1, "n_features": 87, "feature_names": s1_names, "composition_cols": list(COMP_STATE_COLS), "antigen_genes": list(ANTIGEN_GENES), "hallmark_modules_v3": list(HALLMARK_ORDER_V3)})
    all_df = pd.DataFrame(sample_rows)
    base_branch_df = all_df[all_df["timepoint"].isin(["pre", "infusion"])].copy().reset_index(drop=True)
    assert base_branch_df["timepoint"].isin(["pre", "infusion"]).all(), "Post-infusion leak in baseline_branch_samples_v3!"
    write_table_csv_and_parquet(base_branch_df, mil_dir / "baseline_branch_samples_v3")
    atomic_write_jsonl(mil_dir / "baseline_bags_index_v3.jsonl", bag_rows)

    meta_cols = [
        "schema_version", "cohort_id", "loco_group", "designated_test_loco", "blind_external_loco", "patient_id",
        "is_healthy_donor", "car_target", "modality", "disease", "disease_subtype", "product_name", "costim_domain",
        "clinical_response", "best_response_raw", "responder_binary", "cr_binary", "pfs_months", "pfs_event",
        "os_months", "os_event", "efs_months", "efs_event", "primary_surv_months", "primary_surv_event",
        "primary_surv_endpoint", "pfs_group", "crs_grade", "icans_grade", "prior_lines", "baseline_ldh",
        "baseline_crp", "baseline_ferritin", "tumor_burden", "age", "sex", "sidecar_matched",
        "sidecar_source_citation", "sidecar_source_url",
    ]
    pat_rows: list[dict[str, Any]] = []
    for pid, pgrp in base_branch_df.groupby("patient_id", sort=True, observed=True):
        pre_s, ip_s = pgrp[pgrp["timepoint"] == "pre"], pgrp[pgrp["timepoint"] == "infusion"]
        has_pre, has_ip = not pre_s.empty, not ip_s.empty
        prim = pre_s.iloc[0] if has_pre else ip_s.iloc[0]
        rec = {c: prim[c] for c in meta_cols}
        rec.update({
            "has_pre": has_pre, "has_ip": has_ip, "primary_branch": "pre" if has_pre else "infusion",
            "primary_compartment_type": str(prim["compartment_type"]),
            "pre_bag_id": str(pre_s.iloc[0]["bag_id"]) if has_pre else "",
            "ip_bag_id": str(ip_s.iloc[0]["bag_id"]) if has_ip else "",
            "pre_compartment_type": str(pre_s.iloc[0]["compartment_type"]) if has_pre else "none",
            "ip_compartment_type": str(ip_s.iloc[0]["compartment_type"]) if has_ip else "none",
            "n_total_baseline_cells": int(pgrp["n_total_cells"].sum()),
        })
        rec["primary_bag_id"] = str(prim["bag_id"]) or rec["pre_bag_id"] or rec["ip_bag_id"]
        for fn in s1_names:
            rec[fn] = prim[fn]
            rec[f"pre_{fn}"] = pre_s.iloc[0][fn] if has_pre else float("nan")
            rec[f"ip_{fn}"] = ip_s.iloc[0][fn] if has_ip else float("nan")
        pat_rows.append(rec)
    pat_df = pd.DataFrame(pat_rows)
    assert pat_df["patient_id"].is_unique, "Duplicate patient_id in baseline_patients_v3!"
    write_table_csv_and_parquet(pat_df, mil_dir / "baseline_patients_v3")

    resp_rows = [r for r in pat_rows if int(r["responder_binary"]) in (0, 1)]
    coh_resps: dict[str, set[str]] = {}
    for r in pat_rows:
        if r["clinical_response"] != "NA":
            coh_resps.setdefault(str(r["cohort_id"]), set()).add(str(r["clinical_response"]))
    gran_cr = {c for c, rs in coh_resps.items() if "CR" in rs}
    cr_rows = [r for r in pat_rows if str(r["cohort_id"]) in gran_cr and int(r["cr_binary"]) in (0, 1)]
    surv_rows = [r for r in pat_rows if r["primary_surv_months"] is not None and not pd.isna(r["primary_surv_months"]) and float(r["primary_surv_months"]) > 0.0 and int(r["primary_surv_event"]) in (0, 1)]

    resp_f = build_loco_folds_generic(resp_rows, "responder_binary", lambda r: int(r["responder_binary"]), sft_exposed, designated_loco, args.min_val_patients, args.seed)
    cr_f = build_loco_folds_generic(cr_rows, "cr_binary_granular", lambda r: int(r["cr_binary"]), sft_exposed, designated_loco, args.min_val_patients, args.seed + 17)
    surv_f = build_loco_folds_generic(surv_rows, "primary_survival", lambda r: int(r["primary_surv_event"]), sft_exposed, designated_loco, args.min_val_patients, args.seed + 31)
    atomic_write_json(mil_dir / "loco_folds_v3.json", {
        "schema_version": SCHEMA_VERSION_V3_1, "sft_exposed_cohorts": sorted(sft_exposed),
        "designated_clinical_loco_cohorts": sorted(designated_loco), "granular_cr_cohorts": sorted(gran_cr),
        "min_val_patients_enforced": args.min_val_patients, "responder_folds": resp_f, "cr_mm_folds": cr_f, "survival_folds": surv_f,
    })

    # Landmark Dynamic Survival with strict Immortal-Time Bias Guard (min_post_lm > 0)
    lm_rows, imm_log = [], []
    for pid, pgrp in all_df.groupby("patient_id", sort=True, observed=True):
        b_sub = pgrp[pgrp["timepoint"].isin(["infusion", "pre"])]
        if b_sub.empty:
            continue
        for lm_tp in ("early_post", "d28"):
            p_sub = pgrp[pgrp["timepoint"] == lm_tp]
            if p_sub.empty:
                continue
            p_row = p_sub.iloc[0]
            sc_sub = b_sub[b_sub["compartment_type"] == p_row["compartment_type"]]
            b_row = sc_sub.iloc[0] if not sc_sub.empty else (b_sub[b_sub["timepoint"] == "pre"].iloc[0] if (b_sub["timepoint"] == "pre").any() else b_sub.iloc[0])
            pd_d = p_row["collection_day_parsed"]
            eff_d = max(LANDMARK_DEFAULT_DAYS[lm_tp], float(pd_d)) if (pd_d is not None and not pd.isna(pd_d)) else LANDMARK_DEFAULT_DAYS[lm_tp]
            eff_m = round(eff_d / DAYS_PER_MONTH, 6)

            def _lm(mv: Any, ev: int) -> tuple[bool, float | None, int, str]:
                if mv is None or pd.isna(mv) or ev not in (0, 1):
                    return False, None, -1, "missing_survival"
                if float(mv) <= eff_m:
                    return False, None, -1, f"excluded_immortal_time_guard(t={float(mv):.3f}<=lm={eff_m:.3f})"
                return True, round(float(mv) - eff_m, 6), int(ev), "eligible"

            ep, pm_lm, pe_lm, _ = _lm(b_row["pfs_months"], int(b_row["pfs_event"]))
            eo, om_lm, oe_lm, _ = _lm(b_row["os_months"], int(b_row["os_event"]))
            epr, prm_lm, pre_lm, rpr = _lm(b_row["primary_surv_months"], int(b_row["primary_surv_event"]))
            if rpr.startswith("excluded_immortal_time_guard"):
                imm_log.append({"cohort_id": str(b_row["cohort_id"]), "patient_id": str(pid), "landmark_timepoint": lm_tp, "reason": rpr})
            lrec = {
                "schema_version": SCHEMA_VERSION_V3_1, "cohort_id": str(b_row["cohort_id"]), "loco_group": str(b_row["loco_group"]),
                "designated_test_loco": bool(b_row["designated_test_loco"]), "blind_external_loco": bool(b_row["blind_external_loco"]),
                "patient_id": str(pid), "is_healthy_donor": False, "car_target": str(b_row["car_target"]),
                "disease": str(b_row["disease"]), "costim_domain": str(b_row["costim_domain"]),
                "baseline_timepoint": str(b_row["timepoint"]), "baseline_compartment_type": str(b_row["compartment_type"]),
                "landmark_timepoint": lm_tp, "post_compartment_type": str(p_row["compartment_type"]),
                "same_compartment_pair": bool(str(b_row["compartment_type"]) == str(p_row["compartment_type"])),
                "landmark_days_floor": eff_d, "landmark_months_floor": eff_m, "primary_bag_id": str(b_row["bag_id"]),
                "clinical_response": str(b_row["clinical_response"]), "responder_binary": int(b_row["responder_binary"]), "cr_binary": int(b_row["cr_binary"]),
                "landmark_eligible_pfs": ep, "pfs_months_post_lm": pm_lm, "pfs_event_post_lm": pe_lm,
                "landmark_eligible_os": eo, "os_months_post_lm": om_lm, "os_event_post_lm": oe_lm,
                "landmark_eligible_primary": epr, "primary_surv_months_post_lm": prm_lm, "primary_surv_event_post_lm": pre_lm,
                "landmark_exclusion_reason": rpr,
            }
            for fn in s1_names:
                bv, pv = b_row[fn], p_row[fn]
                lrec[f"base_{fn}"], lrec[f"post_{fn}"] = bv, pv
                lrec[f"delta_obs_{fn}"] = round(float(pv) - float(bv), 6) if (pd.notna(bv) and pd.notna(pv)) else float("nan")
            lm_rows.append(lrec)

    lm_df = pd.DataFrame(lm_rows) if lm_rows else pd.DataFrame(columns=["cohort_id", "patient_id", "landmark_timepoint"])
    if not lm_df.empty and "landmark_eligible_primary" in lm_df.columns:
        elig_c = lm_df[lm_df["landmark_eligible_primary"] == True]
        if not elig_c.empty:
            assert float(elig_c["primary_surv_months_post_lm"].min()) > 0.0, "Immortal-time bias violation (min_post_lm <= 0)!"
    write_table_csv_and_parquet(lm_df, mil_dir / "landmark_dynamic_patients_v3")
    atomic_write_json(mil_dir / "landmark_folds_v3.json", {
        "schema_version": SCHEMA_VERSION_V3_1,
        "by_landmark": {
            lt: {
                "responder_folds": build_loco_folds_generic([r for r in lm_rows if r["landmark_timepoint"] == lt and int(r["responder_binary"]) in (0, 1)], f"landmark_{lt}_responder", lambda r: int(r["responder_binary"]), sft_exposed, designated_loco, args.min_val_patients, args.seed + 53),
                "survival_folds": build_loco_folds_generic([r for r in lm_rows if r["landmark_timepoint"] == lt and bool(r["landmark_eligible_primary"])], f"landmark_{lt}_survival", lambda r: int(r["primary_surv_event_post_lm"]), sft_exposed, designated_loco, args.min_val_patients, args.seed + 71),
            }
            for lt in ("early_post", "d28")
        },
    })

    atomic_write_json(audit_dir / "survival_merge_audit.json", {"schema_version": SCHEMA_VERSION_V3_1, "generated_at_utc": datetime.now(timezone.utc).isoformat(), "sidecar_dirs": [str(d) for d in args.survival_sidecars_dirs], "sidecar_files": sidecar_file_log, "cohorts": merge_audit})
    manifest = {
        "schema_version": SCHEMA_VERSION_V3_1, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2), "n_clinical_cohorts_processed": len(clinical_paths),
        "n_stream1_features": 87, "n_baseline_branch_samples": int(len(base_branch_df)),
        "n_baseline_unique_patients": int(len(pat_df)), "n_baseline_pre_patients": int(pat_df["has_pre"].sum()),
        "n_baseline_ip_patients": int(pat_df["has_ip"].sum()), "n_baseline_bags_saved": int(len(bag_rows)),
        "n_responder_labeled_patients": int(len(resp_rows)), "n_cr_granular_patients": int(len(cr_rows)),
        "n_primary_survival_patients": int(len(surv_rows)), "n_landmark_paired_rows": int(len(lm_rows)),
        "n_immortal_time_excluded": int(len(imm_log)), "immortal_time_excluded_samples": imm_log,
        "v3_1_exclusions_and_dedup": {k: v for k, v in excl_summary.items() if any(val > 0 for val in v.values())},
        "responder_folds_summary": {k: resp_f[k] for k in ("n_folds", "n_blind_external_folds", "blind_external_cohorts", "min_va_pts_observed")},
        "survival_folds_summary": {k: surv_f[k] for k in ("n_folds", "n_blind_external_folds", "blind_external_cohorts", "min_va_pts_observed")},
    }
    atomic_write_json(mil_dir / "mil_v3_manifest.json", manifest)
    print(f"[04_v3.1] COMPLETE ({manifest['elapsed_s']}s): {manifest['n_baseline_unique_patients']} baseline pts, 87 Stream-1 feats, n_resp={manifest['n_responder_labeled_patients']}, n_surv={manifest['n_primary_survival_patients']}, n_lm={manifest['n_landmark_paired_rows']} (imm_excl={manifest['n_immortal_time_excluded']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
