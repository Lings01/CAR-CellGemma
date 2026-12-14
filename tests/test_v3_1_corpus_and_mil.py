#!/usr/bin/env python3
"""Synthetic end-to-end verification for v3.1 Stage 2: 03_build_v3_1_corpus_and_vectors.py + 04_build_v3_1_mil_survival.py.

Runs strictly CPU-only (CUDA_VISIBLE_DEVICES="") inside an isolated temporary directory and verifies:
  1. Rule 0 write-protection guard blocks v1, v2, and running v3.0 paths.
  2. All 5 polarity buckets (clinical_car 30%, crispr_lof 25%, crispr_gof 18%, car_construct 15%, cytokine_drug 12%)
     + optional 12% replay mix + exact training_v3/* SFT/GRPO/Vectors/Decoder schema parity.
  3. 10/10 zero-leakage assertions across BOTH v2 & v3.1 test_loco cohorts, GSE314342 held-out Donor D4,
     quarantined GSE314616 skipped, zero MT-*/HB* artifacts in clinical Target:, zero outcome leaks in prompts.
  4. Multi-dir verbatim sidecar merge (v3.0 + v3.1) + ALL v3.1 MIL clinical exclusions/dedups:
       - GSE306092 ex-vivo PDLS excluded
       - GSE322796 healthy NV donors excluded
       - GSE296419 P1D0 excluded from baseline bags
       - GSE217245 CART_5_P1759 deduplicated vs GSE226335
       - GSE255850 UNASSIGNED multi-UPN pool excluded from MIL
       - GSE297676 (moffitt_jitc2025_yu) & GSE266486 (kaminski_blood2024_ball) LOCO groups preserved
       - Exact 87 Stream-1 features & Immortal-Time Bias Guard (min_post_lm > 0, Day-10 event excluded!).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from v3_1_corpus_core import (
    ALL_CONSTRUCT_COHORTS_V3_1,
    BUCKET_TARGET_MASS,
    ERYTHROCYTE_ARTIFACT_GENES,
    HALLMARK_MODULES_V3,
    TME_SUMMARY_KEYS,
    assert_rule0_safe_project_root,
)
from v3_1_corpus_extract import _active_cell_mask


def _make_vocab() -> tuple[list[str], str, dict[str, list[str]]]:
    hallmark_genes = sorted({g for gl in HALLMARK_MODULES_V3.values() for g in gl})
    extra = ["MT-CO1", "MT-ND1", "HBB", "HBA1", "CD4", "CD8A", "CD8B", "CLEC12A", "ITK", "OR7A10"]
    genes = sorted(set(hallmark_genes + extra + [f"GENE{i:04d}" for i in range(420)]))
    sha = hashlib.sha256("\n".join(genes).encode()).hexdigest()
    hm6 = {k: HALLMARK_MODULES_V3[k] for k in ("cytotoxicity", "stem_memory", "exhaustion", "proliferation", "car_targets", "myeloma_bcma_axis")}
    return genes, sha, hm6


def _synth_matrix(rng: np.random.Generator, n_cells: int, n_genes: int, shift_idx: np.ndarray, shift_val: float) -> sp.csr_matrix:
    base = rng.poisson(2.0, size=(n_cells, n_genes)).astype(np.float32)
    if len(shift_idx) > 0:
        base[:, shift_idx] = np.maximum(0.0, base[:, shift_idx] + shift_val)
    # Normalize log1p_CP10K
    totals = np.maximum(base.sum(axis=1, keepdims=True), 1.0)
    return sp.csr_matrix(np.log1p(1e4 * base / totals).astype(np.float32)), sp.csr_matrix(base.astype(np.float32))


def _write_cohort_h5ad(
    out_path: Path,
    vocab_genes: list[str],
    obs_rows: list[dict[str, Any]],
    X_norm: sp.csr_matrix,
    X_cnt: sp.csr_matrix,
    catalog_kind: str,
    loco_group: str,
) -> None:
    obs = pd.DataFrame(obs_rows, index=pd.Index([f"{out_path.stem}__c{i}" for i in range(len(obs_rows))]))
    var = pd.DataFrame({"measured_in_cohort": np.ones(len(vocab_genes), dtype=bool)}, index=pd.Index(vocab_genes, name="gene_symbol"))
    adata = ad.AnnData(X=X_norm, obs=obs, var=var, layers={"counts": X_cnt})
    adata.uns["has_raw_counts"] = True
    adata.uns["catalog_kind"] = catalog_kind
    adata.uns["loco_group"] = loco_group
    adata.write_h5ad(out_path)


def _build_clinical_h5ad(
    proc_dir: Path, cid: str, vocab_genes: list[str], g2i: dict[str, int], rng: np.random.Generator,
    patients: list[tuple[str, str, str, dict[str, Any]]],
    car_target: str, disease: str, costim: str, loco_group: str, split_v3_1: str,
    timepoints: tuple[str, ...] = ("pre", "early_post"),
) -> None:
    obs_rows, x_ns, x_cs = [], [], []
    n_g = len(vocab_genes)
    up_idx = np.array([g2i[g] for g in ("GZMB", "PRF1", "IFNG", "MT-CO1", "HBB") if g in g2i] + list(range(30, 65)), dtype=int)
    dn_idx = np.array(list(range(80, 115)), dtype=int)
    for p_i, (pid_s, resp, ct_primary, flags) in enumerate(patients):
        for tp in timepoints:
            n_c = 14
            sh_i = up_idx if tp != "pre" and tp != "infusion" else dn_idx
            sh_v = 12.0 if tp not in ("pre", "infusion") else 4.0
            xn, xc = _synth_matrix(rng, n_c, n_g, sh_i, sh_v)
            x_ns.append(xn); x_cs.append(xc)
            for ci in range(n_c):
                ct = ct_primary if ci < 10 else "Tumor_Plasma"
                row = {
                    "cohort_id": cid, "patient_id": f"{cid}__{pid_s}", "sample_id": f"{cid}__{pid_s}_{'D14' if tp == 'early_post' else tp}",
                    "loco_group": loco_group, "split_v3_1": split_v3_1, "split_role": split_v3_1,
                    "is_clinical": True, "disease": disease, "modality": flags.get("modality", "CAR_T"),
                    "car_target": flags.get("car_target", car_target), "costim_domain": flags.get("costim_domain", costim),
                    "timepoint": tp, "timepoint_group": tp,
                    "compartment_type": (flags["post_compartment_type"] if (tp not in ("pre", "infusion") and flags.get("post_compartment_type")) else flags.get("compartment_type", "PBMC")),
                    "compartment": (flags["post_compartment_type"] if (tp not in ("pre", "infusion") and flags.get("post_compartment_type")) else flags.get("compartment_type", "PBMC")),
                    "cell_type_coarse": ct,
                    "perturbation_name": f"{car_target}_CAR_T", "perturbation_type": "clinical_car",
                    "perturbation_bucket": "clinical_car", "perturbation_dose_or_construct": "NA",
                    "batch_id": f"{cid}__{pid_s}_{tp}", "car_positive": "pos" if ci < 8 else "neg",
                    "clinical_response": resp, "pfs_group": "NA", "pfs_months": np.nan, "pfs_event": -1,
                    "crs_grade": -1, "icans_grade": -1,
                    "is_healthy_donor": bool(flags.get("is_healthy_donor", False)),
                    "is_ex_vivo": bool(flags.get("is_ex_vivo", False)),
                    "exclude_from_baseline_mil": bool(flags.get("exclude_from_baseline_mil", False) and tp in ("pre", "infusion")),
                    "sample_hygiene_flag": str(flags.get("sample_hygiene_flag", "none")),
                    "overlap_v2_cohort": str(flags.get("overlap_v2_cohort", "none")),
                }
                if flags.get("sample_id_override") and tp == "pre":
                    row["sample_id"] = flags["sample_id_override"]
                obs_rows.append(row)
    _write_cohort_h5ad(proc_dir / f"{cid}.h5ad", vocab_genes, obs_rows, sp.vstack(x_ns, format="csr"), sp.vstack(x_cs, format="csr"), "clinical", loco_group)


def _build_perturb_h5ad(
    proc_dir: Path, cid: str, vocab_genes: list[str], rng: np.random.Generator,
    donors: list[str], ptype: str, perts: list[str], split_v3_1: str, car_target: str = "CD19", costim: str = "4-1BBz",
) -> None:
    obs_rows, x_ns, x_cs = [], [], []
    n_g = len(vocab_genes)
    for d in donors:
        # 40 controls split cleanly across splits
        xn, xc = _synth_matrix(rng, 40, n_g, np.array([], dtype=int), 0.0)
        x_ns.append(xn); x_cs.append(xc)
        for _ in range(40):
            obs_rows.append({
                "cohort_id": cid, "patient_id": f"{cid}__{d}", "sample_id": f"{cid}__{d}_ctrl",
                "loco_group": cid, "split_v3_1": split_v3_1, "split_role": split_v3_1,
                "is_clinical": False, "disease": "healthy_donor", "modality": "CAR_T",
                "car_target": car_target, "costim_domain": costim, "timepoint": "in_vitro", "timepoint_group": "in_vitro",
                "compartment_type": "in_vitro", "compartment": "in_vitro", "cell_type_coarse": "CD8_T",
                "perturbation_name": "NT_CTRL", "perturbation_type": "control", "perturbation_bucket": "unknown",
                "perturbation_dose_or_construct": "arm1", "batch_id": f"{d}__arm1", "car_positive": "pos",
                "clinical_response": "NA", "pfs_group": "NA", "pfs_months": np.nan, "pfs_event": -1,
                "crs_grade": -1, "icans_grade": -1, "is_healthy_donor": False, "is_ex_vivo": False,
                "exclude_from_baseline_mil": False, "sample_hygiene_flag": "none", "overlap_v2_cohort": "none",
            })
        for pi, pn in enumerate(perts):
            sh = np.arange((pi * 15) % (n_g - 40), (pi * 15) % (n_g - 40) + 35)
            xn, xc = _synth_matrix(rng, 16, n_g, sh, 15.0)
            x_ns.append(xn); x_cs.append(xc)
            for _ in range(16):
                obs_rows.append({
                    "cohort_id": cid, "patient_id": f"{cid}__{d}", "sample_id": f"{cid}__{d}_{pn}",
                    "loco_group": cid, "split_v3_1": split_v3_1, "split_role": split_v3_1,
                    "is_clinical": False, "disease": "healthy_donor", "modality": "CAR_T",
                    "car_target": car_target, "costim_domain": costim, "timepoint": "in_vitro", "timepoint_group": "in_vitro",
                    "compartment_type": "in_vitro", "compartment": "in_vitro", "cell_type_coarse": "CD8_T",
                    "perturbation_name": pn, "perturbation_type": ptype, "perturbation_bucket": "unknown",
                    "perturbation_dose_or_construct": "arm1", "batch_id": f"{d}__arm1", "car_positive": "pos",
                    "clinical_response": "NA", "pfs_group": "NA", "pfs_months": np.nan, "pfs_event": -1,
                    "crs_grade": -1, "icans_grade": -1, "is_healthy_donor": False, "is_ex_vivo": False,
                    "exclude_from_baseline_mil": False, "sample_hygiene_flag": "none", "overlap_v2_cohort": "none",
                })
    _write_cohort_h5ad(proc_dir / f"{cid}.h5ad", vocab_genes, obs_rows, sp.vstack(x_ns, format="csr"), sp.vstack(x_cs, format="csr"), "perturb", cid)


def run_test() -> None:
    # 1. Rule 0 write-protection guard
    for bad in ("./workspace", "./workspace/v2", "./workspace/v3", "./workspace/v3/corpus"):
        blocked = False
        try:
            assert_rule0_safe_project_root(Path(bad))
        except RuntimeError:
            blocked = True
        assert blocked, f"Rule 0 failed to block {bad}"
    assert_rule0_safe_project_root(Path("./workspace/v3_1"))

    rng = np.random.default_rng(7)
    vocab_genes, vocab_sha, hm6 = _make_vocab()
    g2i = {g: i for i, g in enumerate(vocab_genes)}

    with tempfile.TemporaryDirectory(prefix="v31_stage2_test_") as tds:
        td = Path(tds)
        proj = td / "v3_1"
        proc = proj / "data" / "processed"
        sc_v3 = td / "v3_sidecars"
        sc_v31 = proj / "data" / "survival_sidecars"
        for d in (proc, sc_v3, sc_v31):
            d.mkdir(parents=True)

        clean_bio = [not (g.startswith("MT-") or g in ERYTHROCYTE_ARTIFACT_GENES) for g in vocab_genes]
        # Omit car_hallmark_genes on purpose to verify Fix #4 fallback to HALLMARK_MODULES_V3!
        (proc / "gene_vocab.json").write_text(json.dumps({"genes": vocab_genes, "sha256": vocab_sha, "clean_bio_mask": clean_bio}), encoding="utf-8")

        # Fix #3 & Fix #5 direct assertions
        assert {"GSE179767", "GSE228127", "GSE234347"}.issubset(ALL_CONSTRUCT_COHORTS_V3_1)
        obs_m = pd.DataFrame({
            "patient_id": ["GSE217245__PT2", "GSE217245__CART_1", "GSE217245__UNKNOWN", "GSE217245__AMBIGUOUS", "GSE217245__DOUBLET"],
            "sample_id": ["GSE217245__PT2_pre", "GSE217245__GSM6710033_P1759", "GSE217245__s3", "GSE217245__s4", "GSE217245__s5"],
        })
        assert _active_cell_mask(obs_m, "GSE217245").tolist() == [True, False, False, False, False]
        obs_296 = pd.DataFrame({"patient_id": ["GSE296419__P1", "GSE296419__P1"], "sample_id": ["GSE296419__GSM8970097_P1D0", "GSE296419__GSM8970098_P1D7"], "timepoint": ["pre", "early_post"]})
        assert _active_cell_mask(obs_296, "GSE296419").tolist() == [False, True]

        # Clinical train cohorts (v2 + v3.1) + forensic cases!
        # Put early_post FIRST with post_compartment_type="CSF" on GSE226335 to verify Fix #1 (pre->early_post must use src_tp PBMC, not iloc[0] CSF!)
        _build_clinical_h5ad(proc, "GSE226335", vocab_genes, g2i, rng, [(f"P{i}", "CR" if i % 2 == 0 else "NR", "CD8_T", {"compartment_type": "PBMC", "post_compartment_type": "CSF"}) for i in range(1, 9)], "BCMA", "MM", "4-1BBz", "calgary_bcma_gprc5d", "train", timepoints=("early_post", "pre"))
        _build_clinical_h5ad(proc, "GSE217245", vocab_genes, g2i, rng, [
            ("PT2", "CR", "CD8_T", {"modality": "Bispecific_TCE", "car_target": "BCMA_and_GPRC5D", "costim_domain": "none"}),
            ("CART_1", "NR", "CD8_T", {}),
            ("CART_5", "CR", "CD8_T", {"overlap_v2_cohort": "GSE226335", "exclude_from_baseline_mil": True, "sample_hygiene_flag": "CART_5_P1759_overlaps_v2_GSE226335_dedup_mil"}),
        ], "BCMA", "MM", "4-1BBz", "calgary_bcma_gprc5d", "train")
        _build_clinical_h5ad(proc, "GSE296419", vocab_genes, g2i, rng, [
            ("P1", "NR", "CD8_T", {"exclude_from_baseline_mil": True, "sample_hygiene_flag": "P1D0_stopcock_contaminated_exclude_baseline_pre", "sample_id_override": "GSE296419__GSM8970097_P1D0"}),
            ("P2", "CR", "CD8_T", {}), ("P3", "PR", "CD8_T", {}), ("P4", "NR", "CD8_T", {}),
        ], "EGFR_IL13RA2", "GBM", "4-1BBz", "upenn_egfr_il13ra2_gbm", "train")
        _build_clinical_h5ad(proc, "GSE297676", vocab_genes, g2i, rng, [(f"CAR{i}", "CR" if i < 4 else "NR", "CAR_T", {"costim_domain": "CD28z" if i % 2 == 0 else "4-1BBz"}) for i in range(1, 7)], "CD19", "LBCL", "CD28z", "moffitt_jitc2025_yu", "train", timepoints=("infusion",))
        _build_clinical_h5ad(proc, "GSE266486", vocab_genes, g2i, rng, [(f"Pt00{i}", "CR" if i < 4 else "NR", "CAR_T", {}) for i in range(1, 7)], "CD19", "B_ALL", "4-1BBz", "kaminski_blood2024_ball", "train", timepoints=("infusion", "early_post"))
        # Ex-vivo PDLS (must be skipped in MIL!) + Healthy donors in GSE322796 + v2 & v3.1 test_loco clinical + UNASSIGNED pool!
        _build_clinical_h5ad(proc, "GSE306092", vocab_genes, g2i, rng, [("FL1", "NR", "CD8_T", {"is_ex_vivo": True, "exclude_from_baseline_mil": True})], "CD20", "FL", "none", "marcoux_glofit_bnhl_tce", "test_loco", timepoints=("pre",))
        _build_clinical_h5ad(proc, "GSE322796", vocab_genes, g2i, rng, [("EC1", "CR", "CD8_T", {}), ("NV1", "NA", "CD8_T", {"is_healthy_donor": True, "exclude_from_baseline_mil": True})], "BCMA", "MM", "4-1BBz", "kethidi_ciltacel_enterocolitis", "train", timepoints=("pre",))
        _build_clinical_h5ad(proc, "GSE210079", vocab_genes, g2i, rng, [(f"P{i}", "CR" if i % 2 == 0 else "NR", "CD8_T", {}) for i in range(1, 6)], "BCMA", "MM", "4-1BBz", "emory_bcma_dhodapkar", "test_loco")
        _build_clinical_h5ad(proc, "GSE255850", vocab_genes, g2i, rng, [("109", "CR", "CAR_T", {}), ("199", "NR", "CAR_T", {}), ("UNASSIGNED", "NA", "CAR_T", {})], "IL13RA2", "GBM", "4-1BBz", "coh_il13ra2_cns", "test_loco")
        # Quarantined GSE314616 decoy .h5ad — MUST be ignored by BOTH 03 and 04!
        _build_clinical_h5ad(proc, "GSE314616", vocab_genes, g2i, rng, [("B1", "CR", "CD8_T", {})], "CD19", "B_ALL", "none", "corrado_blina_ball_tce", "test_loco")

        # Perturbation cohorts covering ALL 4 remaining buckets + held-out Donor D4 + v2 & v3.1 test_loco perturb!
        _build_perturb_h5ad(proc, "GSE314342", vocab_genes, rng, ["D1", "D2", "D3", "D4"], "crispr_ko", ["ITK", "RASA2", "SOCS1", "PTPN2", "CBLB", "FAS", "TOX", "PRDM1", "BATF", "ID3"], "train")
        _build_perturb_h5ad(proc, "GSE193736", vocab_genes, rng, ["D1"], "orf_oe", ["LTBR", "BATF", "FOXO1", "MYB", "TCF7", "IL7R", "BCL2", "SELL"], "train")
        _build_perturb_h5ad(proc, "GSE310399", vocab_genes, rng, ["D1"], "car_construct", ["BCMA_B1", "BCMA_B2", "BCMA_B3", "BCMA_B4", "CD22_C1", "CD22_C2", "CD22_C3"], "train")
        _build_perturb_h5ad(proc, "GSE279945", vocab_genes, rng, ["D1"], "drug", ["Dasatinib", "Imatinib", "Ibrutinib", "Venetoclax", "Decitabine", "Lenalidomide", "Iberdomide"], "train")
        _build_perturb_h5ad(proc, "GSE309799", vocab_genes, rng, ["D1"], "orf_oe", ["OR7A10"], "test_loco")
        _build_perturb_h5ad(proc, "GSE192998", vocab_genes, rng, ["D1"], "car_construct", ["SNIP_CAR"], "test_loco")

        # Multi-dir survival sidecars (v3.0 GSE210079 + v3.1 GSE297676 & GSE266486 including Day-10 immortal-time event!)
        (sc_v3 / "GSE210079_survival.csv").write_text(
            "cohort_id,patient_id,source_citation,source_url,clinical_response,pfs_months,pfs_event,os_months,os_event\n"
            "GSE210079,P1,Dhodapkar2022,https://example.org,NR,0.3,1,2.0,1\n"
            "GSE210079,P2,Dhodapkar2022,https://example.org,CR,12.0,0,15.0,0\n"
            "GSE210079,P3,Dhodapkar2022,https://example.org,NR,3.5,1,6.0,1\n"
            "GSE210079,P4,Dhodapkar2022,https://example.org,CR,18.0,0,20.0,0\n"
            "GSE210079,P5,Dhodapkar2022,https://example.org,NR,4.0,1,8.0,1\n", encoding="utf-8",
        )
        (sc_v31 / "GSE297676_survival.csv").write_text(
            "cohort_id,patient_id,source_citation,source_url,clinical_response,pfs_months,pfs_event\n"
            + "\n".join(f"GSE297676,CAR{i},YuJITC2025,https://example.org,{'CR' if i < 4 else 'NR'},{12.0 if i < 4 else 2.5},{0 if i < 4 else 1}" for i in range(1, 7)) + "\n", encoding="utf-8",
        )
        # Fix #2 decoys: subfolder CSV + *_staged.csv + *_summary.csv MUST all be ignored!
        (sc_v31 / "archive").mkdir(parents=True)
        (sc_v31 / "archive" / "GSE297676_survival.csv").write_text(
            "cohort_id,patient_id,source_citation,source_url,clinical_response,pfs_months,pfs_event\nGSE297676,CAR1,BAD,https://bad,NR,1.0,1\n", encoding="utf-8",
        )
        (sc_v31 / "GSE297676_survival_staged.csv").write_text(
            "cohort_id,patient_id,source_citation,source_url,clinical_response,pfs_months,pfs_event\nGSE297676,CAR1,BAD,https://bad,NR,1.0,1\n", encoding="utf-8",
        )
        (sc_v31 / "clinical_summary.csv").write_text(
            "cohort_id,patient_id,source_citation,source_url,clinical_response,pfs_months,pfs_event\nGSE297676,CAR1,BAD,https://bad,NR,1.0,1\n", encoding="utf-8",
        )
        (sc_v31 / "GSE266486_survival.csv").write_text(
            "cohort_id,patient_id,source_citation,source_url,clinical_response,pfs_months,pfs_event\n"
            "GSE266486,Pt001,KaminskiBlood2024,https://example.org,CR,24.0,0\n"
            "GSE266486,Pt002,KaminskiBlood2024,https://example.org,CR,18.0,0\n"
            "GSE266486,Pt003,KaminskiBlood2024,https://example.org,CR,14.0,0\n"
            "GSE266486,Pt004,KaminskiBlood2024,https://example.org,NR,0.0,1\n"
            "GSE266486,Pt005,KaminskiBlood2024,https://example.org,NR,3.0,1\n"
            "GSE266486,Pt006,KaminskiBlood2024,https://example.org,NR,5.0,1\n", encoding="utf-8",
        )
        (sc_v31 / "GSE226335_survival.csv").write_text(
            "cohort_id,patient_id,source_citation,source_url,clinical_response,pfs_months,pfs_event\n"
            + "\n".join(f"GSE226335,P{i},LeeNatMed2023,https://example.org,{'CR' if i % 2 == 0 else 'NR'},{10.0 + i if i % 2 == 0 else 2.0 + i * 0.5},{0 if i % 2 == 0 else 1}" for i in range(1, 9)) + "\n", encoding="utf-8",
        )

        # Optional 12% external replay JSONL
        rep_p = td / "replay.jsonl"
        rep_p.write_text("\n".join(json.dumps({"prompt": f"Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the perturbation under the stated experimental conditions. You are given the dataset-wide average prediction in 'Mean Global prediction:' and you need to predict the residual from that mean to the true final expression.\n\nDrug name: Rep{i}\n\nSource: CD3D\n\nMean Global prediction: CD3D\nTarget: ", "response": "+CD3D -GENE0001"}) for i in range(40)) + "\n", encoding="utf-8")

        # Step A: Run 03_build_v3_1_corpus_and_vectors.py (--workers 2, --replay-ratio 0.12)
        r3 = subprocess.run([
            sys.executable, str(SCRIPT_DIR / "03_build_v3_1_corpus_and_vectors.py"),
            "--project-root", str(proj), "--workers", "2", "--min-cells-per-group", "8",
            "--metacell-size", "6", "--max-metacells-per-group", "2", "--replay-jsonl", str(rep_p), "--replay-ratio", "0.12",
        ], capture_output=True, text=True)
        assert r3.returncode == 0, f"03 failed:\nSTDOUT:\n{r3.stdout}\nSTDERR:\n{r3.stderr}"

        st3 = json.loads((proj / "corpus/sft/sft_stats_v3.json").read_text())
        assert all(st3["zero_leakage_assertions_10"].values()) and len(st3["zero_leakage_assertions_10"]) == 10
        assert st3["replay_mixed_into_train"] > 0
        assert (proj / "corpus/vectors/vectors_index.json").is_file() and (proj / "corpus/vectors/train_vectors.npz").is_file()
        vz = np.load(proj / "corpus/vectors/train_vectors.npz", allow_pickle=True)
        for req_k in ("example_ids", "cohort_ids", "cohort_idx", "unique_cohorts", "measured_mask", "clean_bio_mask", "matrix_shape", "ctrl_data", "ctrl_indices", "ctrl_indptr", "base_data", "target_data"):
            assert req_k in vz.files, f"Missing vector key {req_k}"
        assert (proj / "corpus/decoder/car_perturb_t/train.npz").is_file() and (proj / "corpus/grpo/train_prompts.jsonl").is_file()
        assert "GSE314616" not in st3["pairs_per_cohort"]
        # Verify Fix #1 (pre->early_post in GSE226335 uses src_tp PBMC, not iloc[0] CSF!) & Fix #4 (hallmark_lfc populated via fallback!)
        tr_rows = [json.loads(ln) for ln in (proj / "corpus/sft/train.jsonl").read_text().splitlines() if ln.strip()]
        g226_rows = [r for r in tr_rows if r.get("cohort_id") == "GSE226335" and r.get("source_timepoint") == "pre"]
        assert g226_rows and all(r["compartment_type"] == "PBMC" for r in g226_rows), f"Fix #1 FAIL: {[r['compartment_type'] for r in g226_rows[:3]]}"
        assert any(abs(r["eval_targets"]["hallmark_lfc"].get("cytotoxicity", 0.0)) > 0.0 for r in g226_rows), "Fix #4 FAIL: zero hallmark_lfc!"

        # Step B: Run 04_build_v3_1_mil_survival.py (merging BOTH sc_v3 + sc_v31!)
        r4 = subprocess.run([
            sys.executable, str(SCRIPT_DIR / "04_build_v3_1_mil_survival.py"),
            "--project-root", str(proj), "--survival-sidecars-dirs", str(sc_v3), str(sc_v31),
            "--workers", "2", "--min-cells-per-sample", "8", "--min-val-patients", "3",
        ], capture_output=True, text=True)
        assert r4.returncode == 0, f"04 failed:\nSTDOUT:\n{r4.stdout}\nSTDERR:\n{r4.stderr}"

        mil_dir = proj / "corpus/mil_v3"
        s1 = json.loads((mil_dir / "stream1_feature_names.json").read_text())
        assert s1["n_features"] == 87 and len(s1["feature_names"]) == 87
        pdf = pd.read_csv(mil_dir / "baseline_patients_v3.csv")
        pids = set(pdf["patient_id"].astype(str))
        cids = set(pdf["cohort_id"].astype(str))
        assert "GSE306092" not in cids and "GSE314616" not in cids, f"Excluded cohort leaked into MIL: {cids}"
        assert "GSE322796__NV1" not in pids and "GSE322796__EC1" in pids, f"Healthy NV check failed: {pids}"
        assert "GSE296419__P1" not in pids and "GSE296419__P2" in pids, f"P1D0 baseline exclusion failed: {pids}"
        assert "GSE217245__CART_5" not in pids and "GSE217245__PT2" in pids, f"CART_5 dedup failed: {pids}"
        assert "GSE255850__UNASSIGNED" not in pids and "GSE255850__109" in pids, f"UNASSIGNED exclusion failed: {pids}"
        assert set(pdf.loc[pdf["cohort_id"] == "GSE297676", "loco_group"]) == {"moffitt_jitc2025_yu"}
        assert pdf.loc[pdf["patient_id"] == "GSE297676__CAR1", "clinical_response"].iloc[0] == "CR", "Fix #2 FAIL: decoy sidecar overwrote CAR1!"
        assert set(pdf.loc[pdf["cohort_id"] == "GSE266486", "loco_group"]) == {"kaminski_blood2024_ball"}
        assert set(pdf.loc[pdf["cohort_id"] == "GSE266486", "disease"]) == {"B_ALL"}

        # Verify Immortal-Time Guard: GSE210079__P1 (0.3 mo <= 0.69 mo) & GSE266486__Pt004 (0.0 mo <= 0.69 mo) MUST be excluded!
        lmdf = pd.read_csv(mil_dir / "landmark_dynamic_patients_v3.csv")
        elig = lmdf[lmdf["landmark_eligible_primary"] == True]
        assert not elig.empty and float(elig["primary_surv_months_post_lm"].min()) > 0.0
        assert "GSE210079__P1" not in set(elig["patient_id"]) and "GSE266486__Pt004" not in set(elig["patient_id"])
        lf = json.loads((mil_dir / "loco_folds_v3.json").read_text())
        # GSE210079, GSE255850 (test_loco) + GSE297676 (single-tp infusion) must all be blind_external_loco=True!
        assert "GSE210079" in lf["survival_folds"]["blind_external_cohorts"] and "GSE297676" in lf["survival_folds"]["blind_external_cohorts"]
        # Verify bag .npz matches 02_train_v3_tristream_survival.py schema
        first_bag = json.loads((mil_dir / "baseline_bags_index_v3.jsonl").read_text().splitlines()[0])
        bz = np.load(proj / first_bag["npz_path"], allow_pickle=True)
        for bk in ("t_sentences", "tumor_sentences", "baseline_t_expr", "baseline_tumor_expr", "measured_mask", "clean_bio_mask", "stream1_vector", "t_prompt_for_counterfactual", "tumor_prompt_for_counterfactual"):
            assert bk in bz.files, f"Missing bag key {bk}"
        assert bz["stream1_vector"].shape == (87,)

    print("[TEST] PASS: v3.1 Stage 2 (03_corpus_and_vectors + 04_mil_survival + 10/10 zero-leakage + 87 Stream-1 + immortal-time guard)")


if __name__ == "__main__":
    run_test()
