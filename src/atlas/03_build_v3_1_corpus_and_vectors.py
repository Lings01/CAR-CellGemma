#!/usr/bin/env python3
"""CAR-CellGemma v3.1 Step 03: 102-Cohort Leak-Free Corpus, 5-Bucket Weights, Vectors & Decoder Builder.

Strict Rule 0:
  - NEVER touches ./workspace/{data,corpus,checkpoints,eval}, v2/, or v3/.
  - Runs CPU-only (CUDA_VISIBLE_DEVICES="") with --workers parallelism across all 102 WTA cohorts
    (49 read-only v2 symlinks + 53 new WTA cohorts; strictly skips quarantined GSE314616).
  - Outputs to ./workspace/v3_1/corpus/{sft,grpo,vectors,decoder,mean_delta_global}/
    with exact training_v3/* schema parity and a hard 10/10 zero-leakage assertion gate.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import scipy.sparse as sp

from v3_1_corpus_core import (
    BUCKET_TARGET_MASS,
    DECODER_TASK_OH,
    HALLMARK_MODULES_V3,
    HALLMARK_ORDER,
    SCHEMA_VERSION_V3_1,
    TME_SUMMARY_KEYS,
    assert_rule0_safe_project_root,
    atomic_write_json,
    atomic_write_jsonl,
    build_prompt,
    build_prompt_v3_context,
    classify_task_bucket_v3_1,
    compute_5bucket_domain_weights_v3,
    compute_hallmark_scores,
    compute_temperature_domain_weights,
    infer_costim_domain_v3_1,
    is_technical_artifact_gene,
    top_genes_sentence,
    zero_tme_summary,
)
from v3_1_corpus_extract import (
    RawPair,
    build_replay_prompt_bank_v3_1,
    extract_cohort_worker_v3_1,
    format_perturbation_text,
    pert_gene_tokens,
    scan_and_assign_splits_v3_1,
    verify_10_assertions_v3_1,
)


def load_catalog_hints(catalog_paths: list[Path]) -> dict[str, dict[str, Any]]:
    hints: dict[str, dict[str, Any]] = {}
    for cp in catalog_paths:
        if not cp.is_file():
            continue
        raw = json.loads(cp.read_text(encoding="utf-8"))
        kind = "clinical" if "clinical" in cp.name.lower() else ("perturb" if "perturb" in cp.name.lower() else "unknown")
        items = raw if isinstance(raw, list) else next((raw[k] for k in ("open_datasets", "datasets", "cohorts", "entries") if isinstance(raw.get(k), list)), [])
        for it in items:
            if not isinstance(it, dict):
                continue
            acc = str(it.get("cohort_id") or it.get("accession") or it.get("id") or "").strip()
            if acc:
                cid = re.sub(r"[^A-Za-z0-9._\-]", "_", acc)
                hints[cid] = {"catalog_kind": kind, "split_role": str(it.get("split_role") or "train"), "loco_group": str(it.get("loco_group") or it.get("study_group") or cid)}
    return hints


def compute_train_only_mean_deltas(pairs: list[RawPair], measured_by_cohort: dict[str, np.ndarray], n_genes: int) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    sums: dict[str, np.ndarray] = {}
    cnts: dict[str, np.ndarray] = {}
    pair_cnts: dict[str, int] = {}
    for p in pairs:
        if p.split != "train":
            continue
        dom = p.decoder_domain
        if dom not in sums:
            sums[dom] = np.zeros(n_genes, dtype=np.float64)
            cnts[dom] = np.zeros(n_genes, dtype=np.float64)
            pair_cnts[dom] = 0
        mask = measured_by_cohort[p.cohort_id]
        delta = (p.target_expr - p.ctrl_expr).astype(np.float64)
        sums[dom][mask] += delta[mask]
        cnts[dom][mask] += 1.0
        pair_cnts[dom] += 1
    out = {dom: np.where(cnts[dom] > 0, sums[dom] / np.maximum(cnts[dom], 1.0), 0.0).astype(np.float32) for dom in sums}
    return out, pair_cnts


def _mix_external_replay(
    train_rows: list[dict[str, Any]],
    replay_jsonl: Path | None,
    replay_ratio: float,
    n_genes: int,
    seed: int,
) -> int:
    if not (replay_jsonl and replay_jsonl.is_file() and replay_ratio > 0.0):
        return 0
    cand_rows = []
    for ri, line in enumerate(replay_jsonl.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if not (rec.get("prompt") and rec.get("response")):
            continue
        toks = str(rec["response"]).split()
        nu, nd = sum(1 for t in toks if t.startswith("+")), sum(1 for t in toks if t.startswith("-"))
        rec.setdefault("example_id", f"replay_ext_{ri}")
        rec["schema_version"] = SCHEMA_VERSION_V3_1
        rec.update({
            "split": "train", "eval_axis": "train", "sub_axis": "replay", "is_blind_loco": False,
            "novel_perturbation_globally": False, "target_clean_bio_filtered": False, "is_replay": True,
            "domain_weight": 1.0, "domain_weight_v3": 1.0, "task_bucket_v3": "replay",
            "perturbation_polarity": "replay", "costim_domain": "none", "compartment_type": "in_vitro",
            "tme_summary": zero_tme_summary(), "tme_summary_source": "none", "prompt_v3_context": str(rec["prompt"]),
        })
        rec.setdefault("loco_cohort", rec.get("cohort_id", "replay_general"))
        rec.setdefault("task_type", "replay_general")
        rec.setdefault("decoder_domain", "replay_general")
        rec.setdefault("sampling_unit", "single_cell")
        rec.setdefault("cohort_id", "replay_general")
        rec.setdefault("patient_id", f"replay_general__cell_{ri}")
        rec.setdefault("cell_type_coarse", "Other")
        rec.setdefault("car_target", "NONE")
        rec.setdefault("perturbation_type", "drug")
        rec.setdefault("perturbation_name", "replay")
        rec.setdefault("perturbation_dose_or_construct", "NA")
        rec.setdefault("source_timepoint", "control")
        rec.setdefault("target_timepoint", "perturbed")
        rec.setdefault("n_source_cells", 1)
        rec.setdefault("n_target_cells", 1)
        rec.setdefault("n_up_genes", nu)
        rec.setdefault("n_down_genes", nd)
        rec.setdefault("response_gene_count", nu + nd)
        rec.setdefault("eval_targets", {"top_residuals": {}, "top_true_lfc": {}, "hallmark_lfc": {}, "measured_gene_count": n_genes})
        cand_rows.append(rec)
    n_car = len(train_rows)
    target_n = int(round(n_car * replay_ratio / max(1e-6, 1.0 - replay_ratio)))
    if not cand_rows or target_n <= 0:
        return 0
    rng = np.random.default_rng(seed + 101)
    chosen = [cand_rows[int(i)] for i in rng.choice(len(cand_rows), size=min(len(cand_rows), target_n), replace=False)]
    train_rows.extend(chosen)
    return len(chosen)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CAR-CellGemma v3.1 Step 03: 102-Cohort Corpus, Vectors & Decoder Builder (CPU-only)")
    p.add_argument("--project-root", type=Path, default=Path("./workspace/v3_1"))
    p.add_argument("--processed-dir", type=Path, default=None, help="Defaults to <project-root>/data/processed")
    p.add_argument("--cellgemma-dir", type=Path, default=Path("./models/cellgemma-e4b"))
    p.add_argument("--catalogs", type=Path, nargs="*", default=[])
    p.add_argument("--loco-cohorts", type=str, nargs="*", default=[])
    p.add_argument("--only-cohorts", type=str, nargs="*", default=None)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--test-frac", type=float, default=0.10)
    p.add_argument("--source-top-k", type=int, default=1000)
    p.add_argument("--max-target-genes", type=int, default=256)
    p.add_argument("--max-eval-genes", type=int, default=512)
    p.add_argument("--residual-threshold", type=float, default=0.05)
    p.add_argument("--fallback-residual-threshold", type=float, default=0.02)
    p.add_argument("--min-target-genes", type=int, default=16)
    p.add_argument("--min-cells-per-group", type=int, default=10)
    p.add_argument("--sampling-mode", choices=("pseudobulk", "metacell", "both"), default="both")
    p.add_argument("--metacell-size", type=int, default=30)
    p.add_argument("--max-metacells-per-group", type=int, default=5)
    p.add_argument("--max-pairs-per-perturb-cohort", type=int, default=4000)
    p.add_argument("--temperature-balance", type=float, default=0.5)
    p.add_argument("--min-weight", type=float, default=0.15)
    p.add_argument("--max-weight", type=float, default=10.0)
    p.add_argument("--replay-jsonl", type=Path, default=None)
    p.add_argument("--replay-ratio", type=float, default=0.12)
    p.add_argument("--decoder-hidden-dims", type=int, nargs="+", default=[32, 32, 32])
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    t0 = time.perf_counter()
    args = parse_args()
    assert_rule0_safe_project_root(args.project_root)

    proc_root = args.processed_dir or (args.project_root / "data" / "processed")
    corp_root = args.project_root / "corpus"
    sft_root, by_coh_root = corp_root / "sft", corp_root / "sft" / "by_cohort"
    grpo_root, vec_root, dec_root, md_root = corp_root / "grpo", corp_root / "vectors", corp_root / "decoder", corp_root / "mean_delta_global"
    for d in (sft_root, by_coh_root, grpo_root, vec_root, dec_root, md_root):
        d.mkdir(parents=True, exist_ok=True)

    vocab_path = proc_root / "gene_vocab.json"
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Missing gene_vocab.json at {vocab_path}")
    vocab_payload = json.loads(vocab_path.read_text(encoding="utf-8"))
    vocab_genes = [str(g).upper() for g in vocab_payload["genes"]]
    vocab_sha = str(vocab_payload["sha256"])
    g2i = {g: i for i, g in enumerate(vocab_genes)}
    vocab_set = set(vocab_genes)
    n_genes = len(vocab_genes)
    clean_bio_mask = np.array([not is_technical_artifact_gene(g) for g in vocab_genes], dtype=bool)
    hm_src = vocab_payload.get("car_hallmark_genes") or {k: HALLMARK_MODULES_V3[k] for k in HALLMARK_ORDER}
    hallmark_indices = {m: np.array([g2i[g] for g in gl if g in g2i], dtype=np.int32) for m, gl in hm_src.items()}
    kg_path = args.cellgemma_dir / "kg_sentences.json"
    kg = {k.upper(): v.strip() for k, v in json.loads(kg_path.read_text(encoding="utf-8")).items()} if kg_path.is_file() else {}
    cat_hints = load_catalog_hints(args.catalogs)

    h5ad_files = sorted(proc_root.glob("*.h5ad"))
    if args.only_cohorts:
        allow = set(args.only_cohorts)
        h5ad_files = [f for f in h5ad_files if f.stem in allow]
    if not h5ad_files:
        raise FileNotFoundError(f"No .h5ad files found under {proc_root}")

    # Pass 1: Lightweight backed scan -> deterministic leak-free 102-cohort split_manifest.json
    split_manifest, measured_by_cohort, cohort_paths = scan_and_assign_splits_v3_1(
        h5ad_files=h5ad_files, vocab_genes=vocab_genes, extra_loco=set(args.loco_cohorts),
        catalog_hints=cat_hints, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed,
    )
    atomic_write_json(corp_root / "split_manifest.json", split_manifest)
    print(f"[03_v3.1] Pass 1 split_manifest: {len(cohort_paths)} WTA cohorts (clinical_loco={len(split_manifest['clinical_loco_cohorts'])}, perturb_loco={len(split_manifest['perturb_loco_cohorts'])})")

    # Pass 2: Parallel CPU per-cohort extraction of RawPairs + baseline-only TME summaries
    tasks = [
        {
            "cohort_id": cid, "h5ad_path": str(h5p), "cohort_manifest": split_manifest["cohorts"][cid],
            "vocab_genes": vocab_genes, "kg": kg, "min_cells": args.min_cells_per_group,
            "sampling_mode": args.sampling_mode, "metacell_size": args.metacell_size,
            "max_metacells": args.max_metacells_per_group, "max_pairs_per_perturb": args.max_pairs_per_perturb_cohort,
            "val_frac": args.val_frac, "test_frac": args.test_frac, "seed": args.seed,
        }
        for cid, h5p in sorted(cohort_paths.items())
    ]
    tasks.sort(key=lambda t: (0 if t["cohort_id"] in ("GSE279945", "GSE314342") else 1, t["cohort_id"]))

    worker_results: dict[str, dict[str, Any]] = {}
    if args.workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            r = extract_cohort_worker_v3_1(t)
            worker_results[r["cohort_id"]] = r
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(extract_cohort_worker_v3_1, t): t["cohort_id"] for t in tasks}
            for fut in as_completed(futs):
                r = fut.result()
                worker_results[r["cohort_id"]] = r

    all_pairs: list[RawPair] = []
    pairs_per_cohort: dict[str, int] = {}
    branch_tme: dict[tuple[str, str], dict[str, float]] = {}
    pat_tme: dict[str, dict[str, float]] = {}
    pert_pat_tme: dict[tuple[str, str], dict[str, float]] = {}
    pert_coh_tme: dict[str, dict[str, float]] = {}
    pat_costim: dict[str, str] = {}
    cell_disjoint: dict[str, bool] = {}

    for cid in sorted(worker_results):
        res = worker_results[cid]
        all_pairs.extend(res["pairs"])
        pairs_per_cohort[cid] = len(res["pairs"])
        cell_disjoint[cid] = bool(res["cell_disjoint_ok"])
        pat_costim.update(res["pat_costim"])
        if split_manifest["cohorts"][cid]["is_clinical"]:
            branch_tme.update(res["branch_tme"])
            pat_tme.update(res["pat_tme"])
        else:
            pert_coh_tme[cid] = res["coh_tme"]
            for p_k, t_v in res["pat_tme"].items():
                pert_pat_tme[(cid, p_k)] = t_v

    if not all_pairs:
        raise RuntimeError("Zero biological pairs extracted across v3.1 cohorts.")

    # Split-isolated cohort baseline TME medians (clinical fallback; NEVER mixes test patients into train!)
    coh_sp_buckets: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    for cid, c_info in split_manifest["cohorts"].items():
        if not c_info["is_clinical"]:
            continue
        for pid, p_sp in c_info["patient_splits"].items():
            if pid in pat_tme:
                coh_sp_buckets[(cid, "test_loco" if c_info["is_loco"] else p_sp)].append(pat_tme[pid])
    cohort_split_tme = {k: {tk: round(float(np.median([d[tk] for d in dl])), 6) for tk in TME_SUMMARY_KEYS} for k, dl in coh_sp_buckets.items() if dl}

    # Global training perturbation inventory for Axis 1 novel_perturbation_globally
    tr_pert_names, tr_pert_genes = set(), set()
    for p in all_pairs:
        if p.split == "train" and not p.is_clinical:
            tr_pert_names.add(p.perturbation_name.strip().upper())
            if p.task_type == "perturbation_crispr":
                tr_pert_genes.update(pert_gene_tokens(p.perturbation_name))

    # Pass 3: Strictly train-only mean_delta_global per decoder_domain
    mean_deltas, train_pair_counts = compute_train_only_mean_deltas(all_pairs, measured_by_cohort, n_genes)
    zero_md = np.zeros(n_genes, dtype=np.float32)
    for dom in sorted({"car_clinical_t", "car_clinical_tumor", "car_perturb_t"} | {p.decoder_domain for p in all_pairs}):
        md_v = mean_deltas.get(dom, zero_md)
        md_dict = {vocab_genes[i]: round(float(md_v[i]), 6) for i in range(n_genes)}
        atomic_write_json(md_root / f"{dom}.json", md_dict)
        dom_dir = dec_root / dom
        dom_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(dom_dir / "mean_delta_global.json", md_dict)
        atomic_write_json(dom_dir / "config.json", {"input_dim": 12, "hidden_dims": list(args.decoder_hidden_dims), "max_exp_arg": 88.0, "decoder_domain": dom, "gene_vocab_sha256": vocab_sha})
    atomic_write_json(md_root / "summary.json", {"schema_version": SCHEMA_VERSION_V3_1, "train_only_enforced": True, "train_pair_counts_by_domain": train_pair_counts})

    # Pass 4: Build SFT (5 splits), GRPO (3 splits), CSR vectors, and Stage-A1 Decoder tensors
    split_keys = ("train", "val", "test_unseen_perturbations", "test_internal", "test_loco_clinical")
    sft_by_file: dict[str, list[dict[str, Any]]] = {k: [] for k in split_keys}
    sft_loco_by_cohort: dict[str, list[dict[str, Any]]] = defaultdict(list)
    grpo_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    vec_splits: dict[str, dict[str, Any]] = {k: {"example_ids": [], "cohort_ids": [], "ctrl_rows": [], "base_rows": [], "target_rows": []} for k in split_keys}
    dec_collectors: dict[tuple[str, str], dict[str, list[Any]]] = {}

    def _dec_b(dom: str, sp_b: str) -> dict[str, list[Any]]:
        k = (dom, sp_b)
        if k not in dec_collectors:
            dec_collectors[k] = {f: [] for f in ("features", "control_expression", "target_delta", "raw_ctrl_expression", "gene_idx", "is_clean_bio", "example_idx", "example_ids", "cohort_ids", "patient_ids", "split_tags")}
        return dec_collectors[k]

    n_flat = 0
    for pair in all_pairs:
        measured = measured_by_cohort[pair.cohort_id]
        md_v = mean_deltas.get(pair.decoder_domain, zero_md)
        baseline = np.where(measured, np.maximum(0.0, pair.ctrl_expr + md_v), 0.0).astype(np.float32)
        residual = np.where(measured, pair.target_expr - baseline, 0.0).astype(np.float32)
        true_lfc = np.where(measured, pair.target_expr - pair.ctrl_expr, 0.0).astype(np.float32)

        apply_cb = bool(pair.is_clinical)
        tmask = (measured & clean_bio_mask) if apply_cb else measured
        eff_th = args.residual_threshold
        elig = np.flatnonzero(tmask & (np.abs(residual) >= eff_th))
        if elig.size < args.min_target_genes:
            eff_th = args.fallback_residual_threshold
            elig = np.flatnonzero(tmask & (np.abs(residual) >= eff_th))
        if elig.size < 5:
            n_flat += 1
            continue

        order = elig[np.lexsort((elig, -np.abs(residual[elig])))]
        sel_t, sel_e = order[: args.max_target_genes], order[: args.max_eval_genes]
        up_i, dn_i = [int(i) for i in sel_t if residual[i] > 0.0], [int(i) for i in sel_t if residual[i] < 0.0]
        resp_str = " ".join(f"+{vocab_genes[int(i)]}" if residual[i] > 0.0 else f"-{vocab_genes[int(i)]}" for i in sel_t)
        src_s, base_s = top_genes_sentence(pair.ctrl_expr, vocab_genes, args.source_top_k), top_genes_sentence(baseline, vocab_genes, args.source_top_k)
        pr = build_prompt(format_perturbation_text(pair, kg, vocab_set, False), src_s, base_s)
        pr_inv = build_prompt(format_perturbation_text(pair, kg, vocab_set, True), src_s, base_s)

        hm_c, hm_t = compute_hallmark_scores(pair.ctrl_expr, hallmark_indices, measured), compute_hallmark_scores(pair.target_expr, hallmark_indices, measured)
        hm_lfc = {m: round(hm_t[m] - hm_c[m], 5) for m in HALLMARK_ORDER}
        top_res = {vocab_genes[int(i)]: round(float(residual[i]), 5) for i in sel_e}
        top_lfc = {vocab_genes[int(i)]: round(float(true_lfc[i]), 5) for i in sel_e}
        m_cnt = int(measured.sum())

        if pair.split == "train":
            fk, ev_ax, sub_ax = "train", "train", "train"
        elif pair.split == "val":
            fk, ev_ax, sub_ax = "val", "val", "val"
        elif pair.split == "test_internal" and pair.is_clinical:
            fk, ev_ax, sub_ax = "test_internal", "unseen_patients", "internal_unseen_patient"
        elif pair.split == "test_internal":
            fk, ev_ax, sub_ax = "test_unseen_perturbations", "unseen_perturbations", "internal_unseen_perturbation"
        elif pair.split == "test_loco" and not pair.is_clinical:
            fk, ev_ax, sub_ax = "test_unseen_perturbations", "unseen_perturbations", "external_loco_perturbation"
        else:
            fk, ev_ax, sub_ax = "test_loco_clinical", "unseen_loco_clinical", "external_loco_clinical"

        novel_g = False
        if ev_ax == "unseen_perturbations":
            novel_g = (bool(pert_gene_tokens(pair.perturbation_name)) and not any(t in tr_pert_genes for t in pert_gene_tokens(pair.perturbation_name))) if pair.task_type == "perturbation_crispr" else (pair.perturbation_name.strip().upper() not in tr_pert_names)

        base_rec: dict[str, Any] = {
            "example_id": pair.example_id, "schema_version": SCHEMA_VERSION_V3_1, "split": pair.split,
            "eval_axis": ev_ax, "sub_axis": sub_ax, "loco_cohort": pair.loco_cohort, "is_blind_loco": bool(pair.split == "test_loco"),
            "novel_perturbation_globally": bool(novel_g), "target_clean_bio_filtered": apply_cb, "domain_weight": 1.0,
            "task_type": pair.task_type, "decoder_domain": pair.decoder_domain, "is_replay": False, "sampling_unit": pair.sampling_unit,
            "cohort_id": pair.cohort_id, "patient_id": pair.patient_id, "cell_type_coarse": pair.cell_type_coarse,
            "car_target": pair.car_target, "perturbation_type": pair.perturbation_type, "perturbation_name": pair.perturbation_name,
            "perturbation_dose_or_construct": pair.perturbation_dose_or_construct, "source_timepoint": pair.source_timepoint,
            "target_timepoint": pair.target_timepoint, "n_source_cells": pair.n_source_cells, "n_target_cells": pair.n_target_cells,
            "costim_domain": pair.costim_domain, "compartment_type": pair.compartment_type or ("in_vitro" if not pair.is_clinical else "PBMC"),
            "prompt": pr,
        }
        bk, pol = classify_task_bucket_v3_1(base_rec)
        base_rec["task_bucket_v3"] = bk
        base_rec["perturbation_polarity"] = pol
        base_rec["domain_weight_v3"] = 1.0
        base_rec["costim_domain"] = infer_costim_domain_v3_1(base_rec, pat_costim)

        if bk == "clinical_car":
            if pair.source_timepoint in ("pre", "infusion") and (pair.patient_id, pair.source_timepoint) in branch_tme:
                tme_v, tme_s = dict(branch_tme[(pair.patient_id, pair.source_timepoint)]), f"patient_{pair.source_timepoint}"
            elif pair.patient_id in pat_tme:
                tme_v, tme_s = dict(pat_tme[pair.patient_id]), "patient_baseline"
            elif (pair.cohort_id, pair.split) in cohort_split_tme:
                tme_v, tme_s = dict(cohort_split_tme[(pair.cohort_id, pair.split)]), "cohort_split_baseline_median"
            else:
                tme_v, tme_s = zero_tme_summary(), "none"
        else:
            if (pair.cohort_id, pair.patient_id) in pert_pat_tme:
                tme_v, tme_s = dict(pert_pat_tme[(pair.cohort_id, pair.patient_id)]), "control_in_vitro"
            elif pair.cohort_id in pert_coh_tme:
                tme_v, tme_s = dict(pert_coh_tme[pair.cohort_id]), "control_in_vitro"
            else:
                tme_v, tme_s = zero_tme_summary(), "none"
        base_rec["tme_summary"] = tme_v
        base_rec["tme_summary_source"] = tme_s
        base_rec["prompt_v3_context"] = build_prompt_v3_context(base_rec)

        sft_row = {
            **base_rec, "response": resp_str, "n_up_genes": len(up_i), "n_down_genes": len(dn_i),
            "response_gene_count": len(sel_t),
            "eval_targets": {"top_residuals": top_res, "top_true_lfc": top_lfc, "hallmark_lfc": hm_lfc, "measured_gene_count": m_cnt},
        }
        sft_by_file[fk].append(sft_row)
        if pair.split == "test_loco":
            sft_loco_by_cohort[pair.cohort_id].append(sft_row)

        gb = "train" if pair.split == "train" else ("val" if pair.split == "val" else "test")
        grpo_by_split[gb].append({
            **{k: base_rec[k] for k in ("example_id", "schema_version", "split", "eval_axis", "sub_axis", "loco_cohort", "is_blind_loco", "novel_perturbation_globally", "target_clean_bio_filtered", "task_type", "decoder_domain", "cohort_id", "patient_id", "cell_type_coarse", "car_target", "perturbation_type", "perturbation_name", "perturbation_dose_or_construct", "prompt", "task_bucket_v3", "perturbation_polarity", "domain_weight_v3", "costim_domain", "compartment_type", "tme_summary", "tme_summary_source", "prompt_v3_context")},
            "prompt_variant_invariance": pr_inv, "reference_response": resp_str,
            "ground_truth_residuals": top_res, "ground_truth_lfc": top_lfc,
            "top_k_up": [vocab_genes[i] for i in up_i[:50]], "top_k_down": [vocab_genes[i] for i in dn_i[:50]],
            "hallmark_targets": hm_lfc,
            "phenotype_reward_hints": {m: (int(np.sign(hm_lfc[m])) if abs(hm_lfc[m]) >= 0.1 else 0) for m in ("cytotoxicity", "exhaustion", "stem_memory", "car_targets")},
            "measured_gene_count": m_cnt,
        })

        vs = vec_splits[fk]
        vs["example_ids"].append(pair.example_id); vs["cohort_ids"].append(pair.cohort_id)
        vs["ctrl_rows"].append(sp.csr_matrix(pair.ctrl_expr)); vs["base_rows"].append(sp.csr_matrix(baseline)); vs["target_rows"].append(sp.csr_matrix(pair.target_expr))

        dec_el = np.flatnonzero(measured & (np.abs(residual) >= eff_th))
        if dec_el.size > 0:
            dec_sel = dec_el[np.lexsort((dec_el, -np.abs(residual[dec_el])))][: args.max_target_genes]
            d_up, d_dn = [int(i) for i in dec_sel if residual[i] > 0.0], [int(i) for i in dec_sel if residual[i] < 0.0]
            dc = _dec_b(pair.decoder_domain, gb)
            ex_i = len(dc["example_ids"])
            dc["example_ids"].append(pair.example_id); dc["cohort_ids"].append(pair.cohort_id); dc["patient_ids"].append(pair.patient_id); dc["split_tags"].append(pair.split)
            for is_u, idxs in ((1.0, d_up), (0.0, d_dn)):
                for rk, gi in enumerate(idxs):
                    dc["features"].append([is_u, float(rk), float(len(d_up)), float(len(d_dn))] + DECODER_TASK_OH)
                    dc["control_expression"].append(float(baseline[gi])); dc["target_delta"].append(float(residual[gi]))
                    dc["raw_ctrl_expression"].append(float(pair.ctrl_expr[gi])); dc["gene_idx"].append(gi)
                    dc["is_clean_bio"].append(bool(clean_bio_mask[gi])); dc["example_idx"].append(ex_i)

    # Compute v2 domain_weight + v3 5-bucket domain_weight_v3 (30/25/18/15/12%) + optional 12% replay mix
    compute_temperature_domain_weights(sft_by_file["train"], temperature=args.temperature_balance)
    bucket_weight_summary = compute_5bucket_domain_weights_v3(sft_by_file["train"], temperature=args.temperature_balance, min_w=args.min_weight, max_w=args.max_weight)
    w_by_eid = {str(r["example_id"]): float(r["domain_weight_v3"]) for r in sft_by_file["train"]}
    for gr in grpo_by_split["train"]:
        gr["domain_weight_v3"] = w_by_eid.get(str(gr["example_id"]), 1.0)
    n_replay_mixed = _mix_external_replay(sft_by_file["train"], args.replay_jsonl, args.replay_ratio, n_genes, args.seed)

    # Pass 5: Hard 10/10 Zero-Leakage, Quarantine & Polarity Assertions BEFORE writing outputs!
    assertions = verify_10_assertions_v3_1(
        sft_by_file=sft_by_file, grpo_by_split=grpo_by_split, dec_collectors=dec_collectors,
        vec_splits=vec_splits, split_manifest=split_manifest, cell_disjoint_by_cohort=cell_disjoint,
        mil_v3_dir=corp_root / "mil_v3",
    )

    # Pass 6: Atomic writes across sft/, grpo/, vectors/, decoder/
    for fk in split_keys:
        atomic_write_jsonl(sft_root / f"{fk}.jsonl", sft_by_file[fk])
    for cid, rows in sorted(sft_loco_by_cohort.items()):
        atomic_write_jsonl(by_coh_root / f"test_loco_{cid}.jsonl", rows)
    replay_bank = build_replay_prompt_bank_v3_1(args.cellgemma_dir, source_top_k=args.source_top_k)
    atomic_write_jsonl(sft_root / "replay_prompt_bank.jsonl", replay_bank)
    for gk in ("train", "val", "test"):
        atomic_write_jsonl(grpo_root / f"{gk}_prompts.jsonl", grpo_by_split[gk])

    vec_index: dict[str, Any] = {"schema_version": SCHEMA_VERSION_V3_1, "gene_vocab_sha256": vocab_sha, "has_clean_bio_mask": True, "splits": {}}
    for fk, vs in vec_splits.items():
        if not vs["example_ids"]:
            continue
        uniq_c = sorted(set(vs["cohort_ids"]))
        c2i = {c: i for i, c in enumerate(uniq_c)}
        c_csr, b_csr, t_csr = sp.vstack(vs["ctrl_rows"], format="csr").astype(np.float32), sp.vstack(vs["base_rows"], format="csr").astype(np.float32), sp.vstack(vs["target_rows"], format="csr").astype(np.float32)
        np.savez_compressed(
            vec_root / f"{fk}_vectors.npz",
            example_ids=np.array(vs["example_ids"], dtype=str), cohort_ids=np.array(vs["cohort_ids"], dtype=str),
            cohort_idx=np.array([c2i[c] for c in vs["cohort_ids"]], dtype=np.int32), unique_cohorts=np.array(uniq_c, dtype=str),
            measured_mask=np.vstack([measured_by_cohort[c] for c in uniq_c]).astype(bool), clean_bio_mask=clean_bio_mask,
            matrix_shape=np.array(c_csr.shape, dtype=np.int64),
            ctrl_data=c_csr.data, ctrl_indices=c_csr.indices, ctrl_indptr=c_csr.indptr,
            base_data=b_csr.data, base_indices=b_csr.indices, base_indptr=b_csr.indptr,
            target_data=t_csr.data, target_indices=t_csr.indices, target_indptr=t_csr.indptr,
        )
        vec_index["splits"][fk] = {"npz_path": f"corpus/vectors/{fk}_vectors.npz", "n_examples": len(vs["example_ids"]), "example_id_to_row": {e: i for i, e in enumerate(vs["example_ids"])}}
    atomic_write_json(vec_root / "vectors_index.json", vec_index)

    dec_stats: dict[str, dict[str, int]] = {}
    for (dom, dsp), dc in sorted(dec_collectors.items()):
        np.savez_compressed(
            dec_root / dom / f"{dsp}.npz",
            features=np.asarray(dc["features"], dtype=np.float32), control_expression=np.asarray(dc["control_expression"], dtype=np.float32),
            target_delta=np.asarray(dc["target_delta"], dtype=np.float32), raw_ctrl_expression=np.asarray(dc["raw_ctrl_expression"], dtype=np.float32),
            gene_idx=np.asarray(dc["gene_idx"], dtype=np.int32), is_clean_bio=np.asarray(dc["is_clean_bio"], dtype=bool),
            example_idx=np.asarray(dc["example_idx"], dtype=np.int32), example_ids=np.array(dc["example_ids"], dtype=str),
            cohort_ids=np.array(dc["cohort_ids"], dtype=str), patient_ids=np.array(dc["patient_ids"], dtype=str), split_tags=np.array(dc["split_tags"], dtype=str),
        )
        dec_stats.setdefault(dom, {})[dsp] = len(dc["target_delta"])

    tr_ws = [float(r["domain_weight_v3"]) for r in sft_by_file["train"] if not r.get("is_replay", False)]
    stats_v3 = {
        "schema_version": SCHEMA_VERSION_V3_1, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2), "n_wta_cohorts_scanned": len(cohort_paths),
        "n_pairs_skipped_flat": n_flat, "pairs_per_cohort": pairs_per_cohort,
        "sft_counts": {k: len(v) for k, v in sft_by_file.items()}, "replay_mixed_into_train": n_replay_mixed,
        "replay_prompt_bank_size": len(replay_bank), "grpo_counts": {k: len(v) for k, v in grpo_by_split.items()},
        "by_cohort_loco_counts": {k: len(v) for k, v in sorted(sft_loco_by_cohort.items())},
        "decoder_gene_rows": dec_stats, "bucket_target_mass": BUCKET_TARGET_MASS,
        "train_5bucket_weight_summary": bucket_weight_summary,
        "train_domain_weight_v3_global_mean": round(float(np.mean(tr_ws)), 6) if tr_ws else 1.0,
        "split_bucket_counts": {k: dict(sorted(Counter(str(r["task_bucket_v3"]) for r in v).items())) for k, v in sft_by_file.items()},
        "tme_summary_source_counts": {k: dict(sorted(Counter(str(r["tme_summary_source"]) for r in v).items())) for k, v in sft_by_file.items()},
        "train_costim_domain_counts": dict(sorted(Counter(str(r["costim_domain"]) for r in sft_by_file["train"]).items())),
        "train_compartment_type_counts": dict(sorted(Counter(str(r["compartment_type"]) for r in sft_by_file["train"]).items())),
        "zero_leakage_assertions_10": assertions,
    }
    atomic_write_json(sft_root / "sft_stats_v3.json", stats_v3)
    print(f"[03_v3.1] COMPLETE ({stats_v3['elapsed_s']}s) | 10/10 zero-leakage PASS | sft={stats_v3['sft_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
