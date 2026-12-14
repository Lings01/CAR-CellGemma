#!/usr/bin/env python3
"""CAR-CellGemma v3 Stage 05: Unified 4-Axis Benchmark Suite (Dense + Discrete + 3-Stream Survival).

Evaluates all baseline, v2 reference, and v3 arms head-to-head on IDENTICAL Schema v3.0.0 held-out
examples across all 4 axes:
  - Axis 1: Unseen Perturbations (`test_unseen_perturbations.jsonl`, stratified across all 5 buckets:
            `crispr_lof`, `crispr_gof`, `car_construct`, `cytokine_drug` + `novel_perturbation_globally`)
  - Axis 2: Unseen Patients / Internal Clinical (`test_internal.jsonl`)
  - Axis 3: Unseen External CAR-T Cohorts (`test_loco_clinical.jsonl`, strict 0% SFT exposure)
  - Axis 4: Clinical Outcome, Disease-Stratified Survival & Immortal-Time-Guarded Landmark Dynamic LOCO
            (merged from P2 `02_train_v3_tristream_survival.py` outputs)

Arms Evaluated (all optional checkpoints fail-fast if an explicit path is missing):
  1. Mean_Shift_Baseline
  2. Classical_Ridge_Residual       (strictly train-only GroupedRidgeSkipModel)
  3. ZeroShot_CellGemma_BaseDec
  4. StageA_ZeroShot_CAR_Decoder
  5. V2_StageB_Reference            (optional --v2-stage-b-adapter)
  6. V2_StageC_Reference            (optional --v2-stage-c-adapter)
  7. V3_Discrete_StageB_Raw         (--v3-stage-b-adapter, unshrunk)
  8. V3_Discrete_StageB_Shrunk      (--v3-stage-b-adapter + P1b --shrinkage-json; reuses exact raw generations!)
  9. V3_Discrete_StageC_Shrunk      (--v3-stage-c-adapter + P1b --shrinkage-json)
 10. V3_Dense_PureNeural            (--dense-pure-ckpt, 1-forward-pass ~50 ms/sample)
 11. V3_Dense_SkipAnchored          (--dense-skip-ckpt, 1-forward-pass ~50 ms/sample)

Statistical Rigor:
  - Hard-asserts 0% example_id overlap between `train.jsonl` and Axes 1-3.
  - Reports 95% bootstrap CIs AND paired two-sided Wilcoxon signed-rank p-values vs ZeroShot,
    Mean_Shift, Classical_Ridge_Residual, and V2_StageB_Reference.
  - Outputs 7 clean artifacts: `benchmark_perturbation_summary.csv`, `benchmark_per_cohort_summary.csv`,
    `benchmark_bucket_and_subaxis_summary.csv`, `benchmark_hallmark_breakdown.csv`,
    `benchmark_per_example_diagnostics.csv`, `benchmark_clinical_loco_merged.csv`,
    `raw_generations/*.jsonl`, and `benchmark_master_report.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import safetensors.torch
import torch
from peft import PeftModel
from scipy.stats import wilcoxon
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

sys.path.insert(0, str(Path(__file__).resolve().parent))
from car_cellgemma_utils_v3_1 import (  # noqa: E402
    CAR_HALLMARK_MODULES,
    DEFAULT_MODEL_PATH,
    GroupedRidgeSkipModel,
    SplitVectorStore,
    UniqueGeneLogitsProcessor,
    V3DenseResidualHead,
    V2_CLINICAL_TEST_LOCO,
    V2_PERTURB_TEST_LOCO,
    V3_1_NEW_CLINICAL_TEST_LOCO,
    V3_1_NEW_PERTURB_TEST_LOCO,
    assert_rule0_safe_output_dir,
    audit_prompt_no_label_leakage,
    classify_task_bucket_v3,
    clear_cuda_cache,
    decode_generation_tokens,
    encode_prompt_batch_for_generation,
    encode_prompt_ids,
    extract_prompt_and_target,
    gemma4_shared_kv_context,
    get_decoder_backbone,
    get_eot_token_id,
    get_text_config,
    get_vram_stats_gb,
    hallmark_module_alignment,
    install_gemma4_shared_kv_training_hook,
    load_domain_decoders,
    load_expression_decoder,
    load_gene_vocab,
    load_jsonl,
    load_shrinkage_calibration,
    reconstruct_expression_from_text_v3,
    reset_cuda_peak_stats,
    safe_pearson,
    safe_spearman,
    set_seed,
    topk_deg_direction_concordance,
    topk_deg_spearman,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CAR-CellGemma v3.1 Stage 05: Unified 102-Cohort 4-Axis & Scaling-Law Benchmark Suite")
    p.add_argument("--project-root", type=str, default="./workspace/v3_1")
    p.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)
    p.add_argument("--gene-vocab-json", type=str, default="./workspace/v3_1/data/processed/gene_vocab.json")
    p.add_argument("--vectors-dir", type=str, default=None)
    p.add_argument("--base-decoder-dir", type=str, default="./models/cellgemma-e4b/decoders")
    p.add_argument("--car-decoders-dir", type=str, default="./workspace/v3_1/checkpoints/stage_a1_decoders_v3_1/decoders")
    p.add_argument("--shrinkage-json", type=str, default=None, help="P1b v3.1 shrinkage_calibration.json")
    # Optional cross-version reference checkpoints (evaluated STRICTLY on mutually-blind v2_matched_loco cohorts!)
    p.add_argument("--v2-stage-b-adapter", type=str, default=None)
    p.add_argument("--v2-stage-c-adapter", type=str, default=None)
    p.add_argument("--v3-0-dense-pure-ckpt", type=str, default=None, help="Optional v3.0 (49-cohort) P1a pure_neural ckpt for 49->102 scaling comparison")
    p.add_argument("--v3-0-dense-skip-ckpt", type=str, default=None, help="Optional v3.0 (49-cohort) P1a skip_anchored ckpt for 49->102 scaling comparison")
    # v3.1 discrete & dense checkpoints
    p.add_argument("--v3-stage-b-adapter", type=str, default=None)
    p.add_argument("--v3-stage-c-adapter", type=str, default=None)
    p.add_argument("--dense-pure-ckpt", type=str, default=None)
    p.add_argument("--dense-skip-ckpt", type=str, default=None)
    # Axis 4 P2 3-stream results directory
    p.add_argument("--tristream-dir", type=str, default=None)
    p.add_argument("--use-v3-context", action="store_true", help="Use prompt_v3_context for v3.1 arms")
    # Evaluation budget & decoding (96/axis guarantees ~48 v2_matched_loco + ~48 v3_1_expanded!)
    p.add_argument("--max-examples-per-axis", type=int, default=96)
    p.add_argument("--min-v2-matched-quota", type=int, default=48, help="Target v2_matched_loco quota inside Axes 1 & 3 for matched scaling power")
    p.add_argument("--gen-batch-size", type=int, default=4)
    p.add_argument("--max-prompt-tokens", type=int, default=3000)
    p.add_argument("--max-new-tokens", type=int, default=576)
    p.add_argument("--dense-max-prompt-tokens", type=int, default=2560)
    p.add_argument("--attn-impl", type=str, default="sdpa", choices=["sdpa", "eager", "flash_attention_2"])
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _verify_optional_path(path_str: str | None, label: str, expect_dir: bool = True) -> Path | None:
    if not path_str:
        return None
    p = Path(path_str)
    ok = p.is_dir() if expect_dir else p.is_file()
    if not ok:
        raise FileNotFoundError(f"Explicitly requested {label} not found: {p}")
    return p


def _load_base_decoders(base_decoder_dir: Path) -> dict[str, tuple[Any, dict[str, float]]]:
    """Loads CellGemma base pretrained decoder(s): supports both a multi-decoder root (tisch/ + jurkat/) and single dir."""
    if not base_decoder_dir.is_dir():
        raise FileNotFoundError(f"Base expression decoder dir not found: {base_decoder_dir}")
    if (base_decoder_dir / "model.safetensors").is_file() and (base_decoder_dir / "config.json").is_file():
        dec, md, _ = load_expression_decoder(base_decoder_dir, device="cpu")
        return {"__single__": (dec, md)}
    loaded: dict[str, tuple[Any, dict[str, float]]] = {}
    for name in ("tisch", "jurkat"):
        sub = base_decoder_dir / name
        if sub.is_dir() and (sub / "model.safetensors").is_file() and (sub / "config.json").is_file():
            dec, md, _ = load_expression_decoder(sub, device="cpu")
            loaded[name] = (dec, md)
    if not loaded:
        loaded = load_domain_decoders(base_decoder_dir, device="cpu")
    if not loaded:
        raise FileNotFoundError(f"Loaded 0 base expression decoders from: {base_decoder_dir}")
    return loaded


def _resolve_base_decoder(base_decoders: dict[str, tuple[Any, dict[str, float]]], rec: dict[str, Any]) -> tuple[Any, str]:
    if "__single__" in base_decoders:
        return base_decoders["__single__"][0], "base"
    is_clin = str(rec.get("task_type", "")) == "clinical_evolution" or classify_task_bucket_v3(rec) == "clinical_car"
    pref = ("tisch", "jurkat") if is_clin else ("jurkat", "tisch")
    for k in pref:
        if k in base_decoders:
            return base_decoders[k][0], f"base_{k}"
    first_k = next(iter(base_decoders.keys()))
    return base_decoders[first_k][0], f"base_{first_k}"


def _resolve_car_decoder(
    decoders: dict[str, tuple[Any, dict[str, float]]], rec: dict[str, Any]
) -> tuple[Any | None, str]:
    ddom = str(rec.get("decoder_domain", "")).strip()
    if ddom and ddom in decoders:
        return decoders[ddom][0], ddom
    if str(rec.get("task_type", "")) == "clinical_evolution":
        ct = str(rec.get("cell_type_coarse", "")).lower()
        cand = "car_clinical_tumor" if "tumor" in ct else "car_clinical_t"
        if cand in decoders:
            return decoders[cand][0], cand
    for cand in ("car_perturb_t", "car_perturb", "car_clinical_t", "__fallback__"):
        if cand in decoders:
            return decoders[cand][0], cand
    return (next(iter(decoders.values()))[0], next(iter(decoders.keys()))) if decoders else (None, "none")


def classify_scaling_subset(axis_name: str, cohort_id: str) -> str:
    cid = str(cohort_id)
    if axis_name == "Axis3_UnseenExternal_LOCO":
        if cid in V2_CLINICAL_TEST_LOCO:
            return "v2_matched_loco"
        if cid in V3_1_NEW_CLINICAL_TEST_LOCO:
            return "v3_1_new_loco"
        return "v3_1_new_loco"
    if axis_name == "Axis1_UnseenPerturbations":
        if cid in V2_PERTURB_TEST_LOCO:
            return "v2_matched_loco"
        if cid in V3_1_NEW_PERTURB_TEST_LOCO:
            return "v3_1_new_loco"
        return "internal_heldout"
    return "internal_heldout"


def _stratified_rr(records: list[dict[str, Any]], quota: int, seed: int) -> list[dict[str, Any]]:
    if quota <= 0 or len(records) <= quota:
        return list(records)
    rng = random.Random(seed)
    by_grp: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        by_grp.setdefault((classify_task_bucket_v3(r), str(r.get("cohort_id", "unk"))), []).append(r)
    for lst in by_grp.values():
        rng.shuffle(lst)
    out: list[dict[str, Any]] = []
    keys = sorted(by_grp.keys())
    while len(out) < quota:
        prog = False
        for k in keys:
            if by_grp[k] and len(out) < quota:
                out.append(by_grp[k].pop())
                prog = True
        if not prog:
            break
    return out


def select_stratified_axis_records(
    axis_name: str,
    records: list[dict[str, Any]],
    vector_store: SplitVectorStore,
    max_n: int,
    seed: int,
    min_v2_matched_quota: int = 48,
) -> list[dict[str, Any]]:
    """Stratified selection guaranteeing strong statistical power on BOTH v2_matched_loco & v3_1_expanded subsets."""
    valid = [r for r in records if str(r.get("example_id", "")) in vector_store]
    if max_n <= 0 or len(valid) <= max_n:
        return valid

    if axis_name in ("Axis1_UnseenPerturbations", "Axis3_UnseenExternal_LOCO") and min_v2_matched_quota > 0:
        v2_sub = [r for r in valid if classify_scaling_subset(axis_name, str(r.get("cohort_id", ""))) == "v2_matched_loco"]
        other_sub = [r for r in valid if classify_scaling_subset(axis_name, str(r.get("cohort_id", ""))) != "v2_matched_loco"]
        if v2_sub and other_sub:
            q_v2 = min(len(v2_sub), min_v2_matched_quota, max_n)
            q_oth = min(len(other_sub), max_n - q_v2)
            # If other_sub had fewer than (max_n - q_v2), give remaining quota back to v2_sub
            if q_v2 + q_oth < max_n and len(v2_sub) > q_v2:
                q_v2 = min(len(v2_sub), max_n - q_oth)
            sel_v2 = _stratified_rr(v2_sub, q_v2, seed)
            sel_oth = _stratified_rr(other_sub, q_oth, seed + 17)
            return sel_v2 + sel_oth

    return _stratified_rr(valid, max_n, seed)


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
    parse_stats: dict[str, float] | None = None,
    latency_ms: float = 0.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Canonical v2/v3 scoring: DEG512 & Top-K on RESIDUAL (tgt-base vs pred_res); RMSE & Hallmarks on LFC (tgt-ctrl)."""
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
    hm_maes = []
    hm_rows: list[dict[str, Any]] = []
    for mname, info in hm["per_module"].items():
        mae_m = abs(float(info["true_mean_delta"]) - float(info["pred_mean_delta"]))
        hm_maes.append(mae_m)
        hm_rows.append({
            "axis": axis_name,
            "arm": arm_name,
            "example_id": str(rec.get("example_id", "")),
            "cohort_id": str(rec.get("cohort_id", "unk")),
            "task_bucket_v3": classify_task_bucket_v3(rec),
            "module": mname,
            "true_mean_delta": round(float(info["true_mean_delta"]), 5),
            "pred_mean_delta": round(float(info["pred_mean_delta"]), 5),
            "mae": round(mae_m, 5),
            "sign_match": float(info["sign_match"]),
        })

    pst = parse_stats or {}
    diag = {
        "axis": axis_name,
        "arm": arm_name,
        "example_id": str(rec.get("example_id", "")),
        "cohort_id": str(rec.get("cohort_id", "unk")),
        "scaling_subset": classify_scaling_subset(axis_name, str(rec.get("cohort_id", "unk"))),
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
        "duplicate_frac": round(float(pst.get("duplicate_frac", 0.0)), 5),
        "invalid_gene_frac": round(float(pst.get("invalid_gene_frac", 0.0)), 5),
        "n_unique_valid": float(pst.get("n_unique_valid", 0.0)),
        "latency_ms": round(float(latency_ms), 2),
    }
    return diag, hm_rows


@torch.no_grad()
def run_batched_discrete_generation(
    model: torch.nn.Module,
    tokenizer: Any,
    records: list[dict[str, Any]],
    logits_proc: UniqueGeneLogitsProcessor,
    gene_set: set[str],
    eos_ids: list[int],
    gen_batch_size: int,
    max_prompt_tokens: int,
    max_new_tokens: int,
    use_v3_context: bool,
    device: torch.device,
) -> list[tuple[str, float]]:
    """Generates constrained residual sequences for records -> [(text, latency_ms_per_example)]."""
    model.eval()
    results: list[tuple[str, float]] = []
    for start in range(0, len(records), gen_batch_size):
        chunk = records[start : start + gen_batch_size]
        prompts = [extract_prompt_and_target(r, use_v3_context=use_v3_context)[0] for r in chunk]
        t0 = time.perf_counter()
        enc = encode_prompt_batch_for_generation(tokenizer, prompts, max_prompt_tokens=max_prompt_tokens, device=device)
        prompt_len = int(enc["input_ids"].shape[1])
        logits_proc.reset(prompt_len=prompt_len)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=eos_ids,
            pad_token_id=int(tokenizer.pad_token_id),
            logits_processor=LogitsProcessorList([logits_proc]),
        )
        per_ex_ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(chunk))
        for i in range(len(chunk)):
            txt = decode_generation_tokens(
                tokenizer, gen[i, prompt_len:], max_new_tokens=max_new_tokens,
                eos_ids=eos_ids, valid_genes=gene_set, constrained=True
            )
            results.append((txt, per_ex_ms))
    return results


@torch.no_grad()
def evaluate_dense_checkpoint(
    arm_name: str,
    ckpt_dir: Path,
    model_path: str,
    attn_impl: str,
    axis_datasets: dict[str, list[dict[str, Any]]],
    vector_store: SplitVectorStore,
    genes: list[str],
    g2i: dict[str, int],
    clean_bio_mask: np.ndarray,
    max_prompt_tokens: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluates a 1-forward-pass (~50ms/sample) v3-Dense checkpoint across all 3 perturbation axes."""
    cfg_p = ckpt_dir / "dense_config.json"
    head_p = ckpt_dir / "dense_head.safetensors"
    lora_p = ckpt_dir / "lora_adapter"
    if not (cfg_p.is_file() and head_p.is_file()):
        raise FileNotFoundError(f"Incomplete v3-Dense checkpoint at {ckpt_dir}")
    dcfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    arch_mode = str(dcfg.get("arch_mode", "skip_anchored"))
    use_v3_ctx = bool(dcfg.get("use_v3_context", False))
    eff_max_pt = int(dcfg.get("max_prompt_tokens") or max_prompt_tokens)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation=attn_impl,
        trust_remote_code=True, low_cpu_mem_usage=True,
    ).to(device)
    if lora_p.is_dir():
        model = PeftModel.from_pretrained(model, str(lora_p), is_trainable=False)
    model.eval()
    install_gemma4_shared_kv_training_hook(model)
    backbone = get_decoder_backbone(model)

    hidden_size = int(dcfg.get("hidden_size") or getattr(get_text_config(model.config), "hidden_size", 2560))
    head = V3DenseResidualHead(
        hidden_size=hidden_size,
        n_genes=int(dcfg.get("n_genes", len(genes))),
        latent_dim=int(dcfg.get("latent_dim", 512)),
        expr_dim=int(dcfg.get("expr_dim", 384)),
        dropout=0.0,
        arch_mode=arch_mode,
    ).to(device=device, dtype=torch.float32)
    head.load_state_dict(safetensors.torch.load_file(str(head_p)), strict=True)
    head.eval()

    ridge_mdl: GroupedRidgeSkipModel | None = None
    if arch_mode == "skip_anchored":
        rp = ckpt_dir / "ridge_skip.npz"
        if not rp.is_file():
            raise FileNotFoundError(f"Missing ridge_skip.npz inside {ckpt_dir}")
        ridge_mdl = GroupedRidgeSkipModel.load(rp)

    diags: list[dict[str, Any]] = []
    hms: list[dict[str, Any]] = []
    for axis_name, recs in axis_datasets.items():
        for rec in recs:
            eid = str(rec["example_id"])
            ctrl, base, tgt, mask = vector_store.get(eid)
            prompt, _ = extract_prompt_and_target(rec, use_v3_context=use_v3_ctx)
            t0 = time.perf_counter()
            ids = encode_prompt_ids(tokenizer, prompt, max_prompt_tokens=eff_max_pt)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            am = torch.ones_like(inp)
            with gemma4_shared_kv_context(model):
                out = backbone(input_ids=inp, attention_mask=am, past_key_values=None, use_cache=False, return_dict=True)
            xc_t = torch.from_numpy(ctrl).unsqueeze(0).to(device=device, dtype=torch.float32)
            xb_t = torch.from_numpy(base).unsqueeze(0).to(device=device, dtype=torch.float32)
            rskip_t = None
            if arch_mode == "skip_anchored" and ridge_mdl is not None:
                rskip = ridge_mdl.predict_residual(rec, ctrl, base)
                rskip_t = torch.from_numpy(rskip).unsqueeze(0).to(device=device, dtype=torch.float32)
            pred_res, _ = head(out.last_hidden_state, am, xc_t, xb_t, ridge_skip=rskip_t)
            pred_res_np = pred_res[0].detach().cpu().numpy().astype(np.float32)
            lat_ms = 1000.0 * (time.perf_counter() - t0)
            d_row, h_rows = score_prediction(
                axis_name, arm_name, rec, ctrl, base, tgt, pred_res_np, mask, clean_bio_mask, g2i, latency_ms=lat_ms
            )
            diags.append(d_row)
            hms.extend(h_rows)

    del model, head, backbone
    clear_cuda_cache()
    return diags, hms


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> float | None:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    if len(diff) < 5 or np.all(np.abs(diff) < 1e-12):
        return None
    try:
        return round(float(wilcoxon(diff, alternative="two-sided").pvalue), 6)
    except Exception:
        return None


def _boot_ci_mean(arr: np.ndarray, n_boot: int = 500, seed: int = 42) -> tuple[float, float, float]:
    v = np.asarray(arr, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return 0.0, 0.0, 0.0
    m = float(np.mean(v))
    if len(v) < 3:
        return round(m, 4), round(m, 4), round(m, 4)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    bm = v[idx].mean(axis=1)
    return round(m, 4), round(float(np.percentile(bm, 2.5)), 4), round(float(np.percentile(bm, 97.5)), 4)


def main() -> int:
    t0 = time.perf_counter()
    args = parse_args()
    set_seed(args.seed)
    reset_cuda_peak_stats()
    out_dir = Path(args.output_dir)
    assert_rule0_safe_output_dir(out_dir)
    raw_dir = out_dir / "raw_generations"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Fail-fast verification of all explicitly passed paths
    v2_b_p = _verify_optional_path(args.v2_stage_b_adapter, "--v2-stage-b-adapter", expect_dir=True)
    v2_c_p = _verify_optional_path(args.v2_stage_c_adapter, "--v2-stage-c-adapter", expect_dir=True)
    v30_dense_pure_p = _verify_optional_path(args.v3_0_dense_pure_ckpt, "--v3-0-dense-pure-ckpt", expect_dir=True)
    v30_dense_skip_p = _verify_optional_path(args.v3_0_dense_skip_ckpt, "--v3-0-dense-skip-ckpt", expect_dir=True)
    v3_b_p = _verify_optional_path(args.v3_stage_b_adapter, "--v3-stage-b-adapter", expect_dir=True)
    v3_c_p = _verify_optional_path(args.v3_stage_c_adapter, "--v3-stage-c-adapter", expect_dir=True)
    dense_pure_p = _verify_optional_path(args.dense_pure_ckpt, "--dense-pure-ckpt", expect_dir=True)
    dense_skip_p = _verify_optional_path(args.dense_skip_ckpt, "--dense-skip-ckpt", expect_dir=True)
    shrink_p = _verify_optional_path(args.shrinkage_json, "--shrinkage-json", expect_dir=False)
    tristream_p = _verify_optional_path(args.tristream_dir, "--tristream-dir", expect_dir=True)

    proj = Path(args.project_root)
    sft_dir = proj / "corpus" / "sft"
    vectors_dir = Path(args.vectors_dir or (proj / "corpus" / "vectors"))

    genes, g2i, _, clean_bio_mask = load_gene_vocab(args.gene_vocab_json)
    gene_set = set(genes)
    vector_store = SplitVectorStore(vectors_dir, splits=["train", "test_unseen_perturbations", "test_internal", "test_loco_clinical"])

    # Hard zero-leakage assertions: 0% example_id, clinical patient, blind LOCO cohort, or perturbation overlap!
    train_recs = load_jsonl(sft_dir / "train.jsonl")
    train_eids = {str(r["example_id"]) for r in train_recs}
    train_cohorts = {str(r["cohort_id"]) for r in train_recs if not r.get("is_replay", False) and r.get("cohort_id")}
    train_clin_pats = {
        str(r["patient_id"]) for r in train_recs
        if not r.get("is_replay", False) and str(r.get("task_type", "")) == "clinical_evolution" and r.get("patient_id")
    }
    ctrl_names = {"NT_CTRL", "NTC", "DMSO", "CTRL", "CONTROL", "UNTREATED", "NA", ""}
    train_pert_keys = {
        (str(r.get("cohort_id", "")), str(r.get("perturbation_name", "")).upper())
        for r in train_recs
        if not r.get("is_replay", False)
        and classify_task_bucket_v3(r) in ("crispr_lof", "crispr_gof", "car_construct", "cytokine_drug")
        and str(r.get("perturbation_name", "")).upper() not in ctrl_names
    }

    axis_files = {
        "Axis1_UnseenPerturbations": sft_dir / "test_unseen_perturbations.jsonl",
        "Axis2_UnseenPatients_Internal": sft_dir / "test_internal.jsonl",
        "Axis3_UnseenExternal_LOCO": sft_dir / "test_loco_clinical.jsonl",
    }
    axis_datasets: dict[str, list[dict[str, Any]]] = {}
    for ax, fp in axis_files.items():
        all_ax = load_jsonl(fp)
        audit_prompt_no_label_leakage(all_ax)
        overlap = train_eids.intersection({str(r["example_id"]) for r in all_ax})
        assert len(overlap) == 0, f"LEAKAGE DETECTED: {len(overlap)} examples overlap between train.jsonl and {ax}!"
        if ax == "Axis2_UnseenPatients_Internal":
            ax_pats = {str(r["patient_id"]) for r in all_ax if r.get("patient_id")}
            assert train_clin_pats.isdisjoint(ax_pats), f"CLINICAL PATIENT LEAKAGE in {ax}: {sorted(train_clin_pats & ax_pats)[:5]}"
        elif ax == "Axis3_UnseenExternal_LOCO":
            ax_cohs = {str(r["cohort_id"]) for r in all_ax if r.get("cohort_id")}
            assert train_cohorts.isdisjoint(ax_cohs), f"BLIND LOCO COHORT LEAKAGE in {ax}: {sorted(train_cohorts & ax_cohs)}"
        elif ax == "Axis1_UnseenPerturbations":
            ax_pkeys = {
                (str(r.get("cohort_id", "")), str(r.get("perturbation_name", "")).upper())
                for r in all_ax if str(r.get("perturbation_name", "")).upper() not in ctrl_names
            }
            assert train_pert_keys.isdisjoint(ax_pkeys), f"PERTURBATION LEAKAGE in {ax}: {sorted(train_pert_keys & ax_pkeys)[:5]}"
        axis_datasets[ax] = select_stratified_axis_records(
            ax, all_ax, vector_store, args.max_examples_per_axis, args.seed, min_v2_matched_quota=args.min_v2_matched_quota
        )
        b_counts: dict[str, int] = {}
        s_counts: dict[str, int] = {}
        for r in axis_datasets[ax]:
            b = classify_task_bucket_v3(r)
            sc = classify_scaling_subset(ax, str(r.get("cohort_id", "")))
            b_counts[b] = b_counts.get(b, 0) + 1
            s_counts[sc] = s_counts.get(sc, 0) + 1
        print(f"[Eval-v3.1] {ax}: {len(axis_datasets[ax])}/{len(all_ax)} stratified examples | buckets={b_counts} | subsets={s_counts}")

    # Strictly mutually-blind dataset slice for cross-version v2/v3.0 reference arms (0% training exposure in BOTH v2/v3.0 and v3.1!)
    mutually_blind_datasets: dict[str, list[dict[str, Any]]] = {
        ax: [r for r in recs if classify_scaling_subset(ax, str(r.get("cohort_id", ""))) == "v2_matched_loco"]
        for ax, recs in axis_datasets.items()
        if ax in ("Axis1_UnseenPerturbations", "Axis3_UnseenExternal_LOCO")
    }
    mutually_blind_datasets = {k: v for k, v in mutually_blind_datasets.items() if v}

    base_decoders = _load_base_decoders(Path(args.base_decoder_dir))
    if not Path(args.car_decoders_dir).is_dir():
        raise FileNotFoundError(f"CAR domain decoders dir not found: {args.car_decoders_dir}")
    car_decoders = load_domain_decoders(args.car_decoders_dir, device="cpu")
    if not car_decoders:
        raise FileNotFoundError(f"Loaded 0 CAR domain decoders from: {args.car_decoders_dir}")
    shrinkage_map = load_shrinkage_calibration(shrink_p) if shrink_p else {}

    all_diags: list[dict[str, Any]] = []
    all_hms: list[dict[str, Any]] = []

    # 1. Mean_Shift_Baseline (pred_res = 0 -> canonical deg512_bio_spearman = 0.0000!)
    print("[Eval-v3] Evaluating Mean_Shift_Baseline...")
    for ax, recs in axis_datasets.items():
        for rec in recs:
            ctrl, base, tgt, mask = vector_store.get(str(rec["example_id"]))
            d_r, h_rs = score_prediction(ax, "Mean_Shift_Baseline", rec, ctrl, base, tgt, np.zeros_like(base, dtype=np.float32), mask, clean_bio_mask, g2i, latency_ms=0.05)
            all_diags.append(d_r)
            all_hms.extend(h_rs)

    # 2. Classical_Ridge_Residual (load train-only ridge_skip.npz if available, else fit strictly on train_recs)
    print("[Eval-v3] Evaluating Classical_Ridge_Residual (train-only)...")
    if dense_skip_p is not None and (dense_skip_p / "ridge_skip.npz").is_file():
        ridge_mdl = GroupedRidgeSkipModel.load(dense_skip_p / "ridge_skip.npz")
    else:
        ridge_mdl = GroupedRidgeSkipModel(hvg_k=512, alpha=100.0)
        ridge_mdl.fit_with_grouped_oof(train_recs, vector_store, n_splits=5, seed=args.seed)
    for ax, recs in axis_datasets.items():
        for rec in recs:
            ctrl, base, tgt, mask = vector_store.get(str(rec["example_id"]))
            t_r = time.perf_counter()
            pred_res = ridge_mdl.predict_residual(rec, ctrl, base)
            lat_ms = 1000.0 * (time.perf_counter() - t_r)
            d_r, h_rs = score_prediction(ax, "Classical_Ridge_Residual", rec, ctrl, base, tgt, pred_res, mask, clean_bio_mask, g2i, latency_ms=lat_ms)
            all_diags.append(d_r)
            all_hms.extend(h_rs)

    # 3. Discrete Arms (single base model load, sequential adapter swaps, reusing generations for Raw vs Shrunk!)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    eot_id = get_eot_token_id(tokenizer)
    eos_ids = list(dict.fromkeys([eot_id] + ([int(tokenizer.eos_token_id)] if tokenizer.eos_token_id is not None else [])))
    logits_proc = UniqueGeneLogitsProcessor(tokenizer=tokenizer, valid_genes=genes, prompt_len=0, min_genes=1, device=device)

    discrete_jobs: list[dict[str, Any]] = [
        {"key": "base", "adapter": None, "use_v3_ctx": False, "blind_only": False, "decode_arms": [
            ("ZeroShot_CellGemma_BaseDec", "base", False),
            ("StageA_ZeroShot_CAR_Decoder", "car", False),
        ]},
    ]
    if v2_b_p is not None:
        discrete_jobs.append({"key": "v2_stage_b", "adapter": v2_b_p, "use_v3_ctx": False, "blind_only": True, "decode_arms": [
            ("V2_StageB_Reference", "car", False),
        ]})
    if v2_c_p is not None:
        discrete_jobs.append({"key": "v2_stage_c", "adapter": v2_c_p, "use_v3_ctx": False, "blind_only": True, "decode_arms": [
            ("V2_StageC_Reference", "car", False),
        ]})
    if v3_b_p is not None:
        d_arms = [("V3_1_Discrete_StageB_Raw", "car", False)]
        if shrinkage_map:
            d_arms.append(("V3_1_Discrete_StageB_Shrunk", "car", True))
        discrete_jobs.append({"key": "v3_1_stage_b", "adapter": v3_b_p, "use_v3_ctx": args.use_v3_context, "blind_only": False, "decode_arms": d_arms})
    if v3_c_p is not None:
        d_arms = [("V3_1_Discrete_StageC_Raw", "car", False)]
        if shrinkage_map:
            d_arms.append(("V3_1_Discrete_StageC_Shrunk", "car", True))
        discrete_jobs.append({"key": "v3_1_stage_c", "adapter": v3_c_p, "use_v3_ctx": args.use_v3_context, "blind_only": False, "decode_arms": d_arms})

    print(f"[Eval-v3] Loading base {args.model_path} in bf16 for {len(discrete_jobs)} discrete generation groups...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16, attn_implementation=args.attn_impl,
        trust_remote_code=True, low_cpu_mem_usage=True,
    ).to(device)
    base_model.eval()

    for job in discrete_jobs:
        if job["adapter"] is None:
            eval_model = base_model
        else:
            print(f"[Eval-v3] Loading adapter '{job['key']}' from {job['adapter']}...")
            eval_model = PeftModel.from_pretrained(base_model, str(job["adapter"]), is_trainable=False)
            eval_model.eval()

        raw_log_rows: list[dict[str, Any]] = []
        target_datasets = mutually_blind_datasets if job.get("blind_only", False) else axis_datasets
        for ax, recs in target_datasets.items():
            t_ax = time.perf_counter()
            gens = run_batched_discrete_generation(
                eval_model, tokenizer, recs, logits_proc, gene_set, eos_ids,
                args.gen_batch_size, args.max_prompt_tokens, args.max_new_tokens,
                job["use_v3_ctx"], device,
            )
            print(f"[Eval-v3] Generated '{job['key']}' on {ax} ({len(recs)} ex in {time.perf_counter() - t_ax:.1f}s)")
            for rec, (txt, lat_ms) in zip(recs, gens):
                raw_log_rows.append({"axis": ax, "example_id": str(rec["example_id"]), "cohort_id": str(rec.get("cohort_id")), "task_bucket_v3": classify_task_bucket_v3(rec), "generation": txt, "latency_ms": round(lat_ms, 2)})
                ctrl, base, tgt, mask = vector_store.get(str(rec["example_id"]))
                for arm_name, dec_kind, use_shrink in job["decode_arms"]:
                    if dec_kind == "base":
                        dec_obj, dname = _resolve_base_decoder(base_decoders, rec)
                    else:
                        dec_obj, dname = _resolve_car_decoder(car_decoders, rec)
                    sp = (shrinkage_map.get(dname) or shrinkage_map.get("global")) if use_shrink else None
                    _, _, pred_res_vec, _, _, pst = reconstruct_expression_from_text_v3(
                        txt, genes, ctrl, base, dec_obj, gene_to_idx=g2i, shrinkage_params=sp, device="cpu"
                    )
                    d_r, h_rs = score_prediction(
                        ax, arm_name, rec, ctrl, base, tgt, pred_res_vec, mask, clean_bio_mask, g2i, parse_stats=pst, latency_ms=lat_ms
                    )
                    all_diags.append(d_r)
                    all_hms.extend(h_rs)

        with open(raw_dir / f"{job['key']}.jsonl", "w", encoding="utf-8") as fh:
            for rr in raw_log_rows:
                fh.write(json.dumps(rr, ensure_ascii=False) + "\n")

        if job["adapter"] is not None:
            # Cleanly unload Peft wrapper back to pristine base_model (clearing any lingering peft_config)
            base_model = eval_model.unload()
            if hasattr(base_model, "peft_config"):
                try:
                    delattr(base_model, "peft_config")
                except Exception:
                    pass
            del eval_model
            clear_cuda_cache()

    del base_model
    clear_cuda_cache()

    # 4. Dense Arms (1-forward-pass ~50ms/sample!): v3.0 references strictly on mutually-blind LOCO, v3.1 on all axes
    dense_jobs = [
        ("V3_0_Dense_PureNeural_Ref", v30_dense_pure_p, True),
        ("V3_0_Dense_SkipAnchored_Ref", v30_dense_skip_p, True),
        ("V3_1_Dense_PureNeural", dense_pure_p, False),
        ("V3_1_Dense_SkipAnchored", dense_skip_p, False),
    ]
    for arm_name, ckpt_p, blind_only in dense_jobs:
        if ckpt_p is None:
            continue
        t_d = time.perf_counter()
        target_ds = mutually_blind_datasets if blind_only else axis_datasets
        if not target_ds:
            continue
        print(f"[Eval-v3.1] Evaluating {arm_name} ({'v2_matched_loco ONLY' if blind_only else 'all axes'}) from {ckpt_p}...")
        d_rows, h_rows = evaluate_dense_checkpoint(
            arm_name, ckpt_p, args.model_path, args.attn_impl, target_ds, vector_store,
            genes, g2i, clean_bio_mask, args.dense_max_prompt_tokens, device,
        )
        all_diags.extend(d_rows)
        all_hms.extend(h_rows)
        print(f"[Eval-v3.1] Completed {arm_name} ({len(d_rows)} predictions in {time.perf_counter() - t_d:.1f}s)")

    # 5. Aggregate Summaries + Dual Matched-Scaling (12->49->102) vs Expanded Subset Summaries + Paired Wilcoxon Tests
    diag_df = pd.DataFrame(all_diags)
    hm_df = pd.DataFrame(all_hms)
    diag_df.to_csv(out_dir / "benchmark_per_example_diagnostics.csv", index=False)

    def _summarize_slice(slice_df: pd.DataFrame, axis_label: str, subset_label: str) -> list[dict[str, Any]]:
        rows_out: list[dict[str, Any]] = []
        if slice_df.empty:
            return rows_out
        ref_maps: dict[str, dict[str, float]] = {}
        for ref_arm in (
            "ZeroShot_CellGemma_BaseDec", "Mean_Shift_Baseline", "Classical_Ridge_Residual",
            "V2_StageB_Reference", "V3_0_Dense_PureNeural_Ref",
        ):
            sub_r = slice_df[slice_df["arm"] == ref_arm]
            if not sub_r.empty:
                ref_maps[ref_arm] = dict(zip(sub_r["example_id"], sub_r["deg512_bio_spearman"]))

        for arm in dict.fromkeys(slice_df["arm"].tolist()):
            sub = slice_df[slice_df["arm"] == arm]
            m_rho, lo_rho, hi_rho = _boot_ci_mean(sub["deg512_bio_spearman"].to_numpy(), seed=args.seed)
            m_dir, lo_dir, hi_dir = _boot_ci_mean(sub["top20_bio_dir"].to_numpy(), seed=args.seed + 1)
            m_rmse, _, _ = _boot_ci_mean(sub["delta_rmse"].to_numpy(), seed=args.seed + 2)
            row = {
                "axis": axis_label,
                "scaling_subset": subset_label,
                "arm": arm,
                "n_examples": int(len(sub)),
                "n_cohorts": int(sub["cohort_id"].nunique()),
                "deg512_bio_spearman": m_rho,
                "deg512_bio_spearman_ci95_lo": lo_rho,
                "deg512_bio_spearman_ci95_hi": hi_rho,
                "deg512_bio_pearson": round(float(sub["deg512_bio_pearson"].mean()), 4),
                "deg512_all_spearman": round(float(sub["deg512_all_spearman"].mean()), 4),
                "genome_lfc_bio_spearman": round(float(sub["genome_lfc_bio_spearman"].mean()), 4),
                "top20_bio_dir": m_dir,
                "top20_bio_dir_ci95_lo": lo_dir,
                "top20_bio_dir_ci95_hi": hi_dir,
                "top50_bio_spearman": round(float(sub["top50_bio_spearman"].mean()), 4),
                "delta_rmse": m_rmse,
                "hallmark_cos": round(float(sub["hallmark_cos"].mean()), 4),
                "hallmark_sign": round(float(sub["hallmark_sign"].mean()), 4),
                "hallmark_mae": round(float(sub["hallmark_mae"].mean()), 4),
                "duplicate_frac": round(float(sub["duplicate_frac"].mean()), 4),
                "n_unique_valid": round(float(sub["n_unique_valid"].mean()), 1),
                "mean_latency_ms": round(float(sub["latency_ms"].mean()), 2),
            }
            cur_map = dict(zip(sub["example_id"], sub["deg512_bio_spearman"]))
            for ref_k, col_p in (
                ("ZeroShot_CellGemma_BaseDec", "p_wilcoxon_vs_zeroshot"),
                ("Mean_Shift_Baseline", "p_wilcoxon_vs_meanshift"),
                ("Classical_Ridge_Residual", "p_wilcoxon_vs_ridge"),
                ("V2_StageB_Reference", "p_wilcoxon_vs_v2_stageb"),
                ("V3_0_Dense_PureNeural_Ref", "p_wilcoxon_vs_v3_0_dense_pure"),
            ):
                if ref_k in ref_maps and arm != ref_k:
                    common = sorted(set(cur_map.keys()) & set(ref_maps[ref_k].keys()))
                    row[col_p] = _paired_wilcoxon(
                        np.asarray([cur_map[e] for e in common]),
                        np.asarray([ref_maps[ref_k][e] for e in common]),
                    )
                else:
                    row[col_p] = None
            rows_out.append(row)
        return rows_out

    summary_rows: list[dict[str, Any]] = []
    scaling_subset_rows: list[dict[str, Any]] = []
    for ax in axis_datasets.keys():
        ax_df = diag_df[diag_df["axis"] == ax]
        # Primary full v3.1 axis summary (excluding blind-only cross-version refs that cover only v2_matched_loco)
        full_n = len(axis_datasets[ax])
        full_arms = [a for a in dict.fromkeys(ax_df["arm"].tolist()) if len(ax_df[ax_df["arm"] == a]) == full_n]
        summary_rows.extend(_summarize_slice(ax_df[ax_df["arm"].isin(full_arms)], ax, "all_v3_1"))
        scaling_subset_rows.extend(_summarize_slice(ax_df[ax_df["arm"].isin(full_arms)], ax, "all_v3_1"))
        for sub_tag in ("v2_matched_loco", "v3_1_new_loco", "internal_heldout"):
            sub_df = ax_df[ax_df["scaling_subset"] == sub_tag]
            if not sub_df.empty:
                scaling_subset_rows.extend(_summarize_slice(sub_df, ax, sub_tag))

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(out_dir / "benchmark_perturbation_summary.csv", index=False)
    pd.DataFrame(scaling_subset_rows).to_csv(out_dir / "benchmark_scaling_law_subset_summary.csv", index=False)

    # Per-cohort summary
    pc_df = diag_df.groupby(["axis", "cohort_id", "task_bucket_v3", "arm"], as_index=False).agg(
        n_examples=("example_id", "count"),
        deg512_bio_spearman=("deg512_bio_spearman", "mean"),
        top20_bio_dir=("top20_bio_dir", "mean"),
        delta_rmse=("delta_rmse", "mean"),
        hallmark_cos=("hallmark_cos", "mean"),
        hallmark_mae=("hallmark_mae", "mean"),
    ).round(4)
    pc_df.to_csv(out_dir / "benchmark_per_cohort_summary.csv", index=False)

    # 5-Bucket & Sub-Axis breakdown (explicitly separates crispr_lof vs crispr_gof vs car_construct vs cytokine_drug!)
    bkt_df = diag_df.groupby(["axis", "task_bucket_v3", "novel_perturbation_globally", "arm"], as_index=False).agg(
        n_examples=("example_id", "count"),
        deg512_bio_spearman=("deg512_bio_spearman", "mean"),
        top20_bio_dir=("top20_bio_dir", "mean"),
        delta_rmse=("delta_rmse", "mean"),
        hallmark_cos=("hallmark_cos", "mean"),
        hallmark_mae=("hallmark_mae", "mean"),
    ).round(4)
    bkt_df.to_csv(out_dir / "benchmark_bucket_and_subaxis_summary.csv", index=False)

    # Hallmark breakdown
    hm_sum_df = hm_df.groupby(["axis", "arm", "module"], as_index=False).agg(
        n_examples=("example_id", "count"),
        true_mean_delta=("true_mean_delta", "mean"),
        pred_mean_delta=("pred_mean_delta", "mean"),
        mae=("mae", "mean"),
        sign_match=("sign_match", "mean"),
    ).round(4)
    hm_sum_df.to_csv(out_dir / "benchmark_hallmark_breakdown.csv", index=False)

    # Axis 4: Merge P2 3-Stream Clinical Outcome + Survival + Landmark CSVs if provided
    clin_frames: list[pd.DataFrame] = []
    if tristream_p is not None:
        for fn, tag in (("baseline_loco_summary.csv", "baseline_day0"), ("landmark_dynamic_loco_summary.csv", "landmark_dynamic")):
            fp = tristream_p / fn
            if fp.is_file():
                df_c = pd.read_csv(fp)
                if not df_c.empty:
                    df_c.insert(0, "clinical_table", tag)
                    clin_frames.append(df_c)
    clin_merged = pd.concat(clin_frames, ignore_index=True) if clin_frames else pd.DataFrame()
    clin_merged.to_csv(out_dir / "benchmark_clinical_loco_merged.csv", index=False)

    master = {
        "schema_version": "3.1.0",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "vram_stats_gb": get_vram_stats_gb(device),
        "zero_train_overlap_verified": True,
        "cross_version_refs_restricted_to_mutually_blind_v2_loco": True,
        "axes_example_counts": {k: len(v) for k, v in axis_datasets.items()},
        "mutually_blind_v2_loco_counts": {k: len(v) for k, v in mutually_blind_datasets.items()},
        "arms_evaluated": list(dict.fromkeys(diag_df["arm"].tolist())),
        "perturbation_summary": summary_rows,
        "scaling_law_subset_summary": scaling_subset_rows,
        "clinical_axis4_rows": int(len(clin_merged)),
    }
    (out_dir / "benchmark_master_report.json").write_text(json.dumps(master, indent=2), encoding="utf-8")

    print("\n[Eval-v3] === UNIFIED 3-AXIS PERTURBATION BENCHMARK SUMMARY ===")
    for row in summary_rows:
        print(
            f"  {row['axis']:29s} | {row['arm']:28s} | bio_ρ={row['deg512_bio_spearman']:+.4f} "
            f"[{row['deg512_bio_spearman_ci95_lo']:+.3f},{row['deg512_bio_spearman_ci95_hi']:+.3f}] | "
            f"top20={row['top20_bio_dir']:.4f} | rmse={row['delta_rmse']:.4f} | "
            f"hm_cos={row['hallmark_cos']:+.4f} | hm_mae={row['hallmark_mae']:.4f} | "
            f"p_vs_ridge={row['p_wilcoxon_vs_ridge']} | {row['mean_latency_ms']:.1f}ms"
        )
    print(f"[Eval-v3] COMPLETE ({master['elapsed_s']}s) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
