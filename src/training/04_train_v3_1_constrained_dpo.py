#!/usr/bin/env python3
"""CAR-CellGemma v3 Stage C / P3b: Constrained-Aligned Polarity-Contrastive Offline DPO.

Upgrades v2 Stage C based on V2_FINAL_AUDIT findings:
  1. Mixed Constrained + Unconstrained Rollouts (`--rollout-mode mixed`, default):
     Generates N/2 `UniqueGeneLogitsProcessor`-constrained + N/2 unconstrained rollouts per
     prompt (`num_return_sequences=N/2` each -> 2 batched calls), aligning DPO 1:1 with deployed
     constrained inference while still penalizing unconstrained repetition loops!
  2. Explicit Polarity-Contrastive Contrast on `crispr_gof` & `car_construct` Prompts:
     Eliminates v2's GOF/construct sign inversion (`GSE190604`, `GSE263256`, `GSE259352`,
     `GSE262686`) by scoring polarity-inverted rollouts (`invert_residual_polarity`) on training
     prompts and logging transparent `pair_source` provenance (`on_policy`, `polarity_inv_neg`,
     `gof_sign_anchor`). Strictly train-only (0% leakage into val/test).
  3. Calibrated v3 Biological Reward (NO Coverage-Inflation Bonus + Explicit RMSE Penalty):
       R_v3 = 0.50 * r_corr (clean-bio masked top-512 0.5*Spearman + 0.5*Pearson)
            + 0.20 * r_dir  (Top-20 DEG direction concordance)
            + 0.20 * r_hallmark (6 CAR-T hallmark modules)
            + 0.10 * r_syntax (vocab_valid_frac)
            - 0.20 * min(2.0, delta_rmse / max(0.05, true_lfc_rms))
            - 0.20 * duplicate_frac
            - 0.10 * invalid_gene_frac
            - 0.10 * inv_penalty
     Supports optional `--shrinkage-json` (P1b) inside `reconstruct_expression_from_text_v3`.
  4. Stratified 5-Bucket Prompt Selection (`--max-prompts 250` -> ~50/bucket across all 5 buckets)
     and 5-bucket per-bucket validation tracking BOTH constrained & unconstrained generation.
  5. Live-Verified Single-GPU RTX A6000 Gemma 4 E4B Chain-Rule DPO Backward:
     Single base model + multi-adapter (`default` + frozen `ref_sft`), `disable_lora_dropout`,
     isolated `gemma4_shared_kv_context` blocks, `min_target_tokens=584`, peak VRAM <= 23 GiB.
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
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessorList,
    get_cosine_schedule_with_warmup,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from car_cellgemma_utils_v3_1 import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    SplitVectorStore,
    UniqueGeneLogitsProcessor,
    assert_rule0_safe_output_dir,
    audit_prompt_no_label_leakage,
    classify_task_bucket_v3,
    clear_cuda_cache,
    compute_response_token_logps,
    decode_generation_tokens,
    disable_kv_cache_for_training,
    disable_lora_dropout,
    discover_safe_gemma4_lora_targets,
    enable_gemma4_selective_gradient_checkpointing,
    encode_prompt_batch_for_generation,
    encode_prompt_for_generation,
    extract_prompt_and_target,
    gemma4_shared_kv_context,
    get_eot_token_id,
    get_vram_stats_gb,
    hallmark_module_alignment,
    invert_residual_polarity,
    load_domain_decoders,
    load_gene_vocab,
    load_jsonl,
    load_shrinkage_calibration,
    parse_residual_tokens,
    reconstruct_expression_from_text_v3,
    reset_cuda_peak_stats,
    safe_pearson,
    safe_spearman,
    set_seed,
    tokenize_sft_pair,
    topk_deg_direction_concordance,
    verify_peft_lora_attachment,
)

BUCKET_ORDER_V3: tuple[str, ...] = (
    "clinical_car",
    "crispr_lof",
    "crispr_gof",
    "car_construct",
    "cytokine_drug",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CAR-CellGemma v3.1 Stage C (P3b): Constrained Polarity-Contrastive DPO")
    p.add_argument("--project-root", type=str, default="./workspace/v3_1")
    p.add_argument("--train-prompts-jsonl", type=str, default=None)
    p.add_argument("--val-prompts-jsonl", type=str, default=None)
    p.add_argument("--vectors-dir", type=str, default=None)
    p.add_argument("--gene-vocab-json", type=str, default="./workspace/v3_1/data/processed/gene_vocab.json")
    p.add_argument("--decoders-dir", type=str, default="./workspace/v3_1/checkpoints/stage_a1_decoders_v3_1/decoders")
    p.add_argument("--shrinkage-json", type=str, default=None, help="Optional P1b shrinkage_calibration.json")
    p.add_argument("--use-v3-context", action="store_true")
    p.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)
    p.add_argument("--sft-adapter-dir", type=str, required=True, help="Stage-B v3 LoRA-SFT checkpoint")
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--attn-impl", type=str, default="sdpa", choices=["sdpa", "eager", "flash_attention_2"])
    # Rollout settings
    p.add_argument("--rollout-mode", type=str, default="mixed", choices=["mixed", "constrained", "unconstrained"])
    p.add_argument("--num-rollouts", type=int, default=4, help="Total rollouts per prompt (must be >=2; even for mixed)")
    p.add_argument("--max-prompts", type=int, default=300, help="Stratified 5-bucket training prompts (~60/bucket)")
    p.add_argument("--max-seq-len", type=int, default=3584)
    p.add_argument("--min-target-tokens", type=int, default=584)
    p.add_argument("--max-prompt-tokens", type=int, default=3000)
    p.add_argument("--max-new-tokens", type=int, default=576)
    p.add_argument("--rollout-temperature", type=float, default=0.7)
    p.add_argument("--rollout-top-p", type=float, default=0.92)
    p.add_argument("--ce-chunk-size", type=int, default=256)
    p.add_argument("--reuse-pairs", action="store_true")
    p.add_argument("--disable-polarity-hard-negatives", action="store_true")
    p.add_argument("--disable-gof-sign-anchor", action="store_true")
    p.add_argument("--enable-prompt-invariance", action="store_true", default=False)
    # Reward weights (v3 calibrated: no coverage inflation bonus + explicit RMSE penalty)
    p.add_argument("--w-corr", type=float, default=0.50)
    p.add_argument("--w-dir", type=float, default=0.20)
    p.add_argument("--w-hallmark", type=float, default=0.20)
    p.add_argument("--w-syntax", type=float, default=0.10)
    p.add_argument("--w-rmse", type=float, default=0.20)
    p.add_argument("--w-dup", type=float, default=0.20)
    p.add_argument("--w-invalid", type=float, default=0.10)
    p.add_argument("--w-invariance", type=float, default=0.10)
    p.add_argument("--min-reward-gap", type=float, default=0.04)
    # DPO optimization
    p.add_argument("--beta", type=float, default=0.10)
    p.add_argument("--dpo-length-norm", action="store_true", default=True)
    p.add_argument("--sft-anchor-weight", type=float, default=0.05, help="Small NLL anchor on chosen to stabilize DPO")
    p.add_argument("--dpo-epochs", type=int, default=2)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--eval-val-prompts", type=int, default=40, help="Stratified 5-bucket val prompts (8/bucket)")
    p.add_argument("--eval-gen-batch-size", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _resolve_decoder(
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


def select_stratified_5bucket_prompts(
    records: list[dict[str, Any]],
    vector_store: SplitVectorStore,
    max_n: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_b_c: dict[str, dict[str, list[dict[str, Any]]]] = {b: {} for b in BUCKET_ORDER_V3}
    for r in records:
        if str(r.get("example_id", "")) not in vector_store:
            continue
        b = classify_task_bucket_v3(r)
        c = str(r.get("cohort_id", "unk"))
        by_b_c.setdefault(b, {}).setdefault(c, []).append(r)

    # Round-robin cohorts inside each bucket, then round-robin across all 5 buckets
    bucket_queues: dict[str, list[dict[str, Any]]] = {}
    for b, cmap in by_b_c.items():
        for lst in cmap.values():
            rng.shuffle(lst)
        q: list[dict[str, Any]] = []
        cnames = sorted(cmap.keys())
        while True:
            prog = False
            for c in cnames:
                if cmap[c]:
                    q.append(cmap[c].pop())
                    prog = True
            if not prog:
                break
        bucket_queues[b] = q

    selected: list[dict[str, Any]] = []
    active_buckets = [b for b in BUCKET_ORDER_V3 if bucket_queues.get(b)]
    while len(selected) < max_n:
        prog = False
        for b in active_buckets:
            if bucket_queues[b] and len(selected) < max_n:
                selected.append(bucket_queues[b].pop(0))
                prog = True
        if not prog:
            break
    return selected


def compute_verifiable_bio_reward_v3(
    raw_text: str,
    rec: dict[str, Any],
    ctrl: np.ndarray,
    base: np.ndarray,
    tgt: np.ndarray,
    mask: np.ndarray,
    clean_bio_mask: np.ndarray,
    genes: list[str],
    g2i: dict[str, int],
    decoder: Any | None,
    shrinkage_params: dict[str, Any] | None,
    args: argparse.Namespace,
    inv_jaccard: float = 1.0,
) -> dict[str, float]:
    """Calibrated v3 biological reward (clean-bio correlation + direction + hallmarks - RMSE - dup - invalid)."""
    _, pred_lfc, pred_res, _, _, pst = reconstruct_expression_from_text_v3(
        raw_text, genes, ctrl, base, decoder, gene_to_idx=g2i, shrinkage_params=shrinkage_params, device="cpu"
    )
    true_res = tgt - base
    true_lfc = tgt - ctrl
    bio_m = mask & clean_bio_mask
    if not bio_m.any():
        bio_m = mask
    tr_rb, pr_rb = true_res[bio_m], pred_res[bio_m]
    tr_l, pr_l = true_lfc[mask], pred_lfc[mask]

    if len(tr_rb) >= 3:
        top_idx = np.argsort(np.abs(tr_rb))[::-1][: min(512, len(tr_rb))]
        rho = safe_spearman(tr_rb[top_idx], pr_rb[top_idx])
        pear = safe_pearson(tr_rb[top_idx], pr_rb[top_idx])
        r_corr = 0.5 * rho + 0.5 * pear
        r_dir = topk_deg_direction_concordance(tr_rb, pr_rb, k=20)
        delta_rmse = float(np.sqrt(np.mean(np.square(tr_l - pr_l)))) if len(tr_l) > 0 else 0.0
        true_rms = max(0.05, float(np.sqrt(np.mean(np.square(tr_l))))) if len(tr_l) > 0 else 0.05
        rmse_ratio = min(2.0, delta_rmse / true_rms)
    else:
        rho = pear = r_corr = r_dir = delta_rmse = 0.0
        rmse_ratio = 1.0

    hm = hallmark_module_alignment(true_lfc, pred_lfc, g2i)
    r_hm = 0.5 * float(hm["module_cosine"]) + 0.5 * (2.0 * float(hm["module_sign_concordance"]) - 1.0)
    r_syntax = float(pst["vocab_valid_frac"])
    dup_frac = float(pst["duplicate_frac"])
    inv_gene_frac = float(pst["invalid_gene_frac"])
    inv_pen = max(0.0, 1.0 - float(inv_jaccard))

    total = (
        args.w_corr * r_corr
        + args.w_dir * r_dir
        + args.w_hallmark * r_hm
        + args.w_syntax * r_syntax
        - args.w_rmse * rmse_ratio
        - args.w_dup * dup_frac
        - args.w_invalid * inv_gene_frac
        - args.w_invariance * inv_pen
    )
    if int(pst["n_unique_valid"]) < 3:
        total -= 0.50

    return {
        "reward": float(total),
        "bio_spearman": float(rho),
        "bio_pearson": float(pear),
        "r_corr": float(r_corr),
        "r_dir": float(r_dir),
        "r_hallmark": float(r_hm),
        "r_syntax": float(r_syntax),
        "delta_rmse": float(delta_rmse),
        "rmse_ratio": float(rmse_ratio),
        "dup_frac": float(dup_frac),
        "invalid_gene_frac": float(inv_gene_frac),
        "n_unique_valid": float(pst["n_unique_valid"]),
    }


@torch.no_grad()
def generate_rollouts_for_prompt(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    logits_proc: UniqueGeneLogitsProcessor,
    gene_set: set[str],
    eos_ids: list[int],
    args: argparse.Namespace,
    device: torch.device,
) -> list[tuple[str, bool]]:
    """Generates mixed constrained + unconstrained rollouts for one prompt -> [(text, is_constrained)]."""
    enc = encode_prompt_for_generation(tokenizer, prompt, max_prompt_tokens=args.max_prompt_tokens, device=device)
    prompt_len = int(enc["input_ids"].shape[1])

    plan: list[tuple[bool, int]] = []
    if args.rollout_mode == "mixed":
        n_c = max(1, args.num_rollouts // 2)
        n_u = max(1, args.num_rollouts - n_c)
        plan = [(True, n_c), (False, n_u)]
    elif args.rollout_mode == "constrained":
        plan = [(True, args.num_rollouts)]
    else:
        plan = [(False, args.num_rollouts)]

    out: list[tuple[str, bool]] = []
    for is_con, n_seq in plan:
        lp_list = None
        if is_con:
            logits_proc.reset(prompt_len=prompt_len)
            lp_list = LogitsProcessorList([logits_proc])
        gen = model.generate(
            **enc,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.rollout_temperature,
            top_p=args.rollout_top_p,
            num_return_sequences=n_seq,
            use_cache=True,
            eos_token_id=eos_ids,
            pad_token_id=int(tokenizer.pad_token_id),
            logits_processor=lp_list,
        )
        for i in range(n_seq):
            txt = decode_generation_tokens(
                tokenizer, gen[i, prompt_len:], max_new_tokens=args.max_new_tokens,
                eos_ids=eos_ids, valid_genes=gene_set, constrained=is_con
            )
            out.append((txt, is_con))
    return out


def _sequence_tensors_from_pair(
    tokenizer: Any, prompt: str, response: str, max_seq_len: int, min_target_tokens: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tok = tokenize_sft_pair(tokenizer, prompt, response, max_seq_len=max_seq_len, min_target_tokens=min_target_tokens)
    return (
        torch.tensor([tok["input_ids"]], dtype=torch.long, device=device),
        torch.tensor([tok["attention_mask"]], dtype=torch.long, device=device),
        torch.tensor([tok["labels"]], dtype=torch.long, device=device),
    )


@torch.no_grad()
def evaluate_v3_dpo(
    model: torch.nn.Module,
    tokenizer: Any,
    val_records: list[dict[str, Any]],
    vector_store: SplitVectorStore,
    genes: list[str],
    g2i: dict[str, int],
    clean_bio_mask: np.ndarray,
    decoders: dict[str, tuple[Any, dict[str, float]]],
    shrinkage_map: dict[str, dict[str, Any]],
    logits_proc: UniqueGeneLogitsProcessor,
    eos_ids: list[int],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluates BOTH constrained (production) and unconstrained (weight-level) across all 5 buckets."""
    model.eval()
    gene_set = set(genes)
    results: dict[str, Any] = {}

    for mode_tag, is_con in (("constrained", True), ("unconstrained", False)):
        rews, rhos, dirs, rmses, dups = [], [], [], [], []
        by_bkt_rho: dict[str, list[float]] = {b: [] for b in BUCKET_ORDER_V3}
        for start in range(0, len(val_records), args.eval_gen_batch_size):
            chunk = val_records[start : start + args.eval_gen_batch_size]
            prompts = [extract_prompt_and_target(r, use_v3_context=args.use_v3_context)[0] for r in chunk]
            enc = encode_prompt_batch_for_generation(tokenizer, prompts, max_prompt_tokens=args.max_prompt_tokens, device=device)
            prompt_len = int(enc["input_ids"].shape[1])
            lp_list = None
            if is_con:
                logits_proc.reset(prompt_len=prompt_len)
                lp_list = LogitsProcessorList([logits_proc])
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=eos_ids,
                pad_token_id=int(tokenizer.pad_token_id),
                logits_processor=lp_list,
            )
            for i, rec in enumerate(chunk):
                txt = decode_generation_tokens(
                    tokenizer, gen[i, prompt_len:], max_new_tokens=args.max_new_tokens,
                    eos_ids=eos_ids, valid_genes=gene_set, constrained=is_con
                )
                ctrl, base, tgt, mask = vector_store.get(str(rec["example_id"]))
                dec, dname = _resolve_decoder(decoders, rec)
                sp = shrinkage_map.get(dname) or shrinkage_map.get("global")
                sc = compute_verifiable_bio_reward_v3(
                    txt, rec, ctrl, base, tgt, mask, clean_bio_mask, genes, g2i, dec, sp, args
                )
                bkt = classify_task_bucket_v3(rec)
                rews.append(sc["reward"])
                rhos.append(sc["bio_spearman"])
                dirs.append(sc["r_dir"])
                rmses.append(sc["delta_rmse"])
                dups.append(sc["dup_frac"])
                by_bkt_rho.setdefault(bkt, []).append(sc["bio_spearman"])

        bkt_means = {b: round(float(np.mean(v)), 4) for b, v in by_bkt_rho.items() if v}
        results[mode_tag] = {
            "mean_reward": round(float(np.mean(rews)) if rews else 0.0, 4),
            "mean_bio_spearman": round(float(np.mean(rhos)) if rhos else 0.0, 4),
            "macro_5bucket_bio_spearman": round(float(np.mean(list(bkt_means.values()))) if bkt_means else 0.0, 4),
            "mean_top20_dir": round(float(np.mean(dirs)) if dirs else 0.0, 4),
            "mean_delta_rmse": round(float(np.mean(rmses)) if rmses else 0.0, 4),
            "mean_dup_frac": round(float(np.mean(dups)) if dups else 0.0, 4),
            "per_bucket_bio_spearman": bkt_means,
        }
    return results


def main() -> int:
    t0 = time.perf_counter()
    args = parse_args()
    set_seed(args.seed)
    reset_cuda_peak_stats()
    out_dir = Path(args.output_dir)
    assert_rule0_safe_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    proj = Path(args.project_root)
    train_p = Path(args.train_prompts_jsonl or (proj / "corpus" / "grpo" / "train_prompts.jsonl"))
    val_p = Path(args.val_prompts_jsonl or (proj / "corpus" / "grpo" / "val_prompts.jsonl"))
    vectors_dir = Path(args.vectors_dir or (proj / "corpus" / "vectors"))
    sft_dir = Path(args.sft_adapter_dir)
    if not sft_dir.is_dir():
        raise FileNotFoundError(f"SFT adapter directory not found: {sft_dir}")

    train_all = load_jsonl(train_p)
    val_all = load_jsonl(val_p)
    audit_prompt_no_label_leakage(train_all)
    audit_prompt_no_label_leakage(val_all)

    genes, g2i, _, clean_bio_mask = load_gene_vocab(args.gene_vocab_json)
    gene_set = set(genes)
    vector_store = SplitVectorStore(vectors_dir, splits=["train", "val"])
    if not Path(args.decoders_dir).is_dir():
        raise FileNotFoundError(f"CAR decoders directory not found: {args.decoders_dir}")
    decoders = load_domain_decoders(args.decoders_dir, device="cpu")
    if not decoders:
        raise FileNotFoundError(f"Loaded 0 domain decoders from: {args.decoders_dir}")
    shrinkage_map = load_shrinkage_calibration(args.shrinkage_json) if args.shrinkage_json else {}

    train_prompts = select_stratified_5bucket_prompts(train_all, vector_store, max_n=args.max_prompts, seed=args.seed)
    val_prompts = select_stratified_5bucket_prompts(val_all, vector_store, max_n=args.eval_val_prompts, seed=args.seed + 13)
    bkt_dist = {}
    for r in train_prompts:
        b = classify_task_bucket_v3(r)
        bkt_dist[b] = bkt_dist.get(b, 0) + 1
    print(f"[P3b-DPO-v3] Selected {len(train_prompts)} train prompts ({bkt_dist}) and {len(val_prompts)} val prompts.")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    eot_id = get_eot_token_id(tokenizer)
    eos_ids = list(dict.fromkeys([eot_id] + ([int(tokenizer.eos_token_id)] if tokenizer.eos_token_id is not None else [])))
    logits_proc = UniqueGeneLogitsProcessor(tokenizer=tokenizer, valid_genes=genes, prompt_len=0, min_genes=1, device=device)

    # Load single Gemma 4 E4B base + dual adapters ('default' trainable + 'ref_sft' frozen)
    print(f"[P3b-DPO-v3] Loading base {args.model_path} + Stage-B adapter {sft_dir}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16, attn_implementation=args.attn_impl,
        trust_remote_code=True, low_cpu_mem_usage=True,
    ).to(device)
    discovery = discover_safe_gemma4_lora_targets(base_model, args.model_path, include_mlp=True, run_forward_probe=True)
    model = PeftModel.from_pretrained(base_model, str(sft_dir), adapter_name="default", is_trainable=True)
    model.load_adapter(str(sft_dir), adapter_name="ref_sft", is_trainable=False)
    for n, p in model.named_parameters():
        if ".ref_sft." in n:
            p.requires_grad = False
    model.set_adapter("default")
    n_drop_off = disable_lora_dropout(model)
    lora_audit = verify_peft_lora_attachment(model, discovery)
    print(f"[P3b-DPO-v3] Adapters ready: {lora_audit} | disabled {n_drop_off} LoRA dropout modules.")

    # Phase 1: Rollout & Polarity-Contrastive Preference Pair Construction (or cached reuse)
    pairs_path = out_dir / "offline_dpo_pairs.jsonl"
    pairs: list[dict[str, Any]] = []
    if args.reuse_pairs and pairs_path.is_file():
        pairs = load_jsonl(pairs_path)
        print(f"[P3b-DPO-v3] Reused {len(pairs)} cached preference pairs from {pairs_path}")
    else:
        t_gen = time.perf_counter()
        model.eval()
        model.set_adapter("default")
        pair_sources: dict[str, int] = {}
        for idx_p, rec in enumerate(train_prompts):
            eid = str(rec["example_id"])
            prompt, ref_resp = extract_prompt_and_target(rec, use_v3_context=args.use_v3_context)
            ctrl, base, tgt, mask = vector_store.get(eid)
            dec, dname = _resolve_decoder(decoders, rec)
            sp = shrinkage_map.get(dname) or shrinkage_map.get("global")
            bkt = classify_task_bucket_v3(rec)

            rollouts = generate_rollouts_for_prompt(model, tokenizer, prompt, logits_proc, gene_set, eos_ids, args, device)
            scored: list[dict[str, Any]] = []
            for txt, is_con in rollouts:
                if not txt.strip():
                    continue
                sc = compute_verifiable_bio_reward_v3(
                    txt, rec, ctrl, base, tgt, mask, clean_bio_mask, genes, g2i, dec, sp, args
                )
                scored.append({"text": txt, "is_constrained": is_con, "source": "on_policy", **sc})

            if not scored:
                continue
            scored.sort(key=lambda x: x["reward"], reverse=True)
            best = scored[0]
            worst = scored[-1]
            pair_src = "on_policy"

            # Explicit Polarity-Contrastive Hard Negatives for crispr_gof & car_construct (strictly train-only!)
            if bkt in ("crispr_gof", "car_construct"):
                if (not args.disable_polarity_hard_negatives) and best["bio_spearman"] > 0.03:
                    inv_txt = invert_residual_polarity(best["text"])
                    inv_sc = compute_verifiable_bio_reward_v3(
                        inv_txt, rec, ctrl, base, tgt, mask, clean_bio_mask, genes, g2i, dec, sp, args
                    )
                    if inv_sc["reward"] < worst["reward"] or (best["reward"] - worst["reward"]) < args.min_reward_gap:
                        worst = {"text": inv_txt, "is_constrained": best["is_constrained"], "source": "polarity_inv_neg", **inv_sc}
                        pair_src = "polarity_inv_neg"
                elif (not args.disable_gof_sign_anchor) and best["bio_spearman"] <= 0.0 and ref_resp.strip():
                    # When all on-policy rollouts on a GOF/construct training prompt have inverted sign, anchor with GT
                    ref_sc = compute_verifiable_bio_reward_v3(
                        ref_resp, rec, ctrl, base, tgt, mask, clean_bio_mask, genes, g2i, dec, sp, args
                    )
                    if (ref_sc["reward"] - worst["reward"]) >= args.min_reward_gap:
                        best = {"text": ref_resp, "is_constrained": True, "source": "gof_sign_anchor", **ref_sc}
                        pair_src = "gof_sign_anchor"

            gap = float(best["reward"] - worst["reward"])
            if gap >= args.min_reward_gap and best["text"].strip() != worst["text"].strip():
                pairs.append({
                    "example_id": eid,
                    "cohort_id": str(rec.get("cohort_id", "unk")),
                    "task_bucket_v3": bkt,
                    "prompt": prompt,
                    "chosen": best["text"],
                    "rejected": worst["text"],
                    "chosen_reward": round(best["reward"], 4),
                    "rejected_reward": round(worst["reward"], 4),
                    "reward_gap": round(gap, 4),
                    "chosen_bio_spearman": round(best["bio_spearman"], 4),
                    "rejected_bio_spearman": round(worst["bio_spearman"], 4),
                    "chosen_is_constrained": bool(best["is_constrained"]),
                    "pair_source": pair_src,
                })
                pair_sources[pair_src] = pair_sources.get(pair_src, 0) + 1

            if (idx_p + 1) % 25 == 0 or (idx_p + 1) == len(train_prompts):
                print(
                    f"[P3b-DPO-v3] Phase-1 rollouts: {idx_p + 1}/{len(train_prompts)} -> "
                    f"{len(pairs)} pairs ({pair_sources}) in {time.perf_counter() - t_gen:.1f}s"
                )

        tmp_pairs = pairs_path.with_suffix(".tmp.jsonl")
        with open(tmp_pairs, "w", encoding="utf-8") as fh:
            for pr in pairs:
                fh.write(json.dumps(pr, ensure_ascii=False) + "\n")
        os.replace(tmp_pairs, pairs_path)
        print(f"[P3b-DPO-v3] Saved {len(pairs)} preference pairs -> {pairs_path}")

    if len(pairs) < 8:
        raise RuntimeError(f"Insufficient preference pairs ({len(pairs)} < 8); check reward gap or rollouts.")

    # Phase 2: Precompute frozen ref_sft logps (no grad, use_cache=False inside shared KV context)
    disable_kv_cache_for_training(model)
    model.eval()
    model.set_adapter("ref_sft")
    t_ref = time.perf_counter()
    with torch.no_grad():
        for pr in pairs:
            c_ids, c_m, c_l = _sequence_tensors_from_pair(tokenizer, pr["prompt"], pr["chosen"], args.max_seq_len, args.min_target_tokens, device)
            r_ids, r_m, r_l = _sequence_tensors_from_pair(tokenizer, pr["prompt"], pr["rejected"], args.max_seq_len, args.min_target_tokens, device)
            c_sum, c_mean, _ = compute_response_token_logps(model, c_ids, c_m, c_l, chunk_size=args.ce_chunk_size, use_cache=False)
            r_sum, r_mean, _ = compute_response_token_logps(model, r_ids, r_m, r_l, chunk_size=args.ce_chunk_size, use_cache=False)
            pr["ref_c_lp"] = float((c_mean if args.dpo_length_norm else c_sum).item())
            pr["ref_r_lp"] = float((r_mean if args.dpo_length_norm else r_sum).item())
    print(f"[P3b-DPO-v3] Precomputed ref_sft logps for {len(pairs)} pairs in {time.perf_counter() - t_ref:.1f}s")

    # Step 0 pre-DPO validation (with ref/SFT weights)
    model.set_adapter("default")
    step0_eval = evaluate_v3_dpo(
        model, tokenizer, val_prompts, vector_store, genes, g2i, clean_bio_mask,
        decoders, shrinkage_map, logits_proc, eos_ids, args, device
    )
    print(f"[P3b-DPO-v3] Step 0 (Stage-B SFT) val: {json.dumps(step0_eval)}")

    # Enable selective 40/42 GC for Phase 3 DPO training
    unckpt = enable_gemma4_selective_gradient_checkpointing(model)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    print(f"[P3b-DPO-v3] Selective 40/42 GC enabled (un-checkpointed KV producers={unckpt})")

    trainable_params = [p for n, p in model.named_parameters() if p.requires_grad and ".ref_sft." not in n]
    total_opt_steps = max(1, (len(pairs) * args.dpo_epochs + args.grad_accum_steps - 1) // args.grad_accum_steps)
    warmup_steps = max(1, int(round(total_opt_steps * args.warmup_ratio)))
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, fused=torch.cuda.is_available())
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    best_con_rew = step0_eval["constrained"]["mean_reward"]
    best_con_macro = step0_eval["constrained"]["macro_5bucket_bio_spearman"]
    for sub in ("best_val_reward", "best_val_spearman"):
        model.save_pretrained(str(out_dir / sub), selected_adapters=["default"])

    history: list[dict[str, Any]] = [{"step": 0, **step0_eval}]
    rng_tr = random.Random(args.seed + 29)
    opt_step = 0
    accum_n = 0
    accum_loss = 0.0
    accum_margin = 0.0
    nan_count = 0
    optimizer.zero_grad(set_to_none=True)

    for ep in range(args.dpo_epochs):
        order = list(range(len(pairs)))
        rng_tr.shuffle(order)
        model.train()
        model.set_adapter("default")

        for idx in order:
            pr = pairs[idx]
            c_ids, c_m, c_l = _sequence_tensors_from_pair(tokenizer, pr["prompt"], pr["chosen"], args.max_seq_len, args.min_target_tokens, device)
            r_ids, r_m, r_l = _sequence_tensors_from_pair(tokenizer, pr["prompt"], pr["rejected"], args.max_seq_len, args.min_target_tokens, device)

            # Isolated chain-rule decomposed DPO backward (prevents dual-graph VRAM doubling & shared-KV overwrite!)
            # Pass A (no_grad scalar coefficient): compute exact policy logps to get exact dL/d(lp_c) and dL/d(lp_r)
            with torch.no_grad():
                c_sum_ng, c_mean_ng, _ = compute_response_token_logps(model, c_ids, c_m, c_l, chunk_size=args.ce_chunk_size, use_cache=False)
                r_sum_ng, r_mean_ng, _ = compute_response_token_logps(model, r_ids, r_m, r_l, chunk_size=args.ce_chunk_size, use_cache=False)
                lp_c_val = float((c_mean_ng if args.dpo_length_norm else c_sum_ng).item())
                lp_r_val = float((r_mean_ng if args.dpo_length_norm else r_sum_ng).item())
                margin_val = args.beta * ((lp_c_val - pr["ref_c_lp"]) - (lp_r_val - pr["ref_r_lp"]))
                # L_dpo = -log(sigmoid(margin)) -> dL/d(margin) = -(1 - sigmoid(margin)) = -sigmoid(-margin)
                sig_neg = 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, margin_val))))
                # Exact numerically stable softplus(-margin) = -log(sigmoid(margin))
                dpo_nll = math.log1p(math.exp(-margin_val)) if margin_val >= 0.0 else (-margin_val + math.log1p(math.exp(margin_val)))
                loss_val = dpo_nll - args.sft_anchor_weight * lp_c_val
                coeff_c = (-(args.beta * sig_neg) - args.sft_anchor_weight) / float(args.grad_accum_steps)
                coeff_r = (+(args.beta * sig_neg)) / float(args.grad_accum_steps)

            if not (math.isfinite(loss_val) and math.isfinite(coeff_c) and math.isfinite(coeff_r)):
                nan_count += 1
                raise RuntimeError(f"Non-finite DPO scalar at opt_step={opt_step}")

            # Pass B1: Chosen isolated forward+backward inside its own gemma4_shared_kv_context
            with gemma4_shared_kv_context(model):
                c_sum, c_mean, _ = compute_response_token_logps(model, c_ids, c_m, c_l, chunk_size=args.ce_chunk_size, use_cache=False)
                lp_c = c_mean if args.dpo_length_norm else c_sum
                (lp_c.squeeze() * coeff_c).backward()

            # Pass B2: Rejected isolated forward+backward inside its own gemma4_shared_kv_context
            with gemma4_shared_kv_context(model):
                r_sum, r_mean, _ = compute_response_token_logps(model, r_ids, r_m, r_l, chunk_size=args.ce_chunk_size, use_cache=False)
                lp_r = r_mean if args.dpo_length_norm else r_sum
                (lp_r.squeeze() * coeff_r).backward()

            accum_loss += loss_val
            accum_margin += margin_val
            accum_n += 1

            if accum_n >= args.grad_accum_steps or (idx == order[-1] and ep == args.dpo_epochs - 1):
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                mean_l = accum_loss / max(1, accum_n)
                mean_m = accum_margin / max(1, accum_n)
                accum_loss = accum_margin = 0.0
                accum_n = 0

                if opt_step % 5 == 0 or opt_step == 1 or opt_step == total_opt_steps:
                    vram = get_vram_stats_gb(device)
                    print(
                        f"[P3b-DPO-v3] ep={ep+1} step={opt_step:3d}/{total_opt_steps} | loss={mean_l:.4f} | "
                        f"margin={mean_m:+.4f} | gnorm={gnorm:.3f} | peak_vram={vram['max_allocated_gb']:.2f} GiB"
                    )

                if opt_step % args.eval_every == 0 or opt_step == total_opt_steps:
                    ev = evaluate_v3_dpo(
                        model, tokenizer, val_prompts, vector_store, genes, g2i, clean_bio_mask,
                        decoders, shrinkage_map, logits_proc, eos_ids, args, device
                    )
                    ev["step"] = opt_step
                    ev["train_loss"] = round(mean_l, 5)
                    ev["train_margin"] = round(mean_m, 4)
                    history.append(ev)
                    print(f"[P3b-DPO-v3] EVAL step={opt_step}: {json.dumps(ev)}")
                    if ev["constrained"]["mean_reward"] > best_con_rew:
                        best_con_rew = ev["constrained"]["mean_reward"]
                        model.save_pretrained(str(out_dir / "best_val_reward"), selected_adapters=["default"])
                    if ev["constrained"]["macro_5bucket_bio_spearman"] > best_con_macro:
                        best_con_macro = ev["constrained"]["macro_5bucket_bio_spearman"]
                        model.save_pretrained(str(out_dir / "best_val_spearman"), selected_adapters=["default"])
                    model.train()
                    model.set_adapter("default")

    model.save_pretrained(str(out_dir / "last"), selected_adapters=["default"])
    summary = {
        "schema_version": "3.1.0",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_pairs": len(pairs),
        "opt_steps_completed": opt_step,
        "nan_count": nan_count,
        "vram_stats_gb": get_vram_stats_gb(device),
        "lora_audit": lora_audit,
        "best_val_constrained_reward": best_con_rew,
        "best_val_constrained_macro_5bucket_bio_spearman": best_con_macro,
        "history": history,
    }
    (out_dir / "dpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[P3b-DPO-v3] COMPLETE ({summary['elapsed_s']}s, peak_vram={summary['vram_stats_gb']['max_allocated_gb']:.2f} GiB) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
