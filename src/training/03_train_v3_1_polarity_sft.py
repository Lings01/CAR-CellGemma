#!/usr/bin/env python3
"""CAR-CellGemma v3 Stage B / P3a: 5-Bucket Polarity-Balanced Discrete LoRA-SFT.

Fixes v2 Stage B's Gain-of-Function & CAR-Construct polarity inversion (`GSE190604`,
`GSE263256`, `GSE259352`, `GSE262686`) while preserving all live-verified RTX A6000
Gemma 4 E4B training primitives:
  1. Explicit 5-Bucket Polarity-Balanced Sampling (`domain_weight_v3`):
       - `clinical_car`  : 30%
       - `crispr_lof`    : 25% (KO / CRISPRi / tumor sensitization)
       - `crispr_gof`    : 18% (CRISPRa / KI / OE: GSE190604, GSE232822, GSE263156, GSE263256, YBX1_OE)
       - `car_construct` : 15% (GSE259352, GSE262686, construct screens)
       - `cytokine_drug` : 12%
     Combined with exact 12% Base-CellGemma self-distilled replay (`--replay-cache` supports
     instant reuse of verified v2 self-distilled replay JSONL or atomic fresh distillation).
  2. Stratified 5-Bucket Generative Validation (`--eval-gen-samples 30`, 6/bucket):
     Uses batched left-padded `bs=4` greedy `UniqueGeneLogitsProcessor` (`max_new_tokens=576`),
     tracking per-bucket `bio_rho`, `top20_bio_dir`, `delta_rmse`, and `hm_cos` across all 5
     buckets (explicitly verifying positive GOF & construct polarity!).
  3. Balanced Macro-Bucket Composite Checkpointing:
     Checkpoints `best_val_loss/`, `best_val_spearman/`, `best_val_composite/` (macro-bucket
     balanced across all 5 buckets + overall clean-bio Spearman + hallmark cos), and `last/`.
  4. Optional `--use-v3-context` (`prompt_v3_context`) & optional `--shrinkage-json` (P1b).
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
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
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
    compute_response_only_ce_loss,
    decode_generation_tokens,
    disable_kv_cache_for_training,
    discover_safe_gemma4_lora_targets,
    enable_gemma4_selective_gradient_checkpointing,
    encode_prompt_batch_for_generation,
    extract_prompt_and_target,
    gemma4_shared_kv_context,
    get_eot_token_id,
    get_vram_stats_gb,
    hallmark_module_alignment,
    load_domain_decoders,
    load_gene_vocab,
    load_jsonl,
    load_shrinkage_calibration,
    parse_residual_tokens,
    reconstruct_expression_from_text_v3,
    reset_cuda_peak_stats,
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
TARGET_BUCKET_PRIORS_V3: dict[str, float] = {
    "clinical_car": 0.30,
    "crispr_lof": 0.25,
    "crispr_gof": 0.18,
    "car_construct": 0.15,
    "cytokine_drug": 0.12,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CAR-CellGemma v3.1 Stage B (P3a): 5-Bucket Polarity-Balanced LoRA-SFT")
    p.add_argument("--project-root", type=str, default="./workspace/v3_1")
    p.add_argument("--train-jsonl", type=str, default=None)
    p.add_argument("--val-jsonl", type=str, default=None)
    p.add_argument("--vectors-dir", type=str, default=None)
    p.add_argument("--gene-vocab-json", type=str, default="./workspace/v3_1/data/processed/gene_vocab.json")
    p.add_argument("--decoders-dir", type=str, default="./workspace/v3_1/checkpoints/stage_a1_decoders_v3_1/decoders")
    p.add_argument("--shrinkage-json", type=str, default=None, help="Optional P1b shrinkage_calibration.json for calibrated val metrics")
    p.add_argument("--use-v3-context", action="store_true", help="Use prompt_v3_context when available")
    # Replay distillation controls
    p.add_argument("--replay-prompt-bank", type=str, default=None)
    p.add_argument("--replay-cache", type=str, default=None, help="Path to read/write self_distilled_replay.jsonl")
    p.add_argument("--reuse-replay-cache", action="store_true", help="Reuse existing --replay-cache if present")
    p.add_argument("--target-replay-ratio", type=float, default=0.12)
    p.add_argument("--max-replay-prompts", type=int, default=128)
    p.add_argument("--replay-max-prompt-tokens", type=int, default=3000)
    p.add_argument("--replay-max-new-tokens", type=int, default=576)
    p.add_argument("--replay-min-unique-genes", type=int, default=8)
    p.add_argument("--gen-batch-size", type=int, default=4)
    # Sampling controls
    p.add_argument("--sampling-temperature", type=float, default=0.6)
    p.add_argument("--recompute-domain-weights", action="store_true", help="Ignore domain_weight_v3 and recompute 5-bucket weights")
    # Model & LoRA
    p.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--attn-impl", type=str, default="sdpa", choices=["sdpa", "eager", "flash_attention_2"])
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--exclude-mlp", action="store_true")
    p.add_argument("--max-seq-len", type=int, default=3584)
    p.add_argument("--min-target-tokens", type=int, default=584)
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--grad-accum-steps", type=int, default=16)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--samples-per-epoch", type=int, default=0, help="0 => micro_batch * grad_accum * max_steps if max_steps>0 else len(train)")
    p.add_argument("--ce-chunk-size", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-val-loss-max", type=int, default=200)
    p.add_argument("--eval-gen-samples", type=int, default=40, help="Stratified across 5 buckets (8/bucket)")
    p.add_argument("--eval-max-new-tokens", type=int, default=576)
    p.add_argument("--eval-max-prompt-tokens", type=int, default=3000)
    p.add_argument("--log-every", type=int, default=10)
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


class SFTDatasetV3(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any,
        max_seq_len: int,
        min_target_tokens: int,
        use_v3_context: bool = False,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.min_target_tokens = int(min_target_tokens)
        self.use_v3_context = bool(use_v3_context)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        prompt, target = extract_prompt_and_target(rec, use_v3_context=self.use_v3_context)
        tok = tokenize_sft_pair(
            self.tokenizer,
            prompt,
            target,
            max_seq_len=self.max_seq_len,
            min_target_tokens=self.min_target_tokens,
        )
        tok["bucket"] = classify_task_bucket_v3(rec)
        tok["is_replay"] = bool(rec.get("is_replay", False))
        return tok


def make_collate_fn(pad_token_id: int):
    def _collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(x["input_ids"]) for x in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            n = len(item["input_ids"])
            input_ids[i, :n] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :n] = torch.tensor(item["attention_mask"], dtype=torch.long)
            labels[i, :n] = torch.tensor(item["labels"], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "buckets": [x["bucket"] for x in batch],
            "n_replay": sum(1 for x in batch if x["is_replay"]),
        }

    return _collate


def build_five_bucket_sampling_weights(
    domain_records: list[dict[str, Any]],
    replay_records: list[dict[str, Any]],
    target_replay_ratio: float,
    temperature: float,
    recompute: bool,
) -> tuple[list[float], dict[str, Any]]:
    """Builds exact 5-bucket polarity-balanced + replay sampling weights."""
    n_dom = len(domain_records)
    has_v3_w = (not recompute) and all(
        ("domain_weight_v3" in r) and float(r["domain_weight_v3"]) > 0.0 for r in domain_records
    )

    if has_v3_w:
        raw_dom_w = np.asarray([float(r["domain_weight_v3"]) for r in domain_records], dtype=np.float64)
        w_source = "corpus_domain_weight_v3"
    else:
        # Compute exact 5-bucket prior x within-bucket cohort temperature smoothing
        w_source = f"computed_5bucket_T{temperature}"
        by_bucket_cohort: dict[str, dict[str, list[int]]] = {}
        for i, r in enumerate(domain_records):
            b = classify_task_bucket_v3(r)
            c = str(r.get("cohort_id", "unk"))
            by_bucket_cohort.setdefault(b, {}).setdefault(c, []).append(i)
        present_buckets = [b for b in BUCKET_ORDER_V3 if b in by_bucket_cohort]
        other_buckets = [b for b in by_bucket_cohort if b not in TARGET_BUCKET_PRIORS_V3]
        total_prior = sum(TARGET_BUCKET_PRIORS_V3.get(b, 0.05) for b in present_buckets + other_buckets)
        raw_dom_w = np.zeros((n_dom,), dtype=np.float64)
        for b, coh_map in by_bucket_cohort.items():
            b_mass = TARGET_BUCKET_PRIORS_V3.get(b, 0.05) / max(1e-12, total_prior)
            coh_masses = {c: float(len(idxs)) ** float(temperature) for c, idxs in coh_map.items()}
            z_coh = sum(coh_masses.values())
            for c, idxs in coh_map.items():
                per_row = (b_mass * (coh_masses[c] / max(1e-12, z_coh))) / float(len(idxs))
                for idx in idxs:
                    raw_dom_w[idx] = per_row

    dom_probs = raw_dom_w / np.sum(raw_dom_w)
    eff_replay = float(target_replay_ratio) if (len(replay_records) > 0 and target_replay_ratio > 0.0) else 0.0
    dom_mass = 1.0 - eff_replay

    weights: list[float] = [float(p * dom_mass) for p in dom_probs]
    if eff_replay > 0.0:
        w_rep = eff_replay / float(len(replay_records))
        weights.extend([w_rep] * len(replay_records))

    # Audit expected mass per bucket
    expected_bucket_mass: dict[str, float] = {}
    for w, r in zip(weights[:n_dom], domain_records):
        b = classify_task_bucket_v3(r)
        expected_bucket_mass[b] = expected_bucket_mass.get(b, 0.0) + w
    if eff_replay > 0.0:
        expected_bucket_mass["replay_general"] = eff_replay

    return weights, {
        "weight_source": w_source,
        "n_domain": n_dom,
        "n_replay_unique": len(replay_records),
        "target_replay_ratio": eff_replay,
        "expected_bucket_mass": {k: round(v, 4) for k, v in sorted(expected_bucket_mass.items())},
    }


@torch.no_grad()
def generate_or_load_self_distilled_replay(
    model: torch.nn.Module,
    tokenizer: Any,
    replay_bank_path: Path,
    replay_cache_path: Path,
    reuse_cache: bool,
    valid_genes: list[str],
    gene_set: set[str],
    max_prompts: int,
    max_prompt_tokens: int,
    max_new_tokens: int,
    min_unique_genes: int,
    gen_batch_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Loads verified cached Base-CellGemma replay OR distills fresh completions atomically."""
    if reuse_cache and replay_cache_path.is_file():
        cached = load_jsonl(replay_cache_path)
        valid_cached = []
        for r in cached:
            _, target = extract_prompt_and_target(r, use_v3_context=False)
            _, _, st = parse_residual_tokens(target, valid_genes=gene_set)
            if int(st["n_unique_valid"]) >= min_unique_genes and st["duplicate_frac"] < 0.01:
                r["is_replay"] = True
                r["task_bucket_v3"] = "replay"
                valid_cached.append(r)
        if valid_cached:
            print(f"[Replay] Reused {len(valid_cached)} verified Base-CellGemma replay records from {replay_cache_path}")
            return valid_cached

    if not replay_bank_path.is_file():
        print(f"[Replay] Warning: replay prompt bank not found at {replay_bank_path}; continuing with 0 replay.")
        return []

    bank = load_jsonl(replay_bank_path)
    rng = random.Random(seed)
    by_coh: dict[str, list[dict[str, Any]]] = {}
    for r in bank:
        by_coh.setdefault(str(r.get("cohort_id", "unk")), []).append(r)
    for lst in by_coh.values():
        rng.shuffle(lst)
    selected: list[dict[str, Any]] = []
    cohs = sorted(by_coh.keys())
    while len(selected) < min(max_prompts, len(bank)):
        progressed = False
        for c in cohs:
            if by_coh[c] and len(selected) < max_prompts:
                selected.append(by_coh[c].pop())
                progressed = True
        if not progressed:
            break

    device = next(model.parameters()).device
    eot_id = get_eot_token_id(tokenizer)
    eos_ids = list(dict.fromkeys([eot_id] + ([int(tokenizer.eos_token_id)] if tokenizer.eos_token_id is not None else [])))
    lp = UniqueGeneLogitsProcessor(tokenizer=tokenizer, valid_genes=valid_genes, prompt_len=0, min_genes=min_unique_genes, device=device)

    model.eval()
    distilled: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for start in range(0, len(selected), gen_batch_size):
        chunk = selected[start : start + gen_batch_size]
        prompts = [extract_prompt_and_target(r, use_v3_context=False)[0] for r in chunk]
        enc = encode_prompt_batch_for_generation(tokenizer, prompts, max_prompt_tokens=max_prompt_tokens, device=device)
        prompt_len = int(enc["input_ids"].shape[1])
        lp.reset(prompt_len=prompt_len)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=eos_ids,
            pad_token_id=int(tokenizer.pad_token_id),
            logits_processor=LogitsProcessorList([lp]),
        )
        for i, rec in enumerate(chunk):
            txt = decode_generation_tokens(
                tokenizer, gen[i, prompt_len:], max_new_tokens=max_new_tokens, eos_ids=eos_ids, valid_genes=gene_set, constrained=True
            )
            _, _, st = parse_residual_tokens(txt, valid_genes=gene_set)
            if int(st["n_unique_valid"]) >= min_unique_genes:
                out_r = dict(rec)
                out_r["response"] = txt
                out_r["is_replay"] = True
                out_r["task_bucket_v3"] = "replay"
                out_r["distill_stats"] = st
                distilled.append(out_r)
        if (start + len(chunk)) % 32 == 0 or (start + len(chunk)) >= len(selected):
            print(f"[Replay] Distilled {len(distilled)}/{start + len(chunk)} prompts ({time.perf_counter() - t0:.1f}s)")

    replay_cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = replay_cache_path.with_suffix(".tmp.jsonl")
    with open(tmp_p, "w", encoding="utf-8") as fh:
        for r in distilled:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_p, replay_cache_path)
    print(f"[Replay] Saved {len(distilled)} distilled replay records -> {replay_cache_path}")
    return distilled


def select_stratified_5bucket_val(
    val_records: list[dict[str, Any]],
    vector_store: SplitVectorStore,
    n_total: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Selects a balanced 5-bucket validation subset (e.g., 6/bucket for n=30)."""
    rng = random.Random(seed)
    by_b: dict[str, list[dict[str, Any]]] = {b: [] for b in BUCKET_ORDER_V3}
    for r in val_records:
        if str(r.get("example_id", "")) not in vector_store:
            continue
        b = classify_task_bucket_v3(r)
        by_b.setdefault(b, []).append(r)
    for lst in by_b.values():
        rng.shuffle(lst)
    out: list[dict[str, Any]] = []
    order = [b for b in BUCKET_ORDER_V3 if by_b.get(b)]
    while len(out) < n_total:
        progressed = False
        for b in order:
            if by_b[b] and len(out) < n_total:
                out.append(by_b[b].pop())
                progressed = True
        if not progressed:
            break
    return out


@torch.no_grad()
def evaluate_v3_sft(
    model: torch.nn.Module,
    tokenizer: Any,
    val_loss_loader: DataLoader,
    val_gen_records: list[dict[str, Any]],
    vector_store: SplitVectorStore,
    genes: list[str],
    g2i: dict[str, int],
    clean_bio_mask: np.ndarray,
    decoders: dict[str, tuple[Any, dict[str, float]]],
    shrinkage_map: dict[str, dict[str, Any]],
    logits_proc: UniqueGeneLogitsProcessor,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    # 1. Val NLL
    nll_sum = 0.0
    tok_sum = 0
    for batch in val_loss_loader:
        loss, n_tok = compute_response_only_ce_loss(
            model,
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["labels"].to(device),
            chunk_size=args.ce_chunk_size,
            use_cache=False,
        )
        nll_sum += float(loss.item()) * n_tok
        tok_sum += n_tok
    val_loss = nll_sum / max(1, tok_sum)

    # 2. Stratified 5-bucket generative validation
    eot_id = get_eot_token_id(tokenizer)
    eos_ids = list(dict.fromkeys([eot_id] + ([int(tokenizer.eos_token_id)] if tokenizer.eos_token_id is not None else [])))
    gene_set = set(genes)

    all_bio_rhos, all_top20, all_hm_cos, all_rmse, all_dups, all_uniq = [], [], [], [], [], []
    per_bucket_bio: dict[str, list[float]] = {b: [] for b in BUCKET_ORDER_V3}
    per_bucket_top20: dict[str, list[float]] = {b: [] for b in BUCKET_ORDER_V3}

    for start in range(0, len(val_gen_records), args.gen_batch_size):
        chunk = val_gen_records[start : start + args.gen_batch_size]
        prompts = [extract_prompt_and_target(r, use_v3_context=args.use_v3_context)[0] for r in chunk]
        enc = encode_prompt_batch_for_generation(tokenizer, prompts, max_prompt_tokens=args.eval_max_prompt_tokens, device=device)
        prompt_len = int(enc["input_ids"].shape[1])
        logits_proc.reset(prompt_len=prompt_len)
        gen = model.generate(
            **enc,
            max_new_tokens=args.eval_max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=eos_ids,
            pad_token_id=int(tokenizer.pad_token_id),
            logits_processor=LogitsProcessorList([logits_proc]),
        )
        for i, rec in enumerate(chunk):
            txt = decode_generation_tokens(
                tokenizer, gen[i, prompt_len:], max_new_tokens=args.eval_max_new_tokens,
                eos_ids=eos_ids, valid_genes=gene_set, constrained=True
            )
            ctrl, base, tgt, mask = vector_store.get(str(rec["example_id"]))
            dec, dom_name = _resolve_decoder(decoders, rec)
            sp = shrinkage_map.get(dom_name) or shrinkage_map.get("global")
            _, pred_lfc, pred_res, _, _, pst = reconstruct_expression_from_text_v3(
                txt, genes, ctrl, base, dec, gene_to_idx=g2i, shrinkage_params=sp, device="cpu"
            )
            true_res = tgt - base
            true_lfc = tgt - ctrl
            bio_m = mask & clean_bio_mask
            if not bio_m.any():
                bio_m = mask
            tr_rb, pr_rb = true_res[bio_m], pred_res[bio_m]
            top_idx = np.argsort(np.abs(tr_rb))[::-1][: min(512, len(tr_rb))]
            brho = safe_spearman(tr_rb[top_idx], pr_rb[top_idx])
            t20 = topk_deg_direction_concordance(tr_rb, pr_rb, k=20)
            hm = hallmark_module_alignment(true_lfc, pred_lfc, g2i)["module_cosine"]
            rmse = float(np.sqrt(np.mean(np.square(true_lfc[mask] - pred_lfc[mask])))) if mask.any() else 0.0

            bkt = classify_task_bucket_v3(rec)
            all_bio_rhos.append(brho)
            all_top20.append(t20)
            all_hm_cos.append(hm)
            all_rmse.append(rmse)
            all_dups.append(pst["duplicate_frac"])
            all_uniq.append(pst["n_unique_valid"])
            per_bucket_bio.setdefault(bkt, []).append(brho)
            per_bucket_top20.setdefault(bkt, []).append(t20)

    mean_bio = float(np.mean(all_bio_rhos)) if all_bio_rhos else 0.0
    mean_top20 = float(np.mean(all_top20)) if all_top20 else 0.0
    mean_hm = float(np.mean(all_hm_cos)) if all_hm_cos else 0.0
    mean_rmse = float(np.mean(all_rmse)) if all_rmse else 0.0

    # Macro-bucket average across all present buckets (gives GOF & construct explicit selection weight!)
    bkt_means = {b: round(float(np.mean(v)), 4) for b, v in per_bucket_bio.items() if v}
    bkt_t20 = {b: round(float(np.mean(v)), 4) for b, v in per_bucket_top20.items() if v}
    macro_bucket_rho = float(np.mean(list(bkt_means.values()))) if bkt_means else mean_bio
    macro_bucket_t20 = float(np.mean(list(bkt_t20.values()))) if bkt_t20 else mean_top20
    # Composite favors balanced 5-bucket Spearman + direction + hallmark alignment while penalizing RMSE
    val_composite = 0.40 * macro_bucket_rho + 0.25 * macro_bucket_t20 + 0.20 * mean_hm + 0.15 * mean_bio - 0.10 * mean_rmse

    return {
        "val_loss": round(val_loss, 5),
        "val_deg512_bio_spearman": round(mean_bio, 4),
        "val_macro_5bucket_bio_spearman": round(macro_bucket_rho, 4),
        "val_top20_bio_dir": round(mean_top20, 4),
        "val_macro_5bucket_top20": round(macro_bucket_t20, 4),
        "val_hallmark_cos": round(mean_hm, 4),
        "val_delta_rmse": round(mean_rmse, 4),
        "val_duplicate_frac": round(float(np.mean(all_dups)) if all_dups else 0.0, 4),
        "val_n_unique_valid": round(float(np.mean(all_uniq)) if all_uniq else 0.0, 1),
        "val_composite": round(val_composite, 4),
        "per_bucket_bio_spearman": bkt_means,
        "per_bucket_top20_dir": bkt_t20,
    }


def main() -> int:
    t0 = time.perf_counter()
    args = parse_args()
    set_seed(args.seed)
    reset_cuda_peak_stats()
    out_dir = Path(args.output_dir)
    assert_rule0_safe_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    proj = Path(args.project_root)
    train_jsonl = Path(args.train_jsonl or (proj / "corpus" / "sft" / "train.jsonl"))
    val_jsonl = Path(args.val_jsonl or (proj / "corpus" / "sft" / "val.jsonl"))
    vectors_dir = Path(args.vectors_dir or (proj / "corpus" / "vectors"))
    replay_bank = Path(args.replay_prompt_bank or (proj / "corpus" / "sft" / "replay_prompt_bank.jsonl"))
    replay_cache = Path(args.replay_cache or (out_dir / "self_distilled_replay.jsonl"))

    train_records = load_jsonl(train_jsonl)
    val_records = load_jsonl(val_jsonl)
    audit_prompt_no_label_leakage(train_records)
    audit_prompt_no_label_leakage(val_records)

    genes, g2i, _, clean_bio_mask = load_gene_vocab(args.gene_vocab_json)
    vector_store = SplitVectorStore(vectors_dir, splits=["val"])
    if not Path(args.decoders_dir).is_dir():
        raise FileNotFoundError(f"CAR decoders directory not found: {args.decoders_dir}")
    decoders = load_domain_decoders(args.decoders_dir, device="cpu")
    if not decoders:
        raise FileNotFoundError(f"Loaded 0 domain decoders from: {args.decoders_dir}")
    shrinkage_map = load_shrinkage_calibration(args.shrinkage_json) if args.shrinkage_json else {}

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"[P3a-SFT-v3] Loading base {args.model_path} in bf16 (attn={args.attn_impl})...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16, attn_implementation=args.attn_impl,
        trust_remote_code=True, low_cpu_mem_usage=True,
    ).to(device)

    # Step 1: Load/Distill Base-CellGemma Replay BEFORE attaching LoRA
    replay_records: list[dict[str, Any]] = []
    if args.target_replay_ratio > 0.0:
        replay_records = generate_or_load_self_distilled_replay(
            model=base_model,
            tokenizer=tokenizer,
            replay_bank_path=replay_bank,
            replay_cache_path=replay_cache,
            reuse_cache=args.reuse_replay_cache,
            valid_genes=genes,
            gene_set=set(genes),
            max_prompts=args.max_replay_prompts,
            max_prompt_tokens=args.replay_max_prompt_tokens,
            max_new_tokens=args.replay_max_new_tokens,
            min_unique_genes=args.replay_min_unique_genes,
            gen_batch_size=args.gen_batch_size,
            seed=args.seed,
        )
        # Hard anti-leakage check: ensure 0 replay records overlap any v3.1 test split example_id or blind LOCO cohort
        test_eids: set[str] = set()
        loco_cohs: set[str] = set()
        for fn in ("test_unseen_perturbations.jsonl", "test_internal.jsonl", "test_loco_clinical.jsonl"):
            tp = proj / "corpus" / "sft" / fn
            if tp.is_file():
                for tr in load_jsonl(tp):
                    if tr.get("example_id"):
                        test_eids.add(str(tr["example_id"]))
                    if ("loco" in fn or bool(tr.get("is_blind_loco", False))) and tr.get("cohort_id"):
                        loco_cohs.add(str(tr["cohort_id"]))
        bad_rep_eids = [str(r.get("example_id")) for r in replay_records if str(r.get("example_id", "")) in test_eids]
        bad_rep_cohs = [str(r.get("cohort_id")) for r in replay_records if str(r.get("cohort_id", "")) in loco_cohs]
        if bad_rep_eids or bad_rep_cohs:
            raise RuntimeError(
                f"REPLAY LEAKAGE DETECTED: {len(bad_rep_eids)} test eids, {len(bad_rep_cohs)} blind LOCO cohorts!"
            )

    # Step 2: Safe Gemma 4 E4B LoRA attachment + selective 40/42 GC
    discovery = discover_safe_gemma4_lora_targets(base_model, args.model_path, include_mlp=(not args.exclude_mlp), run_forward_probe=True)
    disable_kv_cache_for_training(base_model)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=discovery["safe_target_modules"],
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    lora_audit = verify_peft_lora_attachment(model, discovery)
    unckpt = enable_gemma4_selective_gradient_checkpointing(model)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    print(f"[P3a-SFT-v3] LoRA attached: {lora_audit} | un-checkpointed KV producers={unckpt}")

    # Step 3: Build 5-Bucket + Replay WeightedRandomSampler
    all_train = train_records + replay_records
    weights, sampling_audit = build_five_bucket_sampling_weights(
        domain_records=train_records,
        replay_records=replay_records,
        target_replay_ratio=args.target_replay_ratio,
        temperature=args.sampling_temperature,
        recompute=args.recompute_domain_weights,
    )
    print(f"[P3a-SFT-v3] Sampling audit: {json.dumps(sampling_audit)}")

    n_samples_epoch = (
        args.samples_per_epoch if args.samples_per_epoch > 0
        else (args.max_steps * args.micro_batch_size * args.grad_accum_steps if args.max_steps > 0 else len(all_train))
    )
    train_ds = SFTDatasetV3(all_train, tokenizer, args.max_seq_len, args.min_target_tokens, use_v3_context=args.use_v3_context)
    collate_fn = make_collate_fn(int(tokenizer.pad_token_id))
    sampler = WeightedRandomSampler(weights=torch.as_tensor(weights, dtype=torch.double), num_samples=n_samples_epoch, replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.micro_batch_size, sampler=sampler, collate_fn=collate_fn, num_workers=0)

    rng_val = random.Random(args.seed + 7)
    val_loss_recs = list(val_records)
    rng_val.shuffle(val_loss_recs)
    val_loss_recs = val_loss_recs[: args.eval_val_loss_max]
    val_loss_loader = DataLoader(
        SFTDatasetV3(val_loss_recs, tokenizer, args.max_seq_len, args.min_target_tokens, use_v3_context=args.use_v3_context),
        batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0,
    )
    val_gen_recs = select_stratified_5bucket_val(val_records, vector_store, n_total=args.eval_gen_samples, seed=args.seed + 11)
    logits_proc = UniqueGeneLogitsProcessor(tokenizer=tokenizer, valid_genes=genes, prompt_len=0, min_genes=1, device=device)
    print(f"[P3a-SFT-v3] Val sets: n_loss={len(val_loss_recs)}, n_gen={len(val_gen_recs)} | Trie: {logits_proc.summary()}")

    # Optimizer & Cosine Scheduler
    total_opt_steps = args.max_steps if args.max_steps > 0 else max(1, (n_samples_epoch * args.epochs) // (args.micro_batch_size * args.grad_accum_steps))
    warmup_steps = max(1, int(round(total_opt_steps * args.warmup_ratio)))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, fused=torch.cuda.is_available())
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    # Step 0 pre-training baseline validation
    step0_eval = evaluate_v3_sft(
        model, tokenizer, val_loss_loader, val_gen_recs, vector_store, genes, g2i,
        clean_bio_mask, decoders, shrinkage_map, logits_proc, args, device
    )
    print(f"[P3a-SFT-v3] Step 0 baseline: {json.dumps(step0_eval)}")

    best_val_loss = step0_eval["val_loss"]
    best_val_spearman = step0_eval["val_macro_5bucket_bio_spearman"]
    best_val_composite = step0_eval["val_composite"]
    for sub in ("best_val_loss", "best_val_spearman", "best_val_composite"):
        model.save_pretrained(str(out_dir / sub))

    history: list[dict[str, Any]] = [{"step": 0, **step0_eval}]
    opt_step = 0
    accum_loss = 0.0
    accum_n = 0
    nan_count = 0
    bucket_seen: dict[str, int] = {}
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.epochs):
        if opt_step >= total_opt_steps:
            break
        model.train()
        for batch in train_loader:
            if opt_step >= total_opt_steps:
                break
            for b_name in batch["buckets"]:
                bucket_seen[b_name] = bucket_seen.get(b_name, 0) + 1
            with gemma4_shared_kv_context(model):
                loss, _ = compute_response_only_ce_loss(
                    model,
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    batch["labels"].to(device),
                    chunk_size=args.ce_chunk_size,
                    use_cache=False,
                )
                if not torch.isfinite(loss):
                    nan_count += 1
                    raise RuntimeError(f"Non-finite SFT loss at opt_step={opt_step}")
                (loss / float(args.grad_accum_steps)).backward()
            accum_loss += float(loss.item())
            accum_n += 1

            if accum_n >= args.grad_accum_steps:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                mean_tr_loss = accum_loss / float(accum_n)
                accum_loss = 0.0
                accum_n = 0

                if opt_step % args.log_every == 0 or opt_step == 1:
                    vram = get_vram_stats_gb(device)
                    print(
                        f"[P3a-SFT-v3] step={opt_step:4d}/{total_opt_steps} | loss={mean_tr_loss:.4f} | "
                        f"gnorm={grad_norm:.3f} | lr={scheduler.get_last_lr()[0]:.2e} | peak_vram={vram['max_allocated_gb']:.2f} GiB"
                    )

                if opt_step % args.eval_every == 0 or opt_step == total_opt_steps:
                    ev = evaluate_v3_sft(
                        model, tokenizer, val_loss_loader, val_gen_recs, vector_store, genes, g2i,
                        clean_bio_mask, decoders, shrinkage_map, logits_proc, args, device
                    )
                    ev["step"] = opt_step
                    ev["train_loss"] = round(mean_tr_loss, 5)
                    history.append(ev)
                    print(f"[P3a-SFT-v3] EVAL step={opt_step}: {json.dumps(ev)}")
                    if ev["val_loss"] < best_val_loss:
                        best_val_loss = ev["val_loss"]
                        model.save_pretrained(str(out_dir / "best_val_loss"))
                    if ev["val_macro_5bucket_bio_spearman"] > best_val_spearman:
                        best_val_spearman = ev["val_macro_5bucket_bio_spearman"]
                        model.save_pretrained(str(out_dir / "best_val_spearman"))
                    if ev["val_composite"] > best_val_composite:
                        best_val_composite = ev["val_composite"]
                        model.save_pretrained(str(out_dir / "best_val_composite"))
                    model.train()

    model.save_pretrained(str(out_dir / "last"))
    summary = {
        "schema_version": "3.1.0",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "opt_steps_completed": opt_step,
        "nan_count": nan_count,
        "vram_stats_gb": get_vram_stats_gb(device),
        "lora_audit": lora_audit,
        "sampling_audit": sampling_audit,
        "observed_bucket_counts": bucket_seen,
        "best_val_loss": best_val_loss,
        "best_val_macro_5bucket_bio_spearman": best_val_spearman,
        "best_val_composite": best_val_composite,
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[P3a-SFT-v3] COMPLETE ({summary['elapsed_s']}s, peak_vram={summary['vram_stats_gb']['max_allocated_gb']:.2f} GiB) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
