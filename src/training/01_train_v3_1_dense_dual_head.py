#!/usr/bin/env python3
"""Stage P1a (v3): Dual-Head Hybrid CAR-CellGemma v3-Dense Continuous Residual Predictor.

Engineered directly from V2_FINAL_AUDIT.md to surpass Classical_Ridge_Residual across all 3
perturbation/longitudinal axes in 1 forward pass (~50 ms/sample, <24 GiB VRAM on 1x RTX A6000):
  - Architecture: google/cellgemma-e4b (+ 258 safe LoRA modules, _MiniSharedKV + 40/42 selective GC)
    encodes the full CellGemma biological prompt (gene KG / CAR construct / clinical transition / Source /
    Mean Global) in 1 forward pass -> masked last+attention pooling -> FiLM fusion with continuous
    (x_ctrl, x_base - x_ctrl) -> Low-Rank 20,273-gene residual head + context-gated diagonal ctrl skip.
  - Supports TWO clean ablations:
      1. --arch-mode pure_neural   : pure neural Gemma-4 + continuous expression residual predictor.
      2. --arch-mode skip_anchored : RidgeSkip(x_ctrl, meta) + tanh(gate) * MLP(h_prompt, x_ctrl, x_base)
         with ZERO-INIT gate (starts mathematically at Ridge's floor at step 0!) and STRICT GROUPED
         K-FOLD OOF RidgeSkip inside train (grouped by patient_id for clinical and (cohort_id, pert)
         for perturb -> zero leakage & authentic out-of-sample error signal for the neural branch!).
  - Composite Differentiable Biological Loss (strictly on measured & clean_bio_mask for clinical,
    measured for perturb):
      Masked Huber + Top-512 Weighted Huber + Top-512 eps-safe Pearson + Differentiable Pairwise
      Ranking Loss (Spearman surrogate) + Top-50 Sign-Margin Loss + 6-Module CAR Hallmark Loss.
  - 5-Bucket Polarity-Balanced Sampling (clinical_car, crispr_lof, crispr_gof, car_construct,
    cytokine_drug) honoring domain_weight_v3 (or computed 30/25/18/15/12% bucket balance).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import safetensors.torch
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from car_cellgemma_utils_v3_1 import (  # noqa: E402
    CAR_HALLMARK_MODULES,
    DEFAULT_MODEL_PATH,
    GroupedRidgeSkipModel,
    SplitVectorStore,
    V3DenseResidualHead,
    assert_rule0_safe_output_dir,
    audit_prompt_no_label_leakage,
    classify_task_bucket_v3,
    clear_cuda_cache,
    disable_kv_cache_for_training,
    discover_safe_gemma4_lora_targets,
    enable_gemma4_selective_gradient_checkpointing,
    encode_prompt_ids,
    extract_prompt_and_target,
    gemma4_shared_kv_context,
    get_decoder_backbone,
    get_text_config,
    get_vram_stats_gb,
    hallmark_module_alignment,
    load_gene_vocab,
    load_jsonl,
    reset_cuda_peak_stats,
    safe_pearson,
    safe_spearman,
    set_seed,
    topk_deg_direction_concordance,
    verify_peft_lora_attachment,
)

FORBIDDEN_TRAIN_SPLITS = {
    "test_loco", "test_loco_clinical", "test_internal",
    "test_unseen_perturbations", "test",
}

DEFAULT_BUCKET_SHARES: dict[str, float] = {
    "clinical_car": 0.30,
    "crispr_lof": 0.25,
    "crispr_gof": 0.18,
    "car_construct": 0.15,
    "cytokine_drug": 0.12,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage P1a (v3.1): Train 102-Cohort Dual-Head CAR-CellGemma v3.1-Dense.")
    p.add_argument("--project-root", type=str, default="./workspace/v3_1", help="v3.1 project root")
    p.add_argument("--train-jsonl", type=str, default=None, help="Override corpus/sft/train.jsonl")
    p.add_argument("--val-jsonl", type=str, default=None, help="Override corpus/sft/val.jsonl")
    p.add_argument("--vectors-dir", type=str, default=None, help="Override corpus/vectors/")
    p.add_argument("--gene-vocab-json", type=str, default=None, help="Override data/processed/gene_vocab.json")
    p.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)
    p.add_argument("--init-lora-adapter", type=str, default=None, help="Optional LoRA warm-start (default None for strict 0% cross-version bleed!)")
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--arch-mode", type=str, default="pure_neural", choices=["pure_neural", "skip_anchored"])
    p.add_argument("--use-v3-context", action="store_true", help="Use prompt_v3_context (costim_domain + compartment_type) when present")
    p.add_argument("--attn-impl", type=str, default="sdpa", choices=["sdpa", "eager", "flash_attention_2"])
    # Architecture hyperparameters
    p.add_argument("--latent-dim", type=int, default=512)
    p.add_argument("--expr-dim", type=int, default=384)
    p.add_argument("--head-dropout", type=float, default=0.15)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    # Grouped OOF RidgeSkip settings
    p.add_argument("--ridge-hvg-k", type=int, default=512)
    p.add_argument("--ridge-alpha", type=float, default=100.0)
    p.add_argument("--ridge-oof-folds", type=int, default=5)
    # Optimization & sequence budgets (calibrated for 102-cohort corpus on 1x RTX A6000: ~24-26 GiB VRAM, ~10-11h)
    p.add_argument("--max-prompt-tokens", type=int, default=2560)
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=1000, help="Optimizer steps (~10-11 h on 1x RTX A6000 at bs=2, accum=8)")
    p.add_argument("--freeze-backbone-steps", type=int, default=50, help="Head-only warmup steps before unfreezing LoRA")
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--lora-lr", type=float, default=6e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    # Loss weights
    p.add_argument("--w-huber", type=float, default=1.0)
    p.add_argument("--w-top-huber", type=float, default=1.5)
    p.add_argument("--w-pearson", type=float, default=0.50)
    p.add_argument("--w-rank", type=float, default=0.35)
    p.add_argument("--w-sign", type=float, default=0.20)
    p.add_argument("--w-hallmark", type=float, default=0.25)
    p.add_argument("--rank-pairs", type=int, default=256)
    # Sampling & validation
    p.add_argument("--recompute-bucket-weights", action="store_true", help="Ignore domain_weight_v3 and recompute 5-bucket weights")
    p.add_argument("--eval-every-steps", type=int, default=100)
    p.add_argument("--val-eval-max", type=int, default=1500, help="Stratified 5-bucket val cap (0 = all val rows)")
    p.add_argument("--log-every-steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
# 1. Anti-Leakage Audit & 5-Bucket Polarity-Balanced Weights
# ---------------------------------------------------------------------------

def assert_dense_zero_leakage(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    sft_dir: Path | None,
) -> dict[str, Any]:
    tr_eids = {str(r["example_id"]) for r in train_records if r.get("example_id")}
    va_eids = {str(r["example_id"]) for r in val_records if r.get("example_id")}
    if not tr_eids.isdisjoint(va_eids):
        raise RuntimeError(f"LEAKAGE: {len(tr_eids & va_eids)} train/val example_id overlaps.")

    tr_clin = {
        str(r["patient_id"]) for r in train_records
        if str(r.get("task_type", "")) == "clinical_evolution" and r.get("patient_id")
    }
    va_clin = {
        str(r["patient_id"]) for r in val_records
        if str(r.get("task_type", "")) == "clinical_evolution" and r.get("patient_id")
    }
    if not tr_clin.isdisjoint(va_clin):
        raise RuntimeError(f"CLINICAL PATIENT LEAKAGE train vs val: {sorted(tr_clin & va_clin)[:5]}")

    for name, recs in (("train", train_records), ("val", val_records)):
        bad = [
            r.get("example_id") for r in recs
            if str(r.get("split", "")).lower() in FORBIDDEN_TRAIN_SPLITS or bool(r.get("is_blind_loco", False))
        ]
        if bad:
            raise RuntimeError(f"HELD-OUT LEAKAGE in {name}: {len(bad)} forbidden rows.")

    test_eids: set[str] = set()
    loco_cohorts: set[str] = set()
    if sft_dir and sft_dir.is_dir():
        cands = [sft_dir / fn for fn in ("test_internal.jsonl", "test_unseen_perturbations.jsonl", "test_loco_clinical.jsonl")]
        if (sft_dir / "by_cohort").is_dir():
            cands.extend(sorted((sft_dir / "by_cohort").glob("test_loco_*.jsonl")))
        for p in cands:
            if not p.is_file():
                continue
            is_loco = "loco" in p.name
            for r in load_jsonl(p):
                if r.get("example_id"):
                    test_eids.add(str(r["example_id"]))
                if (is_loco or bool(r.get("is_blind_loco", False))) and r.get("cohort_id"):
                    loco_cohorts.add(str(r["cohort_id"]))
        if not tr_eids.isdisjoint(test_eids) or not va_eids.isdisjoint(test_eids):
            raise RuntimeError("TEST EXAMPLE LEAKAGE in train/val!")
        tr_cohorts = {str(r.get("cohort_id")) for r in train_records if r.get("cohort_id")}
        if not tr_cohorts.isdisjoint(loco_cohorts):
            raise RuntimeError(f"BLIND LOCO COHORT LEAKAGE in train: {sorted(tr_cohorts & loco_cohorts)}")

    n_clean = audit_prompt_no_label_leakage(train_records) + audit_prompt_no_label_leakage(val_records)
    return {
        "n_train": len(train_records),
        "n_val": len(val_records),
        "train_clinical_patients": len(tr_clin),
        "val_clinical_patients": len(va_clin),
        "heldout_test_eids_checked": len(test_eids),
        "blind_loco_cohorts_checked": sorted(loco_cohorts),
        "prompts_audited_clean": n_clean,
    }


def build_5bucket_weights(records: list[dict[str, Any]], use_corpus_w: bool) -> tuple[list[float], dict[str, Any]]:
    has_v3_w = (
        use_corpus_w
        and all(
            isinstance(r.get("domain_weight_v3"), (int, float))
            and math.isfinite(float(r["domain_weight_v3"]))
            and float(r["domain_weight_v3"]) > 0.0
            for r in records
        )
    )
    weights = np.zeros(len(records), dtype=np.float64)
    if has_v3_w:
        mode = "corpus_domain_weight_v3"
        for i, r in enumerate(records):
            weights[i] = float(r["domain_weight_v3"])
    else:
        mode = "computed_5bucket_T0.5"
        by_bucket_cohort: dict[str, dict[str, list[int]]] = {}
        for i, r in enumerate(records):
            b = classify_task_bucket_v3(r)
            c = str(r.get("cohort_id", "unk"))
            by_bucket_cohort.setdefault(b, {}).setdefault(c, []).append(i)
        active_share = sum(DEFAULT_BUCKET_SHARES.get(b, 0.10) for b in by_bucket_cohort)
        for b, coh_map in by_bucket_cohort.items():
            b_share = DEFAULT_BUCKET_SHARES.get(b, 0.10) / max(1e-12, active_share)
            coh_mass = {c: float(len(idxs)) ** 0.5 for c, idxs in coh_map.items()}
            c_tot = sum(coh_mass.values())
            for c, idxs in coh_map.items():
                w_each = b_share * (coh_mass[c] / max(1e-12, c_tot)) / max(1, len(idxs))
                for idx in idxs:
                    weights[idx] = w_each

    weights = weights / max(1e-12, float(weights.sum()))
    bucket_counts: dict[str, int] = {}
    bucket_share: dict[str, float] = {}
    for i, r in enumerate(records):
        b = classify_task_bucket_v3(r)
        bucket_counts[b] = bucket_counts.get(b, 0) + 1
        bucket_share[b] = bucket_share.get(b, 0.0) + float(weights[i])
    return weights.tolist(), {
        "weight_mode": mode,
        "bucket_raw_counts": bucket_counts,
        "bucket_effective_share": {k: round(v, 4) for k, v in sorted(bucket_share.items())},
    }


# ---------------------------------------------------------------------------
# 2. Dataset & Collator (Pre-Tokenized Prompt IDs + On-Demand CSR Vectors)
# ---------------------------------------------------------------------------

class DenseResidualDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any,
        vector_store: SplitVectorStore,
        clean_bio_mask: np.ndarray,
        max_prompt_tokens: int,
        use_v3_context: bool,
        ridge_model: GroupedRidgeSkipModel | None = None,
        oof_hvg_preds: dict[str, np.ndarray] | None = None,
    ):
        self.records = records
        self.tokenizer = tokenizer
        self.vector_store = vector_store
        self.clean_bio_mask = clean_bio_mask.astype(bool)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.use_v3_context = bool(use_v3_context)
        self.ridge_model = ridge_model
        self.oof_hvg_preds = oof_hvg_preds

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        eid = str(rec["example_id"])
        prompt, _ = extract_prompt_and_target(rec, use_v3_context=self.use_v3_context)
        ids = encode_prompt_ids(self.tokenizer, prompt, max_prompt_tokens=self.max_prompt_tokens)
        ctrl, base, tgt, measured_mask = self.vector_store.get(eid)
        true_res = (tgt - base).astype(np.float32)

        # Clean-bio masking for clinical transitions; full measured genes for perturbation screens
        is_clin = bool(rec.get("target_clean_bio_filtered", False)) or (classify_task_bucket_v3(rec) == "clinical_car")
        eval_mask = (measured_mask & self.clean_bio_mask) if is_clin else measured_mask
        if int(eval_mask.sum()) < 10:
            eval_mask = measured_mask

        ridge_skip = None
        if self.ridge_model is not None:
            if self.oof_hvg_preds is not None and eid in self.oof_hvg_preds:
                ridge_skip = self.ridge_model.expand_hvg_to_full(self.oof_hvg_preds[eid], base)
            else:
                ridge_skip = self.ridge_model.predict_residual(rec, ctrl, base)

        return {
            "input_ids": ids,
            "ctrl": ctrl,
            "base": base,
            "tgt": tgt,
            "true_res": true_res,
            "eval_mask": eval_mask.astype(bool),
            "measured_mask": measured_mask.astype(bool),
            "ridge_skip": ridge_skip,
            "example_id": eid,
            "bucket": classify_task_bucket_v3(rec),
        }


def make_dense_collator(pad_token_id: int):
    def _collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        max_len = ((max_len + 7) // 8) * 8
        bsz = len(features)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        for i, f in enumerate(features):
            n = len(f["input_ids"])
            input_ids[i, :n] = torch.tensor(f["input_ids"], dtype=torch.long)
            attention_mask[i, :n] = 1
        out: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "ctrl": torch.from_numpy(np.stack([f["ctrl"] for f in features], axis=0)),
            "base": torch.from_numpy(np.stack([f["base"] for f in features], axis=0)),
            "tgt": torch.from_numpy(np.stack([f["tgt"] for f in features], axis=0)),
            "true_res": torch.from_numpy(np.stack([f["true_res"] for f in features], axis=0)),
            "eval_mask": torch.from_numpy(np.stack([f["eval_mask"] for f in features], axis=0)),
            "measured_mask": torch.from_numpy(np.stack([f["measured_mask"] for f in features], axis=0)),
            "example_ids": [f["example_id"] for f in features],
            "buckets": [f["bucket"] for f in features],
        }
        if features[0]["ridge_skip"] is not None:
            out["ridge_skip"] = torch.from_numpy(np.stack([f["ridge_skip"] for f in features], axis=0))
        else:
            out["ridge_skip"] = None
        return out

    return _collate


# ---------------------------------------------------------------------------
# 3. Composite Differentiable Biological Loss
# ---------------------------------------------------------------------------

def _build_hallmark_index_tensors(
    hallmarks: dict[str, list[str]], gene_to_idx: dict[str, int], device: torch.device
) -> list[torch.Tensor]:
    tensors: list[torch.Tensor] = []
    for mname in sorted(hallmarks.keys()):
        idxs = [gene_to_idx[g] for g in hallmarks[mname] if g in gene_to_idx]
        if len(idxs) >= 2:
            tensors.append(torch.tensor(idxs, dtype=torch.long, device=device))
    return tensors


def compute_dense_bio_loss(
    pred_res: torch.Tensor,
    true_res: torch.Tensor,
    ctrl: torch.Tensor,
    base: torch.Tensor,
    tgt: torch.Tensor,
    eval_mask: torch.Tensor,
    hallmark_idx_tensors: list[torch.Tensor],
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Masked Huber + Top-512 Huber + Top-512 eps-safe Pearson + Pairwise Ranking + Top-50 Sign + Hallmark."""
    bsz = int(pred_res.shape[0])
    tot_huber = pred_res.new_zeros(())
    tot_top_huber = pred_res.new_zeros(())
    tot_pearson = pred_res.new_zeros(())
    tot_rank = pred_res.new_zeros(())
    tot_sign = pred_res.new_zeros(())
    tot_hm = pred_res.new_zeros(())

    pred_lfc_all = torch.clamp(base + pred_res, min=0.0) - ctrl
    true_lfc_all = tgt - ctrl

    for b in range(bsz):
        m = eval_mask[b]
        p_m = pred_res[b][m]
        t_m = true_res[b][m]
        n_m = int(t_m.numel())
        if n_m < 5:
            continue

        # 1. Genome-wide masked Huber (crushes delta_rmse)
        tot_huber = tot_huber + F.smooth_l1_loss(p_m, t_m, beta=0.25)

        # 2. Top-512 ground-truth residual DEGs
        k_top = min(512, n_m)
        top_idx = torch.topk(t_m.abs(), k=k_top, largest=True).indices
        p_top = p_m[top_idx]
        t_top = t_m[top_idx]
        tot_top_huber = tot_top_huber + F.smooth_l1_loss(p_top, t_top, beta=0.25)

        # 3. eps-safe Pearson correlation loss on Top-512 DEGs
        pc = p_top - p_top.mean()
        tc = t_top - t_top.mean()
        denom = torch.sqrt((pc * pc).sum() + 1e-6) * torch.sqrt((tc * tc).sum() + 1e-6)
        pearson_val = (pc * tc).sum() / denom
        tot_pearson = tot_pearson + (1.0 - pearson_val)

        # 4. Differentiable pairwise ranking loss (Spearman surrogate) on Top-512 DEGs
        if k_top >= 8 and args.w_rank > 0.0:
            n_p = min(args.rank_pairs, k_top * 2)
            i_idx = torch.randint(0, k_top, (n_p,), device=pred_res.device)
            j_idx = torch.randint(0, k_top, (n_p,), device=pred_res.device)
            t_diff = t_top[i_idx] - t_top[j_idx]
            valid_pair = t_diff.abs() > 0.02
            if bool(valid_pair.any().item()):
                p_diff = p_top[i_idx[valid_pair]] - p_top[j_idx[valid_pair]]
                sgn = torch.sign(t_diff[valid_pair])
                tot_rank = tot_rank + F.softplus(-4.0 * sgn * p_diff).mean()

        # 5. Top-50 DEG sign-margin loss (directly boosts top20/top50_bio_dir_conc)
        k_s = min(50, k_top)
        t_50 = t_top[:k_s]
        p_50 = p_top[:k_s]
        nz = t_50.abs() > 0.02
        if bool(nz.any().item()):
            tot_sign = tot_sign + F.softplus(-5.0 * torch.sign(t_50[nz]) * p_50[nz]).mean()

        # 6. 6-Module CAR Hallmark alignment (cosine + Huber magnitude guard)
        if len(hallmark_idx_tensors) >= 2 and args.w_hallmark > 0.0:
            p_means = torch.stack([pred_lfc_all[b, idx_t].mean() for idx_t in hallmark_idx_tensors])
            t_means = torch.stack([true_lfc_all[b, idx_t].mean() for idx_t in hallmark_idx_tensors])
            hm_denom = torch.sqrt((p_means * p_means).sum() + 1e-6) * torch.sqrt((t_means * t_means).sum() + 1e-6)
            hm_cos = (p_means * t_means).sum() / hm_denom
            hm_l1 = F.smooth_l1_loss(p_means, t_means, beta=0.10)
            tot_hm = tot_hm + 0.5 * (1.0 - hm_cos) + 0.5 * hm_l1

    inv_b = 1.0 / float(max(1, bsz))
    l_huber = tot_huber * inv_b
    l_top = tot_top_huber * inv_b
    l_pr = tot_pearson * inv_b
    l_rk = tot_rank * inv_b
    l_sg = tot_sign * inv_b
    l_hm = tot_hm * inv_b

    loss = (
        args.w_huber * l_huber
        + args.w_top_huber * l_top
        + args.w_pearson * l_pr
        + args.w_rank * l_rk
        + args.w_sign * l_sg
        + args.w_hallmark * l_hm
    )
    parts = {
        "loss": float(loss.detach().item()),
        "huber": float(l_huber.detach().item()),
        "top_huber": float(l_top.detach().item()),
        "pearson_l": float(l_pr.detach().item()),
        "rank_l": float(l_rk.detach().item()),
        "sign_l": float(l_sg.detach().item()),
        "hm_l": float(l_hm.detach().item()),
    }
    return loss, parts


# ---------------------------------------------------------------------------
# 4. Fast Full-Validation Evaluator (~50 ms/example)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_dense_val(
    peft_model: torch.nn.Module,
    dense_head: V3DenseResidualHead,
    val_loader: DataLoader,
    gene_to_idx: dict[str, int],
    hallmarks: dict[str, list[str]],
    clean_bio_mask: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    peft_model.eval()
    dense_head.eval()
    backbone = get_decoder_backbone(peft_model)

    bio_sp, all_sp, bio_pr, top20_dir, top50_dir, hm_cos, rmses = [], [], [], [], [], [], []
    by_bucket_rho: dict[str, list[float]] = {}

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        ctrl = batch["ctrl"].to(device, non_blocking=True)
        base = batch["base"].to(device, non_blocking=True)
        ridge_skip = batch["ridge_skip"].to(device, non_blocking=True) if batch["ridge_skip"] is not None else None

        with gemma4_shared_kv_context(peft_model), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = backbone(
                input_ids=input_ids, attention_mask=attention_mask,
                past_key_values=None, use_cache=False, return_dict=True,
            )
            pred_res, _ = dense_head(outputs.last_hidden_state, attention_mask, ctrl, base, ridge_skip=ridge_skip)

        pred_np = pred_res.detach().cpu().numpy()
        ctrl_np = batch["ctrl"].numpy()
        base_np = batch["base"].numpy()
        tgt_np = batch["tgt"].numpy()
        meas_np = batch["measured_mask"].numpy()
        buckets = batch["buckets"]

        for i in range(pred_np.shape[0]):
            pr_r_full = pred_np[i]
            tr_r_full = tgt_np[i] - base_np[i]
            pr_l_full = np.maximum(0.0, base_np[i] + pr_r_full) - ctrl_np[i]
            tr_l_full = tgt_np[i] - ctrl_np[i]

            m_all = np.where(meas_np[i])[0]
            if len(m_all) < 5:
                continue
            top_a = np.argsort(np.abs(tr_r_full[m_all]))[::-1][: min(512, len(m_all))]
            all_sp.append(safe_spearman(tr_r_full[m_all][top_a], pr_r_full[m_all][top_a]))
            rmses.append(float(np.sqrt(np.mean((tr_l_full[m_all] - pr_l_full[m_all]) ** 2))))

            m_bio = np.where(meas_np[i] & clean_bio_mask)[0]
            if len(m_bio) < 5:
                m_bio = m_all
            tr_b, pr_b = tr_r_full[m_bio], pr_r_full[m_bio]
            top_b = np.argsort(np.abs(tr_b))[::-1][: min(512, len(m_bio))]
            rho_b = safe_spearman(tr_b[top_b], pr_b[top_b])
            bio_sp.append(rho_b)
            bio_pr.append(safe_pearson(tr_b[top_b], pr_b[top_b]))
            top20_dir.append(topk_deg_direction_concordance(tr_b, pr_b, k=20))
            top50_dir.append(topk_deg_direction_concordance(tr_b, pr_b, k=50))
            by_bucket_rho.setdefault(buckets[i], []).append(rho_b)

            hm = hallmark_module_alignment(tr_l_full, pr_l_full, gene_to_idx, modules=hallmarks)
            hm_cos.append(float(hm["module_cosine"]))

    m_bio_sp = float(np.mean(bio_sp)) if bio_sp else 0.0
    m_hm = float(np.mean(hm_cos)) if hm_cos else 0.0
    m_dir20 = float(np.mean(top20_dir)) if top20_dir else 0.0
    m_rmse = float(np.mean(rmses)) if rmses else 1.0
    # Composite checkpoint metric rewarding dense rank correlation + hallmark + top-20 direction - RMSE
    composite = 0.45 * m_bio_sp + 0.25 * m_hm + 0.20 * m_dir20 - 0.15 * m_rmse

    return {
        "n_val_evaluated": len(bio_sp),
        "val_deg512_bio_spearman": round(m_bio_sp, 5),
        "val_deg512_all_spearman": round(float(np.mean(all_sp)), 5) if all_sp else 0.0,
        "val_deg512_bio_pearson": round(float(np.mean(bio_pr)), 5) if bio_pr else 0.0,
        "val_top20_bio_dir": round(m_dir20, 5),
        "val_top50_bio_dir": round(float(np.mean(top50_dir)), 5) if top50_dir else 0.0,
        "val_hallmark_cos": round(m_hm, 5),
        "val_delta_rmse": round(m_rmse, 5),
        "val_composite": round(composite, 5),
        "per_bucket_bio_rho": {k: round(float(np.mean(v)), 5) for k, v in sorted(by_bucket_rho.items())},
    }


def _save_dense_checkpoint(
    save_dir: Path,
    peft_model: torch.nn.Module,
    tokenizer: Any,
    dense_head: V3DenseResidualHead,
    ridge_model: GroupedRidgeSkipModel | None,
    cfg: dict[str, Any],
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(save_dir / "lora_adapter")
    tokenizer.save_pretrained(save_dir / "lora_adapter")
    sd = {k: v.detach().cpu().contiguous().clone() for k, v in dense_head.state_dict().items()}
    safetensors.torch.save_file(sd, str(save_dir / "dense_head.safetensors"))
    if ridge_model is not None and ridge_model.fitted:
        ridge_model.save(save_dir / "ridge_skip.npz")
    with open(save_dir / "dense_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


# ---------------------------------------------------------------------------
# 5. Main Training Loop
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    t0 = time.perf_counter()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Stage P1a v3-Dense training.")
    device = torch.device("cuda:0")
    reset_cuda_peak_stats(device)
    torch.backends.cuda.matmul.allow_tf32 = True

    project_root = Path(args.project_root)
    sft_dir = project_root / "corpus" / "sft"
    train_path = Path(args.train_jsonl) if args.train_jsonl else (sft_dir / "train.jsonl")
    val_path = Path(args.val_jsonl) if args.val_jsonl else (sft_dir / "val.jsonl")
    vectors_dir = Path(args.vectors_dir) if args.vectors_dir else (project_root / "corpus" / "vectors")
    vocab_path = Path(args.gene_vocab_json) if args.gene_vocab_json else (project_root / "data" / "processed" / "gene_vocab.json")
    if not vocab_path.is_file():
        # Fall back to v2 gene_vocab.json symlink/parent if v3/data/processed/ doesn't duplicate it
        cand_v2 = project_root.parent / "v2" / "data" / "processed" / "gene_vocab.json"
        if cand_v2.is_file():
            vocab_path = cand_v2

    out_dir = Path(args.output_dir)
    assert_rule0_safe_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    genes, gene_to_idx, hallmarks, clean_bio_mask = load_gene_vocab(vocab_path)
    vector_store = SplitVectorStore(vectors_dir, splits=["train", "val"])
    if vector_store.clean_bio_mask is not None and len(vector_store.clean_bio_mask) == len(genes):
        clean_bio_mask = vector_store.clean_bio_mask

    raw_train = [
        r for r in load_jsonl(train_path)
        if (not bool(r.get("is_replay", False))) and str(r.get("example_id", "")) in vector_store
    ]
    raw_val = [
        r for r in load_jsonl(val_path)
        if (not bool(r.get("is_replay", False))) and str(r.get("example_id", "")) in vector_store
    ]
    leak_audit = assert_dense_zero_leakage(raw_train, raw_val, sft_dir=sft_dir)
    sample_weights, balance_audit = build_5bucket_weights(raw_train, use_corpus_w=(not args.recompute_bucket_weights))
    print(f"[01_dense_v3] Leakage audit: {leak_audit}")
    print(f"[01_dense_v3] 5-Bucket balance: {balance_audit}")

    if args.val_eval_max > 0 and len(raw_val) > args.val_eval_max:
        rng_v = random.Random(args.seed)
        by_b: dict[str, list[dict[str, Any]]] = {}
        for r in raw_val:
            by_b.setdefault(classify_task_bucket_v3(r), []).append(r)
        val_records: list[dict[str, Any]] = []
        keys = sorted(by_b.keys())
        for k in keys:
            rng_v.shuffle(by_b[k])
        pos = {k: 0 for k in keys}
        while len(val_records) < args.val_eval_max:
            prog = False
            for k in keys:
                if pos[k] < len(by_b[k]):
                    val_records.append(by_b[k][pos[k]])
                    pos[k] += 1
                    prog = True
                    if len(val_records) >= args.val_eval_max:
                        break
            if not prog:
                break
    else:
        val_records = raw_val

    # Fit Grouped OOF Train-Only RidgeSkip if skip_anchored mode
    ridge_model: GroupedRidgeSkipModel | None = None
    oof_hvg_preds: dict[str, np.ndarray] | None = None
    ridge_audit: dict[str, Any] = {}
    if args.arch_mode == "skip_anchored":
        t_rg = time.perf_counter()
        ridge_model = GroupedRidgeSkipModel(hvg_k=args.ridge_hvg_k, alpha=args.ridge_alpha)
        oof_hvg_preds, ridge_audit = ridge_model.fit_with_grouped_oof(
            raw_train, vector_store, n_splits=args.ridge_oof_folds, seed=args.seed
        )
        ridge_audit["fit_elapsed_s"] = round(time.perf_counter() - t_rg, 2)
        print(f"[01_dense_v3] Grouped OOF RidgeSkip fit clean: {ridge_audit}")

    # Load tokenizer (strict right-padding for training) & Gemma 4 E4B backbone
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    attn_impl = args.attn_impl
    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model_path, dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation=attn_impl
        ).to(device)
    except Exception as exc:
        print(f"[01_dense_v3] attn_impl='{attn_impl}' failed ({exc}); falling back to 'eager'.")
        attn_impl = "eager"
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model_path, dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation="eager"
        ).to(device)

    discovery = discover_safe_gemma4_lora_targets(base_model, model_dir=args.model_path, include_mlp=True, run_forward_probe=True)
    disable_kv_cache_for_training(base_model)
    unckpt = enable_gemma4_selective_gradient_checkpointing(base_model)
    base_model.enable_input_require_grads()

    if args.init_lora_adapter and Path(args.init_lora_adapter).is_dir():
        peft_model = PeftModel.from_pretrained(base_model, args.init_lora_adapter, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout, bias="none", target_modules=discovery["safe_target_modules"],
        )
        peft_model = get_peft_model(base_model, lora_cfg)
    attach_audit = verify_peft_lora_attachment(peft_model, discovery)
    hidden_size = int(getattr(get_text_config(peft_model.config), "hidden_size", 2560))

    dense_head = V3DenseResidualHead(
        hidden_size=hidden_size,
        n_genes=len(genes),
        latent_dim=args.latent_dim,
        expr_dim=args.expr_dim,
        dropout=args.head_dropout,
        arch_mode=args.arch_mode,
    ).to(device)

    head_params = list(dense_head.parameters())
    lora_params = [p for p in peft_model.parameters() if p.requires_grad]
    n_head_params = sum(p.numel() for p in head_params)
    print(
        f"[01_dense_v3] Mode={args.arch_mode} | LoRA={attach_audit['attached_module_count']} ({attach_audit['trainable_params']:,}) | "
        f"DenseHead={n_head_params:,} | unckpt_producers={unckpt} | VRAM={get_vram_stats_gb(device)}"
    )

    train_ds = DenseResidualDataset(
        raw_train, tokenizer, vector_store, clean_bio_mask, args.max_prompt_tokens,
        use_v3_context=args.use_v3_context, ridge_model=ridge_model, oof_hvg_preds=oof_hvg_preds,
    )
    val_ds = DenseResidualDataset(
        val_records, tokenizer, vector_store, clean_bio_mask, args.max_prompt_tokens,
        use_v3_context=args.use_v3_context, ridge_model=ridge_model, oof_hvg_preds=None,
    )
    collate_fn = make_dense_collator(int(tokenizer.pad_token_id))
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)

    hm_idx_tensors = _build_hallmark_index_tensors(hallmarks, gene_to_idx, device)

    dense_cfg: dict[str, Any] = {
        "schema_version": "3.1.0",
        "arch_mode": args.arch_mode,
        "model_path": args.model_path,
        "init_lora_adapter": args.init_lora_adapter,
        "use_v3_context": args.use_v3_context,
        "hidden_size": hidden_size,
        "n_genes": len(genes),
        "latent_dim": args.latent_dim,
        "expr_dim": args.expr_dim,
        "head_dropout": args.head_dropout,
        "max_prompt_tokens": args.max_prompt_tokens,
        "ridge_hvg_k": args.ridge_hvg_k if ridge_model is not None else 0,
        "ridge_alpha": args.ridge_alpha if ridge_model is not None else 0.0,
    }

    # Step-0 validation (verifies skip_anchored starts at exact RidgeSkip floor!)
    pre_val = evaluate_dense_val(peft_model, dense_head, val_loader, gene_to_idx, hallmarks, clean_bio_mask, device)
    print(f"[01_dense_v3] Step 0 Pre-Val ({args.arch_mode}): {pre_val}")

    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.head_lr, "weight_decay": args.weight_decay},
            {"params": lora_params, "lr": args.lora_lr, "weight_decay": args.weight_decay},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )
    warmup_steps = max(1, int(round(args.max_steps * args.warmup_ratio)))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=args.max_steps)

    backbone = get_decoder_backbone(peft_model)
    best_composite = float(pre_val["val_composite"])
    best_bio_rho = float(pre_val["val_deg512_bio_spearman"])
    _save_dense_checkpoint(out_dir / "best_val_composite", peft_model, tokenizer, dense_head, ridge_model, dense_cfg)
    _save_dense_checkpoint(out_dir / "best_val_spearman", peft_model, tokenizer, dense_head, ridge_model, dense_cfg)

    global_step = 0
    accum = 0
    accum_loss = 0.0
    history: list[dict[str, Any]] = [{"step": 0, **pre_val, "peak_vram_gb": get_vram_stats_gb(device)["max_allocated_gb"]}]
    optimizer.zero_grad(set_to_none=True)

    micro_per_epoch = max(1, math.ceil(len(train_ds) / args.micro_batch_size))
    steps_per_epoch = max(1, math.ceil(micro_per_epoch / args.grad_accum_steps))
    num_epochs = max(1, math.ceil(args.max_steps / max(1, steps_per_epoch)) + 1)

    for epoch in range(1, num_epochs + 1):
        gen_s = torch.Generator()
        gen_s.manual_seed(args.seed + 1009 * epoch)
        sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(train_ds), replacement=True, generator=gen_s)
        train_loader = DataLoader(
            train_ds, batch_size=args.micro_batch_size, sampler=sampler,
            collate_fn=collate_fn, num_workers=2, pin_memory=True,
        )

        for batch in train_loader:
            freeze_bb = global_step < args.freeze_backbone_steps
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            ctrl = batch["ctrl"].to(device, non_blocking=True)
            base = batch["base"].to(device, non_blocking=True)
            tgt = batch["tgt"].to(device, non_blocking=True)
            true_res = batch["true_res"].to(device, non_blocking=True)
            eval_mask = batch["eval_mask"].to(device, non_blocking=True)
            ridge_skip = batch["ridge_skip"].to(device, non_blocking=True) if batch["ridge_skip"] is not None else None

            dense_head.train()
            if freeze_bb:
                peft_model.eval()
                with torch.no_grad(), gemma4_shared_kv_context(peft_model), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    outputs = backbone(
                        input_ids=input_ids, attention_mask=attention_mask,
                        past_key_values=None, use_cache=False, return_dict=True,
                    )
                    h_last = outputs.last_hidden_state.detach()
                pred_res, _ = dense_head(h_last, attention_mask, ctrl, base, ridge_skip=ridge_skip)
                loss, _ = compute_dense_bio_loss(pred_res, true_res, ctrl, base, tgt, eval_mask, hm_idx_tensors, args)
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"Non-finite dense loss at warmup step={global_step}: {loss.item()}")
                (loss / float(args.grad_accum_steps)).backward()
            else:
                peft_model.train()
                with gemma4_shared_kv_context(peft_model):
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        outputs = backbone(
                            input_ids=input_ids, attention_mask=attention_mask,
                            past_key_values=None, use_cache=False, return_dict=True,
                        )
                    # Dense head & biological losses strictly in float32 for precision
                    pred_res, _ = dense_head(outputs.last_hidden_state, attention_mask, ctrl, base, ridge_skip=ridge_skip)
                    loss, _ = compute_dense_bio_loss(pred_res, true_res, ctrl, base, tgt, eval_mask, hm_idx_tensors, args)
                    if not torch.isfinite(loss).item():
                        raise RuntimeError(f"Non-finite dense loss at step={global_step}: {loss.item()}")
                    (loss / float(args.grad_accum_steps)).backward()

            accum_loss += float(loss.detach().item())
            accum += 1

            if accum >= args.grad_accum_steps:
                all_p = head_params if freeze_bb else (head_params + lora_params)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(all_p, args.max_grad_norm).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % args.log_every_steps == 0 or global_step == 1:
                    gate_v = float(torch.tanh(dense_head.skip_gate_scale).item()) if args.arch_mode == "skip_anchored" else 1.0
                    vram = get_vram_stats_gb(device)["max_allocated_gb"]
                    print(
                        f"[01_dense_v3:{args.arch_mode}] step={global_step}/{args.max_steps} "
                        f"({'head_warmup' if freeze_bb else 'joint'}) | loss={accum_loss / accum:.4f} | "
                        f"gnorm={grad_norm:.3f} | gate={gate_v:.4f} | peak_vram={vram:.2f} GiB"
                    )
                accum_loss = 0.0
                accum = 0

                if args.eval_every_steps > 0 and (global_step % args.eval_every_steps == 0 or global_step == args.max_steps):
                    vm = evaluate_dense_val(peft_model, dense_head, val_loader, gene_to_idx, hallmarks, clean_bio_mask, device)
                    vram = get_vram_stats_gb(device)["max_allocated_gb"]
                    row = {"step": global_step, **vm, "peak_vram_gb": vram, "elapsed_s": round(time.perf_counter() - t0, 1)}
                    history.append(row)
                    print(
                        f"[01_dense_v3:{args.arch_mode}] EVAL step={global_step} | "
                        f"bio_rho={vm['val_deg512_bio_spearman']:.4f} | top20={vm['val_top20_bio_dir']:.4f} | "
                        f"hm_cos={vm['val_hallmark_cos']:.4f} | rmse={vm['val_delta_rmse']:.4f} | "
                        f"comp={vm['val_composite']:.4f} | buckets={vm['per_bucket_bio_rho']} | vram={vram:.2f} GiB"
                    )
                    if vm["val_composite"] > best_composite:
                        best_composite = float(vm["val_composite"])
                        _save_dense_checkpoint(out_dir / "best_val_composite", peft_model, tokenizer, dense_head, ridge_model, dense_cfg)
                    if vm["val_deg512_bio_spearman"] > best_bio_rho:
                        best_bio_rho = float(vm["val_deg512_bio_spearman"])
                        _save_dense_checkpoint(out_dir / "best_val_spearman", peft_model, tokenizer, dense_head, ridge_model, dense_cfg)

                if global_step >= args.max_steps:
                    break
        if global_step >= args.max_steps:
            break

    _save_dense_checkpoint(out_dir / "last", peft_model, tokenizer, dense_head, ridge_model, dense_cfg)

    report = {
        "schema_version": "3.0.0",
        "arch_mode": args.arch_mode,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "global_steps": global_step,
        "dense_config": dense_cfg,
        "leakage_audit": leak_audit,
        "balance_audit": balance_audit,
        "ridge_oof_audit": ridge_audit,
        "lora_attachment": attach_audit,
        "pre_val": pre_val,
        "best_val_composite": round(best_composite, 5),
        "best_val_deg512_bio_spearman": round(best_bio_rho, 5),
        "peak_vram_gb": get_vram_stats_gb(device)["max_allocated_gb"],
        "eval_history": history,
    }
    with open(out_dir / "dense_training_log.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    clear_cuda_cache()
    print(
        f"[01_dense_v3:{args.arch_mode}] Complete | best_bio_rho={best_bio_rho:.4f} | "
        f"best_composite={best_composite:.4f} | peak_vram={report['peak_vram_gb']:.2f} GiB"
    )


if __name__ == "__main__":
    main()
