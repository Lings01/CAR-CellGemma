#!/usr/bin/env python3
"""Stage P1b (v3): Strictly Val-Only Monotonic Rank-Decayed Magnitude Shrinkage for Discrete Decoders.

Fixes V2_FINAL_AUDIT.md Finding #1: discrete Stage B/C predictions emit ~280 genes with 0.828
cytotoxicity sign concordance and 2.0x-3.3x top20_bio_dir_conc gains over Zero-Shot, yet unshrunk
Stage-A1 CAR decoders over-scale predicted deltas (delta_rmse 0.173 -> 0.237, cytotoxicity MAE 2x-6x).

Calibration design (100% zero test leakage):
  - Fits strictly on corpus/sft/val.jsonl (hard-asserts 0 test/LOCO rows).
  - Generates deterministic greedy UniqueGeneLogitsProcessor predictions (batched left-padded bs=4)
    from the target Stage B/C adapter (or reuses --val-generations-cache).
  - Per decoder domain (car_clinical_t, car_clinical_tumor, car_perturb_t), fits strictly positive
    monotonic non-increasing rank-decayed shrinkage:
      s_sign(r) = smin + (s0 - smin) * exp(-lambda * r / 100.0)   (0 < smin <= s0 <= 1.25, lambda >= 0)
  - Because s(r) > 0 strictly, ZERO gene signs ever flip (100% preserving top20_bio_dir_conc &
    hallmark sign concordance!) while sharply cutting delta_rmse & cytotoxicity MAE.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from scipy.optimize import minimize
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from car_cellgemma_utils_v3_1 import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    SplitVectorStore,
    UniqueGeneLogitsProcessor,
    assert_rule0_safe_output_dir,
    build_decoder_feature_matrix,
    clear_cuda_cache,
    compute_rank_shrinkage_multipliers,
    decode_generation_tokens,
    encode_prompt_batch_for_generation,
    extract_prompt_and_target,
    get_eot_token_id,
    hallmark_module_alignment,
    load_domain_decoders,
    load_gene_vocab,
    load_jsonl,
    parse_residual_tokens,
    safe_spearman,
    set_seed,
    topk_deg_direction_concordance,
)

FORBIDDEN_SPLITS = {"test", "test_internal", "test_loco", "test_loco_clinical", "test_unseen_perturbations"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage P1b (v3.1): Val-only monotonic rank-decayed shrinkage calibration.")
    p.add_argument("--project-root", type=str, default="./workspace/v3_1", help="v3.1 project root")
    p.add_argument("--val-jsonl", type=str, default=None, help="Override corpus/sft/val.jsonl")
    p.add_argument("--vectors-dir", type=str, default=None, help="Override corpus/vectors/")
    p.add_argument("--gene-vocab-json", type=str, default=None)
    p.add_argument("--decoders-dir", type=str, default="./workspace/v3_1/checkpoints/stage_a1_decoders_v3_1/decoders", help="Stage-A1 v3.1 CAR decoders dir")
    p.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)
    p.add_argument("--adapter-dir", type=str, default=None, help="LoRA adapter to calibrate (e.g. Stage B v2/v3)")
    p.add_argument("--use-v3-context", action="store_true")
    p.add_argument("--val-generations-cache", type=str, default=None, help="Optional JSONL to reuse/save val generations")
    p.add_argument("--reuse-cache", action="store_true", help="Reuse --val-generations-cache if already present")
    p.add_argument("--output-json", type=str, required=True, help="Output path for shrinkage_calibration.json")
    p.add_argument("--max-val-per-domain", type=int, default=64, help="Stratified val examples per decoder domain (~192 total -> ~18 min @ bs=4)")
    p.add_argument("--max-prompt-tokens", type=int, default=3000)
    p.add_argument("--max-new-tokens", type=int, default=576)
    p.add_argument("--gen-batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _select_val_per_domain(val_records: list[dict[str, Any]], max_per_dom: int, seed: int) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for r in val_records:
        sp = str(r.get("split", "val")).lower()
        if sp in FORBIDDEN_SPLITS or bool(r.get("is_blind_loco", False)):
            raise RuntimeError(f"LEAKAGE DETECTED in val.jsonl: example_id={r.get('example_id')} split={sp}")
        dom = str(r.get("decoder_domain", "car_clinical_t"))
        by_dom.setdefault(dom, []).append(r)

    out: dict[str, list[dict[str, Any]]] = {}
    for dom, recs in sorted(by_dom.items()):
        if max_per_dom <= 0 or len(recs) <= max_per_dom:
            out[dom] = list(recs)
        else:
            # Stratify within domain by cohort_id
            by_coh: dict[str, list[dict[str, Any]]] = {}
            for r in recs:
                by_coh.setdefault(str(r.get("cohort_id", "unk")), []).append(r)
            keys = sorted(by_coh.keys())
            for k in keys:
                rng.shuffle(by_coh[k])
            pos = {k: 0 for k in keys}
            sel: list[dict[str, Any]] = []
            while len(sel) < max_per_dom:
                prog = False
                for k in keys:
                    if pos[k] < len(by_coh[k]):
                        sel.append(by_coh[k][pos[k]])
                        pos[k] += 1
                        prog = True
                        if len(sel) >= max_per_dom:
                            break
                if not prog:
                    break
            out[dom] = sel
    return out


@torch.no_grad()
def _generate_val_texts(
    records: list[dict[str, Any]],
    model_path: str,
    adapter_dir: str | None,
    genes: list[str],
    gene_to_idx: dict[str, int],
    use_v3_context: bool,
    max_prompt_tokens: int,
    max_new_tokens: int,
    gen_batch_size: int,
    device: torch.device,
) -> dict[str, str]:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eot_id = get_eot_token_id(tokenizer)
    eos_ids = list({int(tokenizer.eos_token_id), int(eot_id)}) if tokenizer.eos_token_id is not None else [int(eot_id)]

    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device)
    if adapter_dir:
        if not Path(adapter_dir).is_dir():
            raise FileNotFoundError(f"--adapter-dir not found: {adapter_dir}")
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()

    proc = UniqueGeneLogitsProcessor(tokenizer=tokenizer, valid_genes=genes, min_genes=1, device=device)
    items = [(str(r["example_id"]), extract_prompt_and_target(r, use_v3_context=use_v3_context)[0]) for r in records]
    items.sort(key=lambda x: len(x[1]))

    bsz = max(1, int(gen_batch_size))
    preds: dict[str, str] = {}
    t_g = time.perf_counter()
    for start in range(0, len(items), bsz):
        chunk = items[start : start + bsz]
        enc = encode_prompt_batch_for_generation(
            tokenizer, [p for _, p in chunk], max_prompt_tokens=max_prompt_tokens, device=device
        )
        p_len = int(enc["input_ids"].shape[1])
        proc.reset(prompt_len=p_len)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_ids,
                use_cache=True,
                logits_processor=LogitsProcessorList([proc]),
            )
        for bi, (eid, _) in enumerate(chunk):
            preds[eid] = decode_generation_tokens(
                tokenizer, out[bi, p_len:], max_new_tokens=max_new_tokens,
                eos_ids=eos_ids, valid_genes=gene_to_idx, constrained=True,
            )
        done = min(len(items), start + bsz)
        if done % max(16, bsz * 4) < bsz or done == len(items):
            print(f"[01b_shrink] Generated {done}/{len(items)} val predictions (bs={bsz}, {time.perf_counter() - t_g:.1f}s)")

    del model
    clear_cuda_cache()
    return preds


def _eval_domain_with_params(
    precomputed: list[dict[str, Any]],
    params: dict[str, Any] | None,
    gene_to_idx: dict[str, int],
    hallmarks: dict[str, list[str]],
    clean_bio_mask: np.ndarray,
) -> dict[str, float]:
    rmses, hm_maes, cyto_maes, hm_coss, bio_sps, top20s = [], [], [], [], [], []
    for item in precomputed:
        ctrl = item["ctrl"]
        base = item["base"]
        tgt = item["tgt"]
        mask = item["mask"]
        idxs = item["idxs"]
        raw_d = item["raw_deltas"]
        ranks = item["ranks"]
        signs = item["signs"]

        pred_res = np.zeros_like(base, dtype=np.float32)
        if len(idxs) > 0:
            if params is not None:
                mult = compute_rank_shrinkage_multipliers(ranks, signs, params)
                d_adj = np.maximum(raw_d * mult, -base[idxs])
            else:
                d_adj = np.maximum(raw_d, -base[idxs])
            pred_res[idxs] = d_adj

        pred_lfc = np.maximum(0.0, base + pred_res) - ctrl
        true_lfc = tgt - ctrl
        true_res = tgt - base

        m_all = np.where(mask)[0]
        if len(m_all) >= 5:
            rmses.append(float(np.sqrt(np.mean((true_lfc[m_all] - pred_lfc[m_all]) ** 2))))
        m_bio = np.where(mask & clean_bio_mask)[0]
        if len(m_bio) < 5:
            m_bio = m_all
        tr_b, pr_b = true_res[m_bio], pred_res[m_bio]
        top_b = np.argsort(np.abs(tr_b))[::-1][: min(512, len(m_bio))]
        bio_sps.append(safe_spearman(tr_b[top_b], pr_b[top_b]))
        top20s.append(topk_deg_direction_concordance(tr_b, pr_b, k=20))

        hm = hallmark_module_alignment(true_lfc, pred_lfc, gene_to_idx, modules=hallmarks)
        hm_coss.append(float(hm["module_cosine"]))
        per_m = hm["per_module"]
        if per_m:
            hm_maes.append(float(np.mean([abs(v["pred_mean_delta"] - v["true_mean_delta"]) for v in per_m.values()])))
        if "cytotoxicity" in per_m:
            cyto_maes.append(abs(per_m["cytotoxicity"]["pred_mean_delta"] - per_m["cytotoxicity"]["true_mean_delta"]))

    m_rmse = float(np.mean(rmses)) if rmses else 1.0
    m_hm_mae = float(np.mean(hm_maes)) if hm_maes else 1.0
    m_cyto = float(np.mean(cyto_maes)) if cyto_maes else 0.0
    m_hm_cos = float(np.mean(hm_coss)) if hm_coss else 0.0
    m_bio_sp = float(np.mean(bio_sps)) if bio_sps else 0.0
    m_top20 = float(np.mean(top20s)) if top20s else 0.0
    obj = m_rmse + 0.35 * m_hm_mae - 0.10 * m_hm_cos - 0.15 * m_bio_sp
    return {
        "n_val": len(precomputed),
        "objective": round(obj, 6),
        "delta_rmse": round(m_rmse, 5),
        "hallmark_mae": round(m_hm_mae, 5),
        "cytotoxicity_mae": round(m_cyto, 5),
        "hallmark_cosine": round(m_hm_cos, 5),
        "deg512_bio_spearman": round(m_bio_sp, 5),
        "top20_bio_dir": round(m_top20, 5),
    }


def _fit_domain_shrinkage(
    precomputed: list[dict[str, Any]],
    gene_to_idx: dict[str, int],
    hallmarks: dict[str, list[str]],
    clean_bio_mask: np.ndarray,
) -> tuple[dict[str, Any], dict[str, float], dict[str, float]]:
    before = _eval_domain_with_params(precomputed, None, gene_to_idx, hallmarks, clean_bio_mask)

    def _vec_to_params(x: np.ndarray) -> dict[str, Any]:
        s0_up = float(np.clip(x[0], 0.05, 1.25))
        smin_up = float(np.clip(x[1], 0.01, s0_up))
        lam_up = float(np.clip(x[2], 0.0, 6.0))
        s0_dn = float(np.clip(x[3], 0.05, 1.25))
        smin_dn = float(np.clip(x[4], 0.01, s0_dn))
        lam_dn = float(np.clip(x[5], 0.0, 6.0))
        return {
            "rank_scale": 100.0,
            "s0_up": round(s0_up, 5),
            "smin_up": round(smin_up, 5),
            "lambda_up": round(lam_up, 5),
            "s0_dn": round(s0_dn, 5),
            "smin_dn": round(smin_dn, 5),
            "lambda_dn": round(lam_dn, 5),
        }

    def _loss(x: np.ndarray) -> float:
        m = _eval_domain_with_params(precomputed, _vec_to_params(x), gene_to_idx, hallmarks, clean_bio_mask)
        return float(m["objective"])

    # Fast deterministic coarse grid over symmetric (s0, smin, lam) followed by asymmetric Powell refinement
    best_x = np.asarray([1.0, 1.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float64)
    best_val = float(before["objective"])
    for s0 in (0.35, 0.55, 0.75, 0.95):
        for smin in (0.05, 0.15, 0.30):
            if smin > s0:
                continue
            for lam in (0.5, 1.5, 3.0):
                cand = np.asarray([s0, smin, lam, s0, smin, lam], dtype=np.float64)
                val = _loss(cand)
                if val < best_val:
                    best_val = val
                    best_x = cand

    res = minimize(
        _loss,
        best_x,
        method="Powell",
        bounds=[(0.05, 1.25), (0.01, 1.25), (0.0, 6.0), (0.05, 1.25), (0.01, 1.25), (0.0, 6.0)],
        options={"maxiter": 60, "ftol": 1e-4},
    )
    if float(res.fun) < best_val:
        best_x = np.asarray(res.x, dtype=np.float64)

    params = _vec_to_params(best_x)
    after = _eval_domain_with_params(precomputed, params, gene_to_idx, hallmarks, clean_bio_mask)
    return params, before, after


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    t0 = time.perf_counter()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    project_root = Path(args.project_root)
    val_path = Path(args.val_jsonl) if args.val_jsonl else (project_root / "corpus" / "sft" / "val.jsonl")
    vectors_dir = Path(args.vectors_dir) if args.vectors_dir else (project_root / "corpus" / "vectors")
    vocab_path = Path(args.gene_vocab_json) if args.gene_vocab_json else (project_root / "data" / "processed" / "gene_vocab.json")
    if not vocab_path.is_file():
        vocab_path = project_root.parent / "v2" / "data" / "processed" / "gene_vocab.json"

    genes, gene_to_idx, hallmarks, clean_bio_mask = load_gene_vocab(vocab_path)
    vector_store = SplitVectorStore(vectors_dir, splits=["val"])
    if vector_store.clean_bio_mask is not None and len(vector_store.clean_bio_mask) == len(genes):
        clean_bio_mask = vector_store.clean_bio_mask

    decoders = load_domain_decoders(args.decoders_dir, device=device)
    if not decoders:
        raise FileNotFoundError(f"Loaded 0 decoders from {args.decoders_dir}")

    val_raw = [r for r in load_jsonl(val_path) if str(r.get("example_id", "")) in vector_store]
    by_dom = _select_val_per_domain(val_raw, args.max_val_per_domain, args.seed)
    flat_recs = [r for recs in by_dom.values() for r in recs]
    print(f"[01b_shrink] Selected strict val-only examples per domain: { {k: len(v) for k, v in by_dom.items()} }")

    out_path = Path(args.output_json)
    assert_rule0_safe_output_dir(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.val_generations_cache) if args.val_generations_cache else (out_path.parent / "val_generations_cache.jsonl")

    preds: dict[str, str] = {}
    if args.reuse_cache and cache_path.is_file():
        for row in load_jsonl(cache_path):
            preds[str(row["example_id"])] = str(row["prediction"])
        print(f"[01b_shrink] Loaded {len(preds)} cached val predictions from {cache_path}")

    missing_recs = [r for r in flat_recs if str(r["example_id"]) not in preds]
    if missing_recs:
        new_preds = _generate_val_texts(
            missing_recs, args.model_path, args.adapter_dir, genes, gene_to_idx,
            args.use_v3_context, args.max_prompt_tokens, args.max_new_tokens, args.gen_batch_size, device,
        )
        preds.update(new_preds)
        with open(cache_path, "w", encoding="utf-8") as fout:
            for r in flat_recs:
                eid = str(r["example_id"])
                fout.write(json.dumps({"example_id": eid, "decoder_domain": r.get("decoder_domain"), "prediction": preds[eid]}) + "\n")

    # Precompute raw unshrunk Stage-A1 deltas per domain once, then optimize shrinkage
    domains_out: dict[str, Any] = {}
    diagnostics: dict[str, Any] = {}
    for dom, recs in sorted(by_dom.items()):
        dec_pair = decoders.get(dom) or decoders.get("__fallback__")
        if dec_pair is None:
            continue
        dec_obj = dec_pair[0]
        dec_obj.eval()
        precomputed: list[dict[str, Any]] = []
        for r in recs:
            eid = str(r["example_id"])
            ctrl, base, tgt, mask = vector_store.get(eid)
            up, dn, _ = parse_residual_tokens(preds[eid], valid_genes=gene_to_idx)
            feats, ctrl_vals, idxs, ranks, signs = build_decoder_feature_matrix(up, dn, gene_to_idx, base)
            if len(idxs) > 0:
                with torch.no_grad():
                    f_t = torch.from_numpy(feats).to(device=device, dtype=torch.float32)
                    c_t = torch.from_numpy(ctrl_vals).to(device=device, dtype=torch.float32)
                    raw_d = dec_obj(f_t, c_t).detach().cpu().numpy().reshape(-1)
            else:
                raw_d = np.zeros((0,), dtype=np.float32)
            precomputed.append({
                "ctrl": ctrl, "base": base, "tgt": tgt, "mask": mask,
                "idxs": idxs, "raw_deltas": raw_d, "ranks": ranks, "signs": signs,
            })

        params, before, after = _fit_domain_shrinkage(precomputed, gene_to_idx, hallmarks, clean_bio_mask)
        # Assert sign concordance preserved identically
        assert abs(after["top20_bio_dir"] - before["top20_bio_dir"]) < 1e-6, (
            f"Shrinkage altered sign concordance on {dom}: {before['top20_bio_dir']} vs {after['top20_bio_dir']}"
        )
        domains_out[dom] = params
        diagnostics[dom] = {"before": before, "after": after}
        print(
            f"[01b_shrink:{dom}] RMSE {before['delta_rmse']}->{after['delta_rmse']} | "
            f"cyto_MAE {before['cytotoxicity_mae']}->{after['cytotoxicity_mae']} | "
            f"hm_cos {before['hallmark_cosine']}->{after['hallmark_cosine']} | "
            f"bio_rho {before['deg512_bio_spearman']}->{after['deg512_bio_spearman']} | "
            f"top20 {before['top20_bio_dir']}=={after['top20_bio_dir']} | params={params}"
        )

    payload = {
        "schema_version": "3.1.0",
        "calibrated_strictly_on_split": "val",
        "adapter_dir": args.adapter_dir,
        "decoders_dir": args.decoders_dir,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "domains": domains_out,
        "val_diagnostics": diagnostics,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[01b_shrink] Saved strictly val-calibrated shrinkage parameters to {out_path}")


if __name__ == "__main__":
    main()
