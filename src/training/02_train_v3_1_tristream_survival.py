#!/usr/bin/env python3
"""CAR-CellGemma v3 Stage A2 / P2: 3-Stream Clinical Outcome, Survival & Landmark Dynamic Predictor.

Upgrades v2 Dual-Compartment Attention-MIL into a rigorous, clinical-grade 3-Stream Architecture:
  - Stream 1 (Exact Whole-Sample Biology): 100%-cell composition (12 fine states + CD4/CD8 + CAR+ frac),
    target antigen density & low-tail fractions, 15-module CAR/TME hallmarks, and STRICTLY typed baseline
    branches (`pre` PBMC/BMMC vs `infusion` IP, 0% post-infusion cells).
  - Stream 2 (Virtual Counterfactual Trajectory `Δ_virtual`): Runs a trained `v3-Dense` checkpoint in
    1 forward pass (~50 ms/patient) on each patient's baseline T/CAR-T and Tumor counterfactual prompts
    (`infusion/pre -> early_post`, 0 outcome labels) to predict transcriptional remodeling, stem/exhaustion
    balance shift, and target antigen retention before therapy starts.
  - Stream 3 (Foundation-Model Representation): CellGemma per-metacell hidden states aggregated via
    strict inner-train-only PCA (for tabular models) and Dual-Compartment Gated Attention-MIL.

Key Statistical & Anti-Leakage Guarantees:
  - Zero missing-package dependencies (uses strictly torch, scikit-learn, lifelines, scipy, pandas, numpy).
  - Strict Disease-Stratified Breslow Cox PH loss & Stratified Survival-GBDT (eliminating cross-disease
    hazard confounding between MM, LBCL, B-ALL, and HCC).
  - Strict inner-train-only imputation, scaling, PCA, hyperparameter tuning, and Platt/temperature calibration.
  - Dynamic 0% SFT/`v3-Dense` exposure assertion on every `blind_external_loco=True` fold.
  - Reports BOTH `BLIND_EXTERNAL_LOCO_OOF` and `POOLED_ALL_LOCO_OOF` with AUROC (95% CI), AUPRC,
    BalAcc, Brier, Logistic Calibration Slope/Intercept, Decision Curve Analysis (DCA) Net Benefit,
    Overall Harrell C-index, Disease-Stratified C-index, and Within-Cohort C-index.
  - Conservative Landmark Dynamic Survival comparison (`baseline -> early_post [21d floor]` and
    `baseline -> d28 [35d floor]`) with double-enforced Immortal-Time Bias Guard (`t_post_lm > 0`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import safetensors.torch
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from car_cellgemma_utils_v3_1 import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    GroupedRidgeSkipModel,
    V3DenseResidualHead,
    V3_1_ALL_NEW_CLINICAL_COHORTS,
    assert_rule0_safe_output_dir,
    clear_cuda_cache,
    collapse_rare_survival_strata,
    compute_calibration_metrics,
    compute_dca_net_benefit,
    encode_prompt_ids,
    gemma4_shared_kv_context,
    get_decoder_backbone,
    get_text_config,
    get_vram_stats_gb,
    harrell_c_index,
    install_gemma4_shared_kv_training_hook,
    load_gene_vocab,
    load_jsonl,
    reset_cuda_peak_stats,
    set_seed,
    stratified_cox_ph_breslow_loss,
    stratified_harrell_c_index,
)

warnings.filterwarnings("ignore", category=UserWarning)

HALLMARK_MODULES_V3: dict[str, list[str]] = {
    "cytotoxicity": ["GZMB", "GZMA", "GZMH", "GZMK", "PRF1", "NKG7", "GNLY", "IFNG", "TNF", "FASLG", "CST7"],
    "stem_memory": ["TCF7", "LEF1", "CCR7", "SELL", "IL7R", "BACH2", "BCL2", "CD27", "CD28", "FOXO1", "MYB"],
    "exhaustion": ["PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX", "TOX2", "ENTPD1", "CTLA4", "LAYN", "PRDM1", "NR4A1", "NR4A2", "NR4A3", "BATF"],
    "proliferation": ["MKI67", "TOP2A", "CDK1", "PCNA", "UBE2C", "BIRC5", "STMN1", "CCNB2"],
    "car_targets": ["CD19", "TNFRSF17", "CD22", "CD38", "SLAMF7", "GPRC5D", "MS4A1", "GPC3", "MSLN", "CLDN18", "ERBB2", "EGFR", "GPNMB", "B4GALNT1", "CD70", "IL13RA2", "DLL3"],
    "myeloma_bcma_axis": ["TNFRSF17", "BCL6", "IRF4", "PRDM1", "XBP1", "SDC1", "IL6R", "IL6ST", "STAT3", "NFKBIA", "IL1B", "IL6"],
    "treg_immunosuppression": ["FOXP3", "IL2RA", "IKZF2", "CTLA4", "TIGIT", "ENTPD1", "TGFB1", "IL10"],
    "ifng_jak_stat": ["IFNG", "STAT1", "IRF1", "GBP1", "GBP2", "CXCL9", "CXCL10", "IDO1", "B2M", "HLA-DRA", "TAP1"],
    "tnf_nfkb_inflammatory": ["TNF", "NFKBIA", "NFKB1", "RELA", "TNFAIP3", "CCL3", "CCL4", "CXCL8", "ICAM1"],
    "il1b_myeloid_stroma_axis": ["IL1B", "IL6", "IL6R", "IL6ST", "CXCL8", "S100A8", "S100A9", "NLRP3", "BCL6", "PTGS2", "CCL2"],
    "glycolysis": ["HK2", "PFKP", "ALDOA", "GAPDH", "PGK1", "ENO1", "PKM", "LDHA", "SLC2A1"],
    "oxphos_mitochondrial": ["NDUFA4", "NDUFB8", "SDHB", "UQCRC2", "COX5A", "COX7C", "ATP5F1A", "ATP5MC1", "PPARGC1A"],
    "apoptosis_stress": ["BAX", "BBC3", "PMAIP1", "FAS", "CASP3", "CASP8", "GADD45A", "DDIT3", "HSPA1A", "HSP90AA1"],
    "tcr_costim_signaling": ["CD3D", "CD3E", "CD247", "ZAP70", "LCK", "LAT", "LCP2", "CD28", "TNFRSF9", "ICOS", "CD40LG", "IL2"],
    "tissue_homing_chemokine": ["CXCR3", "CXCR4", "CCR5", "CCR7", "SELL", "ITGAL", "ITGB2", "S1PR1", "CD69", "ZNF683", "ITGAE"],
}
HALLMARK_ORDER_V3: tuple[str, ...] = tuple(HALLMARK_MODULES_V3.keys())

CAR_TARGET_TO_GENES: dict[str, list[str]] = {
    "BCMA": ["TNFRSF17"],
    "CD19": ["CD19"],
    "CD22": ["CD22"],
    "CD20": ["MS4A1"],
    "CD19_CD22": ["CD19", "CD22"],
    "BCMA_CD19": ["TNFRSF17", "CD19"],
    "BCMA_GPRC5D": ["TNFRSF17", "GPRC5D"],
    "BCMA_AND_GPRC5D": ["TNFRSF17", "GPRC5D"],
    "GPRC5D": ["GPRC5D"],
    "GPC3": ["GPC3"],
    "GD2": ["B4GALNT1"],
    "MSLN": ["MSLN"],
    "IL13RA2": ["IL13RA2"],
    "EGFR_IL13RA2": ["EGFR", "IL13RA2"],
    "EGFR": ["EGFR"],
    "CD371": ["CLEC12A"],
    "CLEC12A": ["CLEC12A"],
    "HER2": ["ERBB2"],
    "GPNMB": ["GPNMB"],
    "CD7": ["CD7"],
}


def read_table_safe(stem: Path) -> pd.DataFrame:
    csv_p = stem.with_suffix(".csv")
    pq_p = stem.with_suffix(".parquet")
    if pq_p.is_file():
        try:
            return pd.read_parquet(pq_p)
        except Exception:
            pass
    if csv_p.is_file():
        return pd.read_csv(csv_p)
    raise FileNotFoundError(f"Neither {pq_p} nor {csv_p} exists.")


def _load_mean_delta_vec(json_path: Path, genes: list[str]) -> np.ndarray:
    if not json_path.is_file():
        raise FileNotFoundError(f"Required train-only mean_delta_global file not found: {json_path}")
    vec = np.zeros(len(genes), dtype=np.float32)
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    g2i = {g: i for i, g in enumerate(genes)}
    for k, v in raw.items():
        idx = g2i.get(str(k).upper())
        if idx is not None:
            vec[idx] = float(v)
    return vec


def _inject_v3_context_into_cf_prompt(prompt: str, costim_domain: str, compartment_type: str) -> str:
    """Matches pipeline_v3/02_enhance_v3_corpus_5bucket.py build_prompt_v3_context byte-for-byte."""
    if "\n\nSource: " not in prompt:
        return prompt
    hdr, rest = prompt.split("\n\nSource: ", 1)
    if "\n\n" not in hdr:
        return prompt
    pre_part, ptext = hdr.split("\n\n", 1)
    if ptext.startswith("Treatment: ") and ptext.endswith(")"):
        ctx_ptext = f"{ptext[:-1]}; costim_domain: {costim_domain}; compartment_type: {compartment_type})"
        return f"{pre_part}\n\n{ctx_ptext}\n\nSource: {rest}"
    return prompt


def _get_sft_exposed_cohorts(sft_dir: Path) -> set[str]:
    exposed: set[str] = set()
    for sp in ("train.jsonl", "val.jsonl"):
        p = sft_dir / sp
        if not p.is_file():
            continue
        for rec in load_jsonl(p):
            if not bool(rec.get("is_replay", False)) and rec.get("cohort_id"):
                exposed.add(str(rec["cohort_id"]))
    return exposed


def resolve_bag_npz_path(bag_rec: dict[str, Any], mil_dir: Path, corpus_dir: Path) -> Path:
    rel = str(bag_rec.get("npz_path", ""))
    candidates = [
        mil_dir / "bags" / f"{bag_rec['bag_id']}.npz",
        corpus_dir.parent / rel if rel else mil_dir / "__missing__",
        corpus_dir / rel if rel else mil_dir / "__missing__",
        Path(rel) if rel else mil_dir / "__missing__",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Bag NPZ not found for bag_id={bag_rec.get('bag_id')}: tried {candidates}")


# ---------------------------------------------------------------------------
# Stream 2: v3-Dense Virtual Counterfactual Trajectory Feature Extraction
# ---------------------------------------------------------------------------

def _summarize_virtual_delta(
    delta_t: np.ndarray | None,
    delta_tum: np.ndarray | None,
    measured_mask: np.ndarray,
    clean_bio_mask: np.ndarray,
    g2i: dict[str, int],
    car_target: str,
) -> tuple[np.ndarray, list[str]]:
    """Summarizes 20,273-gene virtual counterfactual deltas into 32 interpretable clinical features."""
    valid_bio = measured_mask & clean_bio_mask
    feats: list[tuple[str, float]] = [
        ("vdelta_has_t", 1.0 if delta_t is not None else 0.0),
        ("vdelta_has_tum", 1.0 if delta_tum is not None else 0.0),
    ]

    def _mod_mean(vec: np.ndarray | None, mod_name: str) -> float:
        if vec is None:
            return 0.0
        idxs = [g2i[g] for g in HALLMARK_MODULES_V3[mod_name] if g in g2i and valid_bio[g2i[g]]]
        return float(np.mean(vec[idxs])) if idxs else 0.0

    def _gene_val(vec: np.ndarray | None, gene: str) -> float:
        if vec is None:
            return 0.0
        idx = g2i.get(gene.upper())
        return float(vec[idx]) if (idx is not None and valid_bio[idx]) else 0.0

    # 15 T/CAR-T hallmark counterfactual shifts
    t_hm: dict[str, float] = {}
    for m in HALLMARK_ORDER_V3:
        v = _mod_mean(delta_t, m)
        t_hm[m] = v
        feats.append((f"vdelta_t_hm_{m}", v))

    # Key T/CAR-T persistence & effector contrasts
    feats.append(("vdelta_t_stem_minus_exh", t_hm["stem_memory"] - t_hm["exhaustion"]))
    feats.append(("vdelta_t_cyto_minus_exh", t_hm["cytotoxicity"] - t_hm["exhaustion"]))
    feats.append(("vdelta_t_tcf7", _gene_val(delta_t, "TCF7")))
    feats.append(("vdelta_t_tox", _gene_val(delta_t, "TOX")))
    feats.append(("vdelta_t_gzmb", _gene_val(delta_t, "GZMB")))
    feats.append(("vdelta_t_ifng", _gene_val(delta_t, "IFNG")))
    t_l2 = float(np.sqrt(np.mean(np.square(delta_t[valid_bio])))) if (delta_t is not None and valid_bio.any()) else 0.0
    feats.append(("vdelta_t_rms_shift", t_l2))

    # Tumor / TME virtual resistance & antigen retention shifts
    for m in ("car_targets", "myeloma_bcma_axis", "ifng_jak_stat", "il1b_myeloid_stroma_axis", "apoptosis_stress"):
        feats.append((f"vdelta_tum_hm_{m}", _mod_mean(delta_tum, m)))

    p_genes = CAR_TARGET_TO_GENES.get(str(car_target).upper(), [])
    p_vals = [_gene_val(delta_tum, g) for g in p_genes if g in g2i and valid_bio[g2i[g]]] if delta_tum is not None else []
    feats.append(("vdelta_tum_primary_target", float(np.mean(p_vals)) if p_vals else 0.0))
    feats.append(("vdelta_tum_tnfrsf17", _gene_val(delta_tum, "TNFRSF17")))
    feats.append(("vdelta_tum_cd19", _gene_val(delta_tum, "CD19")))
    tum_l2 = float(np.sqrt(np.mean(np.square(delta_tum[valid_bio])))) if (delta_tum is not None and valid_bio.any()) else 0.0
    feats.append(("vdelta_tum_rms_shift", tum_l2))

    names = [k for k, _ in feats]
    vals = np.asarray([float(v) if math.isfinite(float(v)) else 0.0 for _, v in feats], dtype=np.float32)
    return vals, names


def extract_or_load_stream2_virtual_deltas(
    bag_records: list[dict[str, Any]],
    mil_dir: Path,
    corpus_dir: Path,
    model_path: str,
    dense_ckpt_dir: Path,
    genes: list[str],
    g2i: dict[str, int],
    cache_path: Path,
    max_prompt_tokens: int = 2304,
) -> tuple[dict[str, np.ndarray], list[str], dict[str, Any]]:
    """Runs 1-forward-pass v3-Dense counterfactual simulation on all baseline bags (cached with provenance)."""
    ckpt_resolved = str(dense_ckpt_dir.resolve())
    cfg_path = dense_ckpt_dir / "dense_config.json"
    head_path = dense_ckpt_dir / "dense_head.safetensors"
    lora_dir = dense_ckpt_dir / "lora_adapter"
    if not (cfg_path.is_file() and head_path.is_file()):
        raise FileNotFoundError(
            f"Incomplete v3-Dense checkpoint at {dense_ckpt_dir}: requires dense_config.json and dense_head.safetensors"
        )
    dcfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    arch_mode = str(dcfg.get("arch_mode", "skip_anchored"))
    use_v3_ctx = bool(dcfg.get("use_v3_context", False))

    if cache_path.is_file():
        raw = np.load(cache_path, allow_pickle=False)
        prov = json.loads(str(raw["provenance_json"][0])) if "provenance_json" in raw.files else {}
        if (
            prov.get("dense_ckpt_dir") == ckpt_resolved
            and prov.get("model_path") == str(Path(model_path).resolve())
            and bool(prov.get("use_v3_context", False)) == use_v3_ctx
            and int(prov.get("n_bags", -1)) == len(bag_records)
        ):
            bag_ids = [str(x) for x in raw["bag_ids"]]
            mat = np.asarray(raw["features"], dtype=np.float32)
            fnames = [str(x) for x in raw["feature_names"]]
            print(f"[Stream2] Loaded verified cached Δ_virtual ({len(bag_ids)} bags x {len(fnames)} feats) from {cache_path}")
            return {bid: mat[i] for i, bid in enumerate(bag_ids)}, fnames, prov
        print("[Stream2] Cache provenance mismatch; recomputing Δ_virtual...")

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=True
    ).to(device)
    if lora_dir.is_dir():
        model = PeftModel.from_pretrained(model, str(lora_dir), is_trainable=False)
    model.eval()
    install_gemma4_shared_kv_training_hook(model)
    backbone = get_decoder_backbone(model)

    hidden_size = int(dcfg.get("hidden_size") or getattr(get_text_config(model.config), "hidden_size", 2560))
    dense_head = V3DenseResidualHead(
        hidden_size=hidden_size,
        n_genes=int(dcfg.get("n_genes", len(genes))),
        latent_dim=int(dcfg.get("latent_dim", 512)),
        expr_dim=int(dcfg.get("expr_dim", 384)),
        dropout=0.0,
        arch_mode=arch_mode,
    ).to(device=device, dtype=torch.float32)
    dense_head.load_state_dict(safetensors.torch.load_file(str(head_path)), strict=True)
    dense_head.eval()

    ridge_model: GroupedRidgeSkipModel | None = None
    ridge_path = dense_ckpt_dir / "ridge_skip.npz"
    if arch_mode == "skip_anchored":
        if not ridge_path.is_file():
            raise FileNotFoundError(f"arch_mode='skip_anchored' requires {ridge_path}")
        ridge_model = GroupedRidgeSkipModel.load(ridge_path)

    md_t_vec = _load_mean_delta_vec(corpus_dir / "mean_delta_global" / "car_clinical_t.json", genes)
    md_tum_vec = _load_mean_delta_vec(corpus_dir / "mean_delta_global" / "car_clinical_tumor.json", genes)

    @torch.no_grad()
    def _predict_one(prompt_str: str, ctrl_expr: np.ndarray, md_vec: np.ndarray, rec_meta: dict[str, Any]) -> np.ndarray:
        x_base = np.maximum(0.0, ctrl_expr + md_vec).astype(np.float32)
        ids = encode_prompt_ids(tokenizer, prompt_str, max_prompt_tokens=max_prompt_tokens)
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        attn_mask = torch.ones_like(input_ids)
        with gemma4_shared_kv_context(model):
            out = backbone(input_ids=input_ids, attention_mask=attn_mask, past_key_values=None, use_cache=False, return_dict=True)
        xc_t = torch.from_numpy(ctrl_expr).unsqueeze(0).to(device=device, dtype=torch.float32)
        xb_t = torch.from_numpy(x_base).unsqueeze(0).to(device=device, dtype=torch.float32)
        rskip_t = None
        if arch_mode == "skip_anchored" and ridge_model is not None:
            rskip = ridge_model.predict_residual(rec_meta, ctrl_expr, x_base)
            rskip_t = torch.from_numpy(rskip).unsqueeze(0).to(device=device, dtype=torch.float32)
        pred_res, _ = dense_head(out.last_hidden_state, attn_mask, xc_t, xb_t, ridge_skip=rskip_t)
        pred_expr = np.maximum(0.0, x_base + pred_res[0].detach().cpu().numpy().astype(np.float32))
        return (pred_expr - ctrl_expr).astype(np.float32)

    bag_ids: list[str] = []
    feat_rows: list[np.ndarray] = []
    feat_names: list[str] | None = None
    n_t_sim = 0
    n_tum_sim = 0

    for idx_b, brec in enumerate(bag_records):
        bid = str(brec["bag_id"])
        npz_p = resolve_bag_npz_path(brec, mil_dir, corpus_dir)
        data = np.load(npz_p, allow_pickle=False)
        t_prompt = str(data["t_prompt_for_counterfactual"].item()) if "t_prompt_for_counterfactual" in data.files else ""
        tum_prompt = str(data["tumor_prompt_for_counterfactual"].item()) if "tumor_prompt_for_counterfactual" in data.files else ""
        t_expr = np.asarray(data["baseline_t_expr"], dtype=np.float32)
        tum_expr = np.asarray(data["baseline_tumor_expr"], dtype=np.float32)
        mmask = np.asarray(data["measured_mask"], dtype=bool)
        cmask = np.asarray(data["clean_bio_mask"], dtype=bool)
        dom_t = str(data["t_dominant_cell_type"].item()) if "t_dominant_cell_type" in data.files else "CAR_T"
        dom_tum = str(data["tumor_dominant_cell_type"].item()) if "tumor_dominant_cell_type" in data.files else "Tumor_Plasma"

        costim_b = str(brec.get("costim_domain", "none"))
        comp_b = str(brec.get("compartment_type", "unknown"))

        delta_t = None
        if t_prompt.strip():
            tp_eff = _inject_v3_context_into_cf_prompt(t_prompt, costim_b, comp_b) if use_v3_ctx else t_prompt
            rec_t = {
                "task_type": "clinical_evolution",
                "perturbation_type": "clinical_car",
                "cell_type_coarse": dom_t,
                "car_target": str(brec.get("car_target", "UNKNOWN")),
            }
            delta_t = _predict_one(tp_eff, t_expr, md_t_vec, rec_t)
            n_t_sim += 1

        delta_tum = None
        if tum_prompt.strip():
            tump_eff = _inject_v3_context_into_cf_prompt(tum_prompt, costim_b, comp_b) if use_v3_ctx else tum_prompt
            rec_tum = {
                "task_type": "clinical_evolution",
                "perturbation_type": "clinical_car",
                "cell_type_coarse": dom_tum,
                "car_target": str(brec.get("car_target", "UNKNOWN")),
            }
            delta_tum = _predict_one(tump_eff, tum_expr, md_tum_vec, rec_tum)
            n_tum_sim += 1

        vec, fnames = _summarize_virtual_delta(delta_t, delta_tum, mmask, cmask, g2i, str(brec.get("car_target", "UNKNOWN")))
        if feat_names is None:
            feat_names = fnames
        bag_ids.append(bid)
        feat_rows.append(vec)
        if (idx_b + 1) % 50 == 0 or (idx_b + 1) == len(bag_records):
            print(f"[Stream2] Simulated {idx_b + 1}/{len(bag_records)} baseline bags ({time.perf_counter() - t0:.1f}s)")

    del model, dense_head, backbone
    clear_cuda_cache()

    assert feat_names is not None
    mat = np.stack(feat_rows, axis=0).astype(np.float32)
    prov = {
        "dense_ckpt_dir": ckpt_resolved,
        "arch_mode": arch_mode,
        "use_v3_context": use_v3_ctx,
        "model_path": str(Path(model_path).resolve()),
        "n_bags": len(bag_ids),
        "n_t_simulated": n_t_sim,
        "n_tum_simulated": n_tum_sim,
        "n_features": len(feat_names),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_cache = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_cache,
        bag_ids=np.asarray(bag_ids, dtype=str),
        feature_names=np.asarray(feat_names, dtype=str),
        features=mat,
        provenance_json=np.asarray([json.dumps(prov)]),
    )
    os.replace(tmp_cache, cache_path)
    print(f"[Stream2] Saved Δ_virtual cache ({len(bag_ids)} bags x {len(feat_names)} feats, {prov['elapsed_s']}s) -> {cache_path}")
    return {bid: mat[i] for i, bid in enumerate(bag_ids)}, feat_names, prov


# ---------------------------------------------------------------------------
# Stream 3: CellGemma Metacell Bag Embeddings (Cached with Provenance)
# ---------------------------------------------------------------------------

def extract_or_load_stream3_embeddings(
    bag_records: list[dict[str, Any]],
    mil_dir: Path,
    corpus_dir: Path,
    model_path: str,
    lora_adapter: str | None,
    cache_path: Path,
    max_seq_len: int = 1024,
    batch_size: int = 4,
) -> tuple[dict[str, dict[str, np.ndarray]], int, dict[str, Any]]:
    """Extracts per-bag T & Tumor CellGemma metacell embeddings (cached with provenance check)."""
    adapter_resolved = str(Path(lora_adapter).resolve()) if lora_adapter else ""
    model_resolved = str(Path(model_path).resolve())

    if cache_path.is_file():
        raw = np.load(cache_path, allow_pickle=False)
        prov = json.loads(str(raw["provenance_json"][0])) if "provenance_json" in raw.files else {}
        if (
            prov.get("model_path") == model_resolved
            and prov.get("lora_adapter", "") == adapter_resolved
            and int(prov.get("n_bags", -1)) == len(bag_records)
        ):
            bag_ids = [str(x) for x in raw["bag_ids"]]
            t_all = np.asarray(raw["t_emb_flat"], dtype=np.float32)
            t_ptr = np.asarray(raw["t_indptr"], dtype=np.int64)
            tum_all = np.asarray(raw["tum_emb_flat"], dtype=np.float32)
            tum_ptr = np.asarray(raw["tum_indptr"], dtype=np.int64)
            emb_dim = int(prov["emb_dim"])
            out: dict[str, dict[str, np.ndarray]] = {}
            for i, bid in enumerate(bag_ids):
                te = t_all[t_ptr[i] : t_ptr[i + 1]]
                tume = tum_all[tum_ptr[i] : tum_ptr[i + 1]]
                out[bid] = {
                    "t_emb": te,
                    "tum_emb": tume,
                    "t_mean": te.mean(axis=0) if len(te) > 0 else np.zeros((emb_dim,), dtype=np.float32),
                    "tum_mean": tume.mean(axis=0) if len(tume) > 0 else np.zeros((emb_dim,), dtype=np.float32),
                }
            print(f"[Stream3] Loaded verified cached CellGemma bag embeddings ({len(bag_ids)} bags, dim={emb_dim}) from {cache_path}")
            return out, emb_dim, prov
        print("[Stream3] Embedding cache provenance mismatch; re-extracting...")

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=True
    ).to(device)
    if lora_adapter:
        model = PeftModel.from_pretrained(model, lora_adapter, is_trainable=False)
    model.eval()
    install_gemma4_shared_kv_training_hook(model)
    backbone = get_decoder_backbone(model)
    emb_dim = int(getattr(get_text_config(model.config), "hidden_size", 2560))

    @torch.no_grad()
    def _embed_sentences(sentences: list[str]) -> np.ndarray:
        if not sentences:
            return np.zeros((0, emb_dim), dtype=np.float32)
        vecs: list[np.ndarray] = []
        for s_i in range(0, len(sentences), batch_size):
            batch_s = [f"<bos><|turn>user\nCell expression profile: {s}<turn|>" for s in sentences[s_i : s_i + batch_size]]
            enc = tokenizer(
                batch_s,
                add_special_tokens=False,
                padding=True,
                truncation=True,
                max_length=max_seq_len,
                return_tensors="pt",
            ).to(device)
            with gemma4_shared_kv_context(model):
                out = backbone(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    past_key_values=None,
                    use_cache=False,
                    return_dict=True,
                )
            h = out.last_hidden_state.float()
            m = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            vecs.append(pooled.cpu().numpy().astype(np.float32))
        return np.concatenate(vecs, axis=0)

    bag_ids: list[str] = []
    t_list: list[np.ndarray] = []
    tum_list: list[np.ndarray] = []
    t_ptr = [0]
    tum_ptr = [0]
    out_map: dict[str, dict[str, np.ndarray]] = {}

    for idx_b, brec in enumerate(bag_records):
        bid = str(brec["bag_id"])
        npz_p = resolve_bag_npz_path(brec, mil_dir, corpus_dir)
        data = np.load(npz_p, allow_pickle=False)
        t_sents = [str(x) for x in data["t_sentences"]] if "t_sentences" in data.files else []
        tum_sents = [str(x) for x in data["tumor_sentences"]] if "tumor_sentences" in data.files else []
        te = _embed_sentences(t_sents)
        tume = _embed_sentences(tum_sents)
        bag_ids.append(bid)
        t_list.append(te)
        tum_list.append(tume)
        t_ptr.append(t_ptr[-1] + len(te))
        tum_ptr.append(tum_ptr[-1] + len(tume))
        out_map[bid] = {
            "t_emb": te,
            "tum_emb": tume,
            "t_mean": te.mean(axis=0) if len(te) > 0 else np.zeros((emb_dim,), dtype=np.float32),
            "tum_mean": tume.mean(axis=0) if len(tume) > 0 else np.zeros((emb_dim,), dtype=np.float32),
        }
        if (idx_b + 1) % 50 == 0 or (idx_b + 1) == len(bag_records):
            print(f"[Stream3] Embedded {idx_b + 1}/{len(bag_records)} bags ({time.perf_counter() - t0:.1f}s)")

    del model, backbone
    clear_cuda_cache()

    t_flat = np.concatenate(t_list, axis=0) if t_list else np.zeros((0, emb_dim), dtype=np.float32)
    tum_flat = np.concatenate(tum_list, axis=0) if tum_list else np.zeros((0, emb_dim), dtype=np.float32)
    prov = {
        "model_path": model_resolved,
        "lora_adapter": adapter_resolved,
        "n_bags": len(bag_ids),
        "emb_dim": emb_dim,
        "max_seq_len": max_seq_len,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_cache = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_cache,
        bag_ids=np.asarray(bag_ids, dtype=str),
        t_emb_flat=t_flat,
        t_indptr=np.asarray(t_ptr, dtype=np.int64),
        tum_emb_flat=tum_flat,
        tum_indptr=np.asarray(tum_ptr, dtype=np.int64),
        provenance_json=np.asarray([json.dumps(prov)]),
    )
    os.replace(tmp_cache, cache_path)
    print(f"[Stream3] Saved CellGemma embeddings ({len(bag_ids)} bags, dim={emb_dim}, {prov['elapsed_s']}s) -> {cache_path}")
    return out_map, emb_dim, prov


# ---------------------------------------------------------------------------
# Strict Inner-Train Feature Assembly & Preprocessing (ZERO Leakage)
# ---------------------------------------------------------------------------

def build_stream1_dataframe(
    pat_df: pd.DataFrame,
    stream1_cols: list[str],
    include_typed_branch_onehot: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Builds typed Stream-1 baseline matrix keeping pre vs infusion explicitly distinguished."""
    cols_out: list[str] = []
    mats: list[np.ndarray] = []

    # Core primary whole-sample Stream-1 features
    for c in stream1_cols:
        if c in pat_df.columns:
            mats.append(pd.to_numeric(pat_df[c], errors="coerce").to_numpy(dtype=np.float32).reshape(-1, 1))
            cols_out.append(c)

    if include_typed_branch_onehot:
        # Typed baseline branch & compartment indicators (never conflate IP vs PBMC vs BMMC!)
        if "has_pre" in pat_df.columns:
            mats.append(pat_df["has_pre"].astype(bool).to_numpy(dtype=np.float32).reshape(-1, 1))
            cols_out.append("ind_has_pre")
        if "has_ip" in pat_df.columns:
            mats.append(pat_df["has_ip"].astype(bool).to_numpy(dtype=np.float32).reshape(-1, 1))
            cols_out.append("ind_has_ip")
        if "primary_branch" in pat_df.columns:
            mats.append((pat_df["primary_branch"].astype(str) == "pre").to_numpy(dtype=np.float32).reshape(-1, 1))
            cols_out.append("ind_primary_is_pre")
        if "primary_compartment_type" in pat_df.columns:
            for ct in ("IP", "PBMC", "BMMC", "Tumor_Biopsy", "CSF"):
                mats.append((pat_df["primary_compartment_type"].astype(str) == ct).to_numpy(dtype=np.float32).reshape(-1, 1))
                cols_out.append(f"ind_comp_{ct}")
        if "costim_domain" in pat_df.columns:
            for cd in ("CD28z", "4-1BBz", "IL15_armored", "dual"):
                mats.append((pat_df["costim_domain"].astype(str) == cd).to_numpy(dtype=np.float32).reshape(-1, 1))
                cols_out.append(f"ind_costim_{cd}")

    # Optional clinical covariates (included as columns; inner-train imputer handles missingness cleanly!)
    for cov in ("prior_lines", "baseline_ldh", "baseline_crp", "baseline_ferritin", "tumor_burden", "age"):
        if cov in pat_df.columns:
            arr = pd.to_numeric(pat_df[cov], errors="coerce").to_numpy(dtype=np.float32)
            if np.isfinite(arr).sum() >= 15:
                mats.append(arr.reshape(-1, 1))
                cols_out.append(f"cov_{cov}")
                mats.append(np.isfinite(arr).astype(np.float32).reshape(-1, 1))
                cols_out.append(f"cov_{cov}_present")

    X = np.concatenate(mats, axis=1).astype(np.float32) if mats else np.zeros((len(pat_df), 1), dtype=np.float32)
    return X, cols_out


def fit_preprocess_strict(
    X_tr: np.ndarray,
    X_ev: np.ndarray,
    X_emb_tr: np.ndarray | None = None,
    X_emb_ev: np.ndarray | None = None,
    pca_k: int = 16,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fits median imputer, StandardScaler, and optional Stream-3 PCA STRICTLY on X_tr."""
    # Drop columns that are 100% NaN in X_tr (never leak from X_ev!)
    finite_col = np.isfinite(X_tr).any(axis=0)
    if not finite_col.any():
        X_tr_clean = np.zeros((len(X_tr), 1), dtype=np.float32)
        X_ev_clean = np.zeros((len(X_ev), 1), dtype=np.float32)
    else:
        X_tr_sub = X_tr[:, finite_col]
        X_ev_sub = X_ev[:, finite_col]
        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        X_tr_clean = sc.fit_transform(imp.fit_transform(X_tr_sub)).astype(np.float32)
        X_ev_clean = sc.transform(imp.transform(X_ev_sub)).astype(np.float32)
        X_tr_clean = np.nan_to_num(X_tr_clean, nan=0.0, posinf=0.0, neginf=0.0)
        X_ev_clean = np.nan_to_num(X_ev_clean, nan=0.0, posinf=0.0, neginf=0.0)
        X_tr_clean = np.clip(X_tr_clean, -8.0, 8.0)
        X_ev_clean = np.clip(X_ev_clean, -8.0, 8.0)

    if X_emb_tr is not None and X_emb_ev is not None and X_emb_tr.shape[1] > 0:
        sc_e = StandardScaler()
        et_s = np.nan_to_num(sc_e.fit_transform(X_emb_tr), nan=0.0, posinf=0.0, neginf=0.0)
        ee_s = np.nan_to_num(sc_e.transform(X_emb_ev), nan=0.0, posinf=0.0, neginf=0.0)
        n_comp = max(1, min(int(pca_k), et_s.shape[0] - 1, et_s.shape[1]))
        pca = PCA(n_components=n_comp, random_state=seed)
        et_p = pca.fit_transform(et_s).astype(np.float32)
        ee_p = pca.transform(ee_s).astype(np.float32)
        sc_p = StandardScaler()
        et_p = np.clip(sc_p.fit_transform(et_p), -8.0, 8.0).astype(np.float32)
        ee_p = np.clip(sc_p.transform(ee_p), -8.0, 8.0).astype(np.float32)
        X_tr_clean = np.concatenate([X_tr_clean, et_p], axis=1)
        X_ev_clean = np.concatenate([X_ev_clean, ee_p], axis=1)

    return X_tr_clean, X_ev_clean


# ---------------------------------------------------------------------------
# Survival & Binary Classifiers (ZERO Missing-Package Dependencies!)
# ---------------------------------------------------------------------------

def _encode_strata(strata_list: list[str]) -> np.ndarray:
    uniq = sorted(set(str(x) for x in strata_list))
    mp = {s: i for i, s in enumerate(uniq)}
    return np.asarray([mp[str(x)] for x in strata_list], dtype=np.int64)


class StratifiedElasticNetCox:
    """Disease-stratified L1/L2-penalized Breslow Cox PH model in pure PyTorch (CPU-fast, exact gradient)."""

    def __init__(self, l2: float = 1.0, l1: float = 0.0, lr: float = 0.05, epochs: int = 250, seed: int = 42):
        self.l2 = float(l2)
        self.l1 = float(l1)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.seed = int(seed)
        self.w: np.ndarray | None = None

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray, strata: list[str]) -> "StratifiedElasticNetCox":
        torch.manual_seed(self.seed)
        d = X.shape[1]
        X_t = torch.from_numpy(X.astype(np.float32))
        t_t = torch.from_numpy(times.astype(np.float32))
        e_t = torch.from_numpy(events.astype(np.int64))
        # Pool sparse training-fold disease strata (<5 pts or <2 events) so small-N solid/AML/MS cohorts keep full Cox gradient!
        eff_strata = collapse_rare_survival_strata(strata, events, min_patients=5, min_events=2)
        s_t = torch.from_numpy(_encode_strata(eff_strata))
        w = nn.Parameter(torch.zeros((d,), dtype=torch.float32))
        opt = torch.optim.Adam([w], lr=self.lr)
        for _ in range(self.epochs):
            opt.zero_grad()
            risk = X_t @ w
            nll = stratified_cox_ph_breslow_loss(risk, t_t, e_t, s_t)
            if nll is None:
                nll = stratified_cox_ph_breslow_loss(risk, t_t, e_t, None)
            if nll is None:
                break
            loss = nll + 0.5 * self.l2 * (w * w).sum() + self.l1 * w.abs().sum()
            loss.backward()
            opt.step()
        self.w = w.detach().cpu().numpy().astype(np.float32)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            return np.zeros((len(X),), dtype=np.float64)
        return (X.astype(np.float64) @ self.w.astype(np.float64)).ravel()


class StratifiedSurvivalGBDT:
    """Gradient-Boosted Decision Trees optimizing exact Disease-Stratified Breslow Cox partial likelihood.

    Zero dependency on scikit-survival/xgboost/lightgbm: uses sklearn DecisionTreeRegressor on exact
    negative functional gradients of stratified Breslow NLL with shrinkage and row subsampling.
    """

    def __init__(
        self,
        n_estimators: int = 60,
        learning_rate: float = 0.05,
        max_depth: int = 2,
        min_samples_leaf: int = 6,
        subsample: float = 0.8,
        l2_risk: float = 1e-3,
        seed: int = 42,
    ):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.subsample = float(subsample)
        self.l2_risk = float(l2_risk)
        self.seed = int(seed)
        self.trees: list[DecisionTreeRegressor] = []

    @staticmethod
    def _neg_grad_stratified_breslow(
        risk: np.ndarray, times: np.ndarray, events: np.ndarray, strata_ids: np.ndarray
    ) -> np.ndarray:
        grad = np.zeros_like(risk, dtype=np.float64)
        total_events = int(np.sum(events == 1))
        if total_events < 1:
            return grad
        for sv in np.unique(strata_ids):
            idx = np.where(strata_ids == sv)[0]
            if len(idx) < 2 or int(np.sum(events[idx] == 1)) < 1:
                continue
            # Sort ascending time for risk-set sum >= t_i
            order = idx[np.argsort(times[idx], kind="mergesort")]
            r_ord = np.clip(risk[order], -15.0, 15.0)
            e_ord = events[order]
            t_ord = times[order]
            exp_r = np.exp(r_ord)
            # Suffix sums of exp_r (risk set R_i = {j: t_j >= t_i}, ties share the FIRST index of each tie block)
            suffix_sum = np.cumsum(exp_r[::-1])[::-1]
            for k in range(1, len(order)):
                if t_ord[k] == t_ord[k - 1]:
                    suffix_sum[k] = suffix_sum[k - 1]
            # For each sample j in order, hazard weight = sum_{i: e_i=1, t_i <= t_j} (1 / suffix_sum[i])
            ev_inv_denom = np.where(e_ord == 1, 1.0 / np.maximum(suffix_sum, 1e-12), 0.0)
            cum_h = np.cumsum(ev_inv_denom)
            # Handle ties on upper bound
            for k in range(len(order) - 2, -1, -1):
                if t_ord[k] == t_ord[k + 1]:
                    cum_h[k] = cum_h[k + 1]
            # d(NLL)/d(r_j) = (exp(r_j) * cum_h[j] - e_j) / total_events -> negative gradient is -(...)
            ng = (e_ord.astype(np.float64) - exp_r * cum_h) / float(total_events)
            grad[order] = ng
        return grad

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray, strata: list[str]) -> "StratifiedSurvivalGBDT":
        rng = np.random.default_rng(self.seed)
        n = len(X)
        eff_strata = collapse_rare_survival_strata(strata, events, min_patients=5, min_events=2)
        strata_ids = _encode_strata(eff_strata)
        risk = np.zeros((n,), dtype=np.float64)
        self.trees = []
        sub_n = max(4, int(round(self.subsample * n)))

        for step in range(self.n_estimators):
            neg_g = self._neg_grad_stratified_breslow(risk, times, events, strata_ids) - self.l2_risk * risk
            if float(np.std(neg_g)) < 1e-10:
                break
            if sub_n < n:
                idx = rng.choice(n, size=sub_n, replace=False)
            else:
                idx = np.arange(n)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=min(self.min_samples_leaf, max(2, len(idx) // 4)),
                random_state=self.seed + step,
            )
            tree.fit(X[idx], neg_g[idx])
            upd = tree.predict(X)
            risk = np.clip(risk + self.learning_rate * upd, -15.0, 15.0)
            self.trees.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        risk = np.zeros((len(X),), dtype=np.float64)
        for tr in self.trees:
            risk += self.learning_rate * tr.predict(X)
        return risk


def _fit_platt_calibrator(raw_probs_val: np.ndarray, y_val: np.ndarray) -> tuple[float, float]:
    """Fits temperature/Platt scaling (a, b) on inner-val logits strictly inside train/val."""
    if len(y_val) < 6 or len(np.unique(y_val)) < 2:
        return 1.0, 0.0
    p = np.clip(raw_probs_val.astype(np.float64), 1e-4, 1.0 - 1e-4)
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    try:
        cal = LogisticRegression(C=2.0, solver="lbfgs", max_iter=300)
        cal.fit(logits, y_val.astype(int))
        slope = float(np.clip(cal.coef_[0, 0], 0.25, 4.0))
        inter = float(np.clip(cal.intercept_[0], -3.0, 3.0))
        return slope, inter
    except Exception:
        return 1.0, 0.0


def _apply_platt(raw_probs: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    p = np.clip(raw_probs.astype(np.float64), 1e-4, 1.0 - 1e-4)
    logits = np.log(p / (1.0 - p))
    z = np.clip(slope * logits + intercept, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_predict_binary_logreg(
    X_fit: np.ndarray, y_fit: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    X_trva: np.ndarray, X_test: np.ndarray, seed: int = 42
) -> np.ndarray:
    """Inner-val tuned & Platt-calibrated LogisticRegression (strictly zero test leakage)."""
    if len(np.unique(y_fit)) < 2:
        return np.full((len(X_test),), float(np.mean(y_fit)), dtype=np.float64)
    best_c = 0.2
    best_score = -1e9
    best_val_p = None
    for c_val in (0.02, 0.1, 0.5, 2.0):
        clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=500, random_state=seed)
        clf.fit(X_fit, y_fit)
        vp = clf.predict_proba(X_val)[:, 1]
        if len(np.unique(y_val)) >= 2:
            sc = float(roc_auc_score(y_val, vp)) - 0.15 * float(brier_score_loss(y_val, vp))
        else:
            sc = -float(brier_score_loss(y_val, vp))
        if sc > best_score:
            best_score = sc
            best_c = c_val
            best_val_p = vp
    slope, inter = _fit_platt_calibrator(best_val_p, y_val) if best_val_p is not None else (1.0, 0.0)
    y_full = np.concatenate([y_fit, y_val], axis=0)
    final_clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=500, random_state=seed)
    final_clf.fit(X_trva, y_full)
    return _apply_platt(final_clf.predict_proba(X_test)[:, 1], slope, inter)


def fit_predict_binary_gbdt(
    X_fit: np.ndarray, y_fit: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    X_trva: np.ndarray, X_test: np.ndarray, seed: int = 42
) -> np.ndarray:
    """Inner-val tuned & Platt-calibrated HistGradientBoostingClassifier."""
    if len(np.unique(y_fit)) < 2:
        return np.full((len(X_test),), float(np.mean(y_fit)), dtype=np.float64)
    best_cfg = (3, 0.05, 50)
    best_score = -1e9
    best_val_p = None
    for md, lr, iters in ((2, 0.05, 60), (3, 0.05, 80), (3, 0.03, 100)):
        clf = HistGradientBoostingClassifier(
            max_depth=md,
            learning_rate=lr,
            max_iter=iters,
            min_samples_leaf=max(3, min(10, len(X_fit) // 10)),
            l2_regularization=2.0,
            random_state=seed,
        )
        clf.fit(X_fit, y_fit)
        vp = clf.predict_proba(X_val)[:, 1]
        sc = (
            float(roc_auc_score(y_val, vp)) - 0.15 * float(brier_score_loss(y_val, vp))
            if len(np.unique(y_val)) >= 2
            else -float(brier_score_loss(y_val, vp))
        )
        if sc > best_score:
            best_score = sc
            best_cfg = (md, lr, iters)
            best_val_p = vp
    slope, inter = _fit_platt_calibrator(best_val_p, y_val) if best_val_p is not None else (1.0, 0.0)
    y_full = np.concatenate([y_fit, y_val], axis=0)
    md, lr, iters = best_cfg
    final_clf = HistGradientBoostingClassifier(
        max_depth=md,
        learning_rate=lr,
        max_iter=iters,
        min_samples_leaf=max(3, min(10, len(X_trva) // 10)),
        l2_regularization=2.0,
        random_state=seed,
    )
    final_clf.fit(X_trva, y_full)
    return _apply_platt(final_clf.predict_proba(X_test)[:, 1], slope, inter)


def fit_predict_survival_cox(
    X_fit: np.ndarray, t_fit: np.ndarray, e_fit: np.ndarray, s_fit: list[str],
    X_val: np.ndarray, t_val: np.ndarray, e_val: np.ndarray, s_val: list[str],
    X_trva: np.ndarray, X_test: np.ndarray, seed: int = 42,
) -> np.ndarray:
    best_cfg = (2.0, 0.01)
    best_c = -1.0
    for l2_v, l1_v in ((0.5, 0.0), (2.0, 0.01), (10.0, 0.02), (30.0, 0.05)):
        mdl = StratifiedElasticNetCox(l2=l2_v, l1=l1_v, seed=seed).fit(X_fit, t_fit, e_fit, s_fit)
        vp = mdl.predict(X_val)
        c_val = stratified_harrell_c_index(t_val, e_val, vp, np.asarray(s_val))
        if math.isnan(c_val):
            c_val = harrell_c_index(t_val, e_val, vp)
        if not math.isnan(c_val) and c_val > best_c:
            best_c = c_val
            best_cfg = (l2_v, l1_v)
    t_full = np.concatenate([t_fit, t_val], axis=0)
    e_full = np.concatenate([e_fit, e_val], axis=0)
    s_full = list(s_fit) + list(s_val)
    final_mdl = StratifiedElasticNetCox(l2=best_cfg[0], l1=best_cfg[1], seed=seed).fit(X_trva, t_full, e_full, s_full)
    return final_mdl.predict(X_test)


def fit_predict_survival_gbdt(
    X_fit: np.ndarray, t_fit: np.ndarray, e_fit: np.ndarray, s_fit: list[str],
    X_val: np.ndarray, t_val: np.ndarray, e_val: np.ndarray, s_val: list[str],
    X_trva: np.ndarray, X_test: np.ndarray, seed: int = 42,
) -> np.ndarray:
    best_cfg = (50, 0.04, 2)
    best_c = -1.0
    for n_est, lr, md in ((40, 0.04, 2), (70, 0.03, 2), (50, 0.03, 3)):
        mdl = StratifiedSurvivalGBDT(n_estimators=n_est, learning_rate=lr, max_depth=md, seed=seed).fit(
            X_fit, t_fit, e_fit, s_fit
        )
        vp = mdl.predict(X_val)
        c_val = stratified_harrell_c_index(t_val, e_val, vp, np.asarray(s_val))
        if math.isnan(c_val):
            c_val = harrell_c_index(t_val, e_val, vp)
        if not math.isnan(c_val) and c_val > best_c:
            best_c = c_val
            best_cfg = (n_est, lr, md)
    t_full = np.concatenate([t_fit, t_val], axis=0)
    e_full = np.concatenate([e_fit, e_val], axis=0)
    s_full = list(s_fit) + list(s_val)
    n_est, lr, md = best_cfg
    final_mdl = StratifiedSurvivalGBDT(n_estimators=n_est, learning_rate=lr, max_depth=md, seed=seed).fit(
        X_trva, t_full, e_full, s_full
    )
    return final_mdl.predict(X_test)


# ---------------------------------------------------------------------------
# Three-Stream Dual-Compartment Gated Attention-MIL (PyTorch)
# ---------------------------------------------------------------------------

class GatedAttentionPool(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hid_dim), nn.SiLU(), nn.Dropout(dropout))
        self.att_v = nn.Linear(hid_dim, 64)
        self.att_u = nn.Linear(hid_dim, 64)
        self.att_w = nn.Linear(64, 1)

    def forward(self, bag: torch.Tensor) -> torch.Tensor:
        if bag.shape[0] == 0:
            return bag.new_zeros((self.att_v.in_features,))
        h = self.proj(bag)
        a = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))).squeeze(-1)
        w = torch.softmax(a, dim=0).unsqueeze(-1)
        return (w * h).sum(dim=0)


class ThreeStreamDualMIL(nn.Module):
    """Fuses Stream 1+2 tabular vector with Stream 3 Dual-Compartment (T/CAR-T + Tumor) Gated Attention-MIL."""

    def __init__(self, tab_dim: int, emb_dim: int, hid_dim: int = 96, dropout: float = 0.30):
        super().__init__()
        self.t_pool = GatedAttentionPool(emb_dim, hid_dim=hid_dim, dropout=dropout)
        self.tum_pool = GatedAttentionPool(emb_dim, hid_dim=hid_dim, dropout=dropout)
        self.tab_enc = nn.Sequential(
            nn.LayerNorm(tab_dim),
            nn.Linear(tab_dim, hid_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hid_dim),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hid_dim * 3 + 2),
            nn.Linear(hid_dim * 3 + 2, hid_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, 1),
        )
        self.skip_tab = nn.Linear(tab_dim, 1)

    def forward(
        self,
        tab_x: torch.Tensor,
        t_bags: list[torch.Tensor],
        tum_bags: list[torch.Tensor],
    ) -> torch.Tensor:
        h_tab = self.tab_enc(tab_x)
        t_vecs, tum_vecs, has_t, has_tum = [], [], [], []
        for tb, umb in zip(t_bags, tum_bags):
            t_vecs.append(self.t_pool(tb))
            tum_vecs.append(self.tum_pool(umb))
            has_t.append(1.0 if tb.shape[0] > 0 else 0.0)
            has_tum.append(1.0 if umb.shape[0] > 0 else 0.0)
        h_t = torch.stack(t_vecs, dim=0)
        h_tum = torch.stack(tum_vecs, dim=0)
        flags = torch.tensor(list(zip(has_t, has_tum)), dtype=tab_x.dtype, device=tab_x.device)
        fused = torch.cat([h_tab, h_t, h_tum, flags], dim=-1)
        return (self.head(fused) + 0.5 * self.skip_tab(tab_x)).squeeze(-1)


def fit_predict_tristream_mil(
    task_kind: str,  # "binary" or "survival"
    X_fit: np.ndarray, X_val: np.ndarray, X_test: np.ndarray,
    bags_fit: list[dict[str, np.ndarray]], bags_val: list[dict[str, np.ndarray]], bags_test: list[dict[str, np.ndarray]],
    y_fit: np.ndarray, y_val: np.ndarray,
    t_fit: np.ndarray | None = None, e_fit: np.ndarray | None = None, s_fit: list[str] | None = None,
    t_val: np.ndarray | None = None, e_val: np.ndarray | None = None, s_val: list[str] | None = None,
    emb_dim: int = 2560,
    epochs: int = 60,
    lr: float = 1e-3,
    weight_decay: float = 2e-2,
    seed: int = 42,
) -> np.ndarray:
    set_seed(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def _to_tensors(bag_list: list[dict[str, np.ndarray]]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        tb = [torch.from_numpy(b["t_emb"]).to(device=device, dtype=torch.float32) for b in bag_list]
        umb = [torch.from_numpy(b["tum_emb"]).to(device=device, dtype=torch.float32) for b in bag_list]
        return tb, umb

    Xt_f = torch.from_numpy(X_fit).to(device=device, dtype=torch.float32)
    Xt_v = torch.from_numpy(X_val).to(device=device, dtype=torch.float32)
    Xt_te = torch.from_numpy(X_test).to(device=device, dtype=torch.float32)
    tb_f, umb_f = _to_tensors(bags_fit)
    tb_v, umb_v = _to_tensors(bags_val)
    tb_te, umb_te = _to_tensors(bags_test)

    model = ThreeStreamDualMIL(tab_dim=X_fit.shape[1], emb_dim=emb_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if task_kind == "binary":
        yf_t = torch.from_numpy(y_fit.astype(np.float32)).to(device)
        yv_t = torch.from_numpy(y_val.astype(np.float32)).to(device)
        n_pos = float(np.sum(y_fit == 1))
        n_neg = float(np.sum(y_fit == 0))
        pos_w = torch.tensor([n_neg / max(1.0, n_pos)], dtype=torch.float32, device=device)
    else:
        assert t_fit is not None and e_fit is not None and s_fit is not None
        assert t_val is not None and e_val is not None and s_val is not None
        tf_t = torch.from_numpy(t_fit.astype(np.float32)).to(device)
        ef_t = torch.from_numpy(e_fit.astype(np.int64)).to(device)
        sf_eff = collapse_rare_survival_strata(s_fit, e_fit, min_patients=5, min_events=2)
        sf_t = torch.from_numpy(_encode_strata(sf_eff)).to(device)
        tv_t = torch.from_numpy(t_val.astype(np.float32)).to(device)
        ev_t = torch.from_numpy(e_val.astype(np.int64)).to(device)
        sv_eff = collapse_rare_survival_strata(s_val, e_val, min_patients=3, min_events=1)
        sv_t = torch.from_numpy(_encode_strata(sv_eff)).to(device)

    best_state: dict[str, torch.Tensor] | None = None
    updated_best = False
    best_v_loss = float("inf")
    best_val_pred: np.ndarray | None = None
    patience = 12
    bad_epochs = 0

    for _ep in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(Xt_f, tb_f, umb_f)
        if task_kind == "binary":
            loss = F.binary_cross_entropy_with_logits(logits, yf_t, pos_weight=pos_w)
        else:
            loss = stratified_cox_ph_breslow_loss(logits, tf_t, ef_t, sf_t)
            if loss is None:
                loss = stratified_cox_ph_breslow_loss(logits, tf_t, ef_t, None)
            if loss is None:
                break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            v_logits = model(Xt_v, tb_v, umb_v)
            has_v_loss = False
            v_loss_f = float("inf")
            if task_kind == "binary":
                v_loss = F.binary_cross_entropy_with_logits(v_logits, yv_t)
                if torch.isfinite(v_loss):
                    v_loss_f = float(v_loss.item())
                    has_v_loss = True
            else:
                v_loss = stratified_cox_ph_breslow_loss(v_logits, tv_t, ev_t, sv_t)
                if v_loss is None:
                    v_loss = stratified_cox_ph_breslow_loss(v_logits, tv_t, ev_t, None)
                if v_loss is not None and torch.isfinite(v_loss):
                    v_loss_f = float(v_loss.item())
                    has_v_loss = True
            if has_v_loss and v_loss_f < best_v_loss - 1e-4:
                best_v_loss = v_loss_f
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                updated_best = True
                best_val_pred = torch.sigmoid(v_logits).detach().cpu().numpy() if task_kind == "binary" else v_logits.detach().cpu().numpy()
                bad_epochs = 0
            elif has_v_loss:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break

    if updated_best and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_logits = model(Xt_te, tb_te, umb_te).detach().cpu().numpy().astype(np.float64)

    if task_kind == "binary":
        te_probs = 1.0 / (1.0 + np.exp(-np.clip(te_logits, -20.0, 20.0)))
        if best_val_pred is not None:
            slope, inter = _fit_platt_calibrator(best_val_pred, y_val)
            te_probs = _apply_platt(te_probs, slope, inter)
        return te_probs
    return te_logits


# ---------------------------------------------------------------------------
# Evaluation Metrics & Bootstrap CIs
# ---------------------------------------------------------------------------

def bootstrap_binary_metrics(y_true: np.ndarray, probs: np.ndarray, n_boot: int = 500, seed: int = 42) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    out: dict[str, Any] = {
        "n_patients": int(len(yt)),
        "n_pos": int(np.sum(yt == 1)),
        "n_neg": int(np.sum(yt == 0)),
        "auroc": None,
        "auroc_ci95_low": None,
        "auroc_ci95_high": None,
        "auprc": None,
        "balanced_accuracy": None,
        "brier_score": round(float(brier_score_loss(yt, yp)), 4) if len(yt) > 0 else None,
        "cal_slope": None,
        "cal_intercept": None,
        "dca_mean_net_benefit": None,
        "dca_nb_at_0.5": None,
        "dca_gain_over_all_at_0.5": None,
    }
    if len(yt) < 4 or len(np.unique(yt)) < 2:
        return out
    auroc = float(roc_auc_score(yt, yp))
    auprc = float(average_precision_score(yt, yp))
    bal_acc = float(balanced_accuracy_score(yt, (yp >= 0.5).astype(int)))
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(yt), size=len(yt))
        if len(np.unique(yt[idx])) >= 2:
            boots.append(float(roc_auc_score(yt[idx], yp[idx])))
    out.update({
        "auroc": round(auroc, 4),
        "auroc_ci95_low": round(float(np.percentile(boots, 2.5)), 4) if boots else None,
        "auroc_ci95_high": round(float(np.percentile(boots, 97.5)), 4) if boots else None,
        "auprc": round(auprc, 4),
        "balanced_accuracy": round(bal_acc, 4),
    })
    out.update(compute_calibration_metrics(yt, yp))
    out.update(compute_dca_net_benefit(yt, yp))
    return out


def bootstrap_survival_metrics(
    times: np.ndarray, events: np.ndarray, risks: np.ndarray, diseases: np.ndarray, cohorts: np.ndarray,
    n_boot: int = 500, seed: int = 42,
) -> dict[str, Any]:
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int64)
    r = np.asarray(risks, dtype=np.float64)
    d = np.asarray([str(x) for x in diseases])
    c = np.asarray([str(x) for x in cohorts])
    overall_c = harrell_c_index(t, e, r)
    dis_c = stratified_harrell_c_index(t, e, r, d)
    coh_c = stratified_harrell_c_index(t, e, r, c)
    rng = np.random.default_rng(seed)
    b_dis: list[float] = []
    b_ov: list[float] = []
    if len(t) >= 6 and int(np.sum(e == 1)) >= 2:
        for _ in range(n_boot):
            idx = rng.integers(0, len(t), size=len(t))
            cv = stratified_harrell_c_index(t[idx], e[idx], r[idx], d[idx])
            if not math.isnan(cv):
                b_dis.append(cv)
            ov = harrell_c_index(t[idx], e[idx], r[idx])
            if not math.isnan(ov):
                b_ov.append(ov)
    return {
        "n_patients": int(len(t)),
        "n_events": int(np.sum(e == 1)),
        "harrell_c_index": round(overall_c, 4) if not math.isnan(overall_c) else None,
        "harrell_c_ci95_low": round(float(np.percentile(b_ov, 2.5)), 4) if b_ov else None,
        "harrell_c_ci95_high": round(float(np.percentile(b_ov, 97.5)), 4) if b_ov else None,
        "disease_stratified_c_index": round(dis_c, 4) if not math.isnan(dis_c) else None,
        "disease_stratified_c_ci95_low": round(float(np.percentile(b_dis, 2.5)), 4) if b_dis else None,
        "disease_stratified_c_ci95_high": round(float(np.percentile(b_dis, 97.5)), 4) if b_dis else None,
        "cohort_stratified_c_index": round(coh_c, 4) if not math.isnan(coh_c) else None,
    }


# ---------------------------------------------------------------------------
# Core LOCO Runner for Baseline Endpoints & Landmark Dynamic Survival
# ---------------------------------------------------------------------------

def run_baseline_endpoint_loco(
    endpoint_name: str,
    task_kind: str,  # "binary" or "survival"
    folds: list[dict[str, Any]],
    pat_df: pd.DataFrame,
    X_s1: np.ndarray,
    X_s2: np.ndarray | None,
    emb_map: dict[str, dict[str, np.ndarray]] | None,
    emb_dim: int,
    label_col: str,
    time_col: str | None,
    event_col: str | None,
    sft_exposed_cohorts: set[str],
    pca_k: int,
    mil_epochs: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Runs all 3-stream ablation models under strict LOCO CV with dynamic blindness verification."""
    pid_to_idx = {str(pid): i for i, pid in enumerate(pat_df["patient_id"].astype(str))}
    has_s2 = X_s2 is not None and X_s2.shape[1] > 0
    has_s3 = emb_map is not None and emb_dim > 0

    # Assemble per-patient mean Stream-3 embedding vectors (t_mean || tum_mean)
    X_s3_mean: np.ndarray | None = None
    bag_objs: list[dict[str, np.ndarray]] | None = None
    if has_s3 and emb_map is not None:
        empty_bag = {
            "t_emb": np.zeros((0, emb_dim), dtype=np.float32),
            "tum_emb": np.zeros((0, emb_dim), dtype=np.float32),
            "t_mean": np.zeros((emb_dim,), dtype=np.float32),
            "tum_mean": np.zeros((emb_dim,), dtype=np.float32),
        }
        bag_objs = []
        s3_rows = []
        for bid in pat_df["primary_bag_id"].fillna("").astype(str):
            b = emb_map.get(bid, empty_bag)
            bag_objs.append(b)
            s3_rows.append(np.concatenate([b["t_mean"], b["tum_mean"]], axis=0))
        X_s3_mean = np.stack(s3_rows, axis=0).astype(np.float32)

    X_s12 = np.concatenate([X_s1, X_s2], axis=1) if (has_s2 and X_s2 is not None) else None

    model_specs: list[tuple[str, str, str]] = [
        # (model_name, feature_mode, learner)
        ("Stream1_Composition_LinearCox", "s1", "linear"),
        ("Stream1_Composition_GBDT", "s1", "gbdt"),
    ]
    if has_s2:
        model_specs.extend([
            ("Stream2_VirtualDelta_Only", "s2", "linear"),
            ("Stream1_2_Comp_VirtualDelta_LinearCox", "s12", "linear"),
            ("Stream1_2_Comp_VirtualDelta_GBDT", "s12", "gbdt"),
        ])
    if has_s3:
        fm = "s123" if has_s2 else "s13"
        model_specs.extend([
            ("Stream1_2_3_Full_LinearCox" if has_s2 else "Stream1_3_Comp_Emb_LinearCox", fm, "linear"),
            ("Stream1_2_3_Full_GBDT" if has_s2 else "Stream1_3_Comp_Emb_GBDT", fm, "gbdt"),
            ("ThreeStream_Dual_Attention_MIL" if has_s2 else "TwoStream_Dual_Attention_MIL", fm, "mil"),
        ])

    oof_rows: list[dict[str, Any]] = []
    per_cohort_rows: list[dict[str, Any]] = []

    for f_idx, fold in enumerate(folds):
        test_cohort = str(fold["test_cohort"])
        blind_flag = bool(fold["blind_external_loco"])
        if blind_flag and test_cohort in sft_exposed_cohorts:
            raise RuntimeError(
                f"BLINDNESS VIOLATION: fold {fold['fold_id']} ({test_cohort}) marked blind_external_loco=True "
                f"but appears in SFT train/val!"
            )

        tr_idx = [pid_to_idx[p] for p in fold["train_patients"] if p in pid_to_idx]
        va_idx = [pid_to_idx[p] for p in fold["val_patients"] if p in pid_to_idx]
        te_idx = [pid_to_idx[p] for p in fold["test_patients"] if p in pid_to_idx]
        if len(tr_idx) < 4 or len(va_idx) < 2 or len(te_idx) < 1:
            continue

        # Assert strict disjointness of train / val / test patients AND loco_groups
        assert set(tr_idx).isdisjoint(set(va_idx)) and set(tr_idx).isdisjoint(set(te_idx)) and set(va_idx).isdisjoint(set(te_idx))
        te_grp = str(fold["loco_group"])
        tr_grps = set(pat_df.iloc[tr_idx + va_idx]["loco_group"].astype(str))
        assert te_grp not in tr_grps, f"LOCO group leakage: {te_grp} present in train/val of fold {fold['fold_id']}"

        if task_kind == "binary":
            y_fit = pat_df.iloc[tr_idx][label_col].to_numpy(dtype=np.int64)
            y_val = pat_df.iloc[va_idx][label_col].to_numpy(dtype=np.int64)
            y_te = pat_df.iloc[te_idx][label_col].to_numpy(dtype=np.int64)
            t_fit = e_fit = t_val = e_val = t_te = e_te = None
            s_fit = s_val = s_te = None
        else:
            assert time_col is not None and event_col is not None
            y_fit = y_val = y_te = np.zeros(1, dtype=np.int64)
            t_fit = pd.to_numeric(pat_df.iloc[tr_idx][time_col], errors="coerce").to_numpy(dtype=np.float64)
            e_fit = pat_df.iloc[tr_idx][event_col].to_numpy(dtype=np.int64)
            s_fit = pat_df.iloc[tr_idx]["disease"].astype(str).tolist()
            t_val = pd.to_numeric(pat_df.iloc[va_idx][time_col], errors="coerce").to_numpy(dtype=np.float64)
            e_val = pat_df.iloc[va_idx][event_col].to_numpy(dtype=np.int64)
            s_val = pat_df.iloc[va_idx]["disease"].astype(str).tolist()
            t_te = pd.to_numeric(pat_df.iloc[te_idx][time_col], errors="coerce").to_numpy(dtype=np.float64)
            e_te = pat_df.iloc[te_idx][event_col].to_numpy(dtype=np.int64)
            s_te = pat_df.iloc[te_idx]["disease"].astype(str).tolist()

        for m_name, fmode, learner in model_specs:
            # Strict two-stage preprocessing:
            # 1. For inner-val selection: fit strictly on tr_idx -> transform va_idx
            # 2. For test prediction: for linear/gbdt refit on tr+va; for MIL early-stopped on val, transform test with tr scaler!
            if fmode == "s1":
                X_raw = X_s1
                use_emb = False
            elif fmode == "s2":
                assert X_s2 is not None
                X_raw = X_s2
                use_emb = False
            elif fmode == "s12":
                assert X_s12 is not None
                X_raw = X_s12
                use_emb = False
            elif fmode == "s13":
                X_raw = X_s1
                use_emb = True
            else:
                assert X_s12 is not None
                X_raw = X_s12
                use_emb = True

            emb_f = X_s3_mean[tr_idx] if (use_emb and learner != "mil" and X_s3_mean is not None) else None
            emb_v = X_s3_mean[va_idx] if (use_emb and learner != "mil" and X_s3_mean is not None) else None
            emb_te = X_s3_mean[te_idx] if (use_emb and learner != "mil" and X_s3_mean is not None) else None

            Xf_p, Xv_p = fit_preprocess_strict(X_raw[tr_idx], X_raw[va_idx], emb_f, emb_v, pca_k=pca_k, seed=seed + f_idx)
            # Test transformed strictly with fit-only stats for MIL (which keeps val separate for early stopping),
            # or with fit+val stats when refitting linear/GBDT on fit+val.
            _, Xte_from_fit = fit_preprocess_strict(X_raw[tr_idx], X_raw[te_idx], emb_f, emb_te, pca_k=pca_k, seed=seed + f_idx)

            if learner in ("linear", "gbdt"):
                # Prepare strict (tr+va) -> test transform for final refit
                trva_idx = tr_idx + va_idx
                emb_tv = X_s3_mean[trva_idx] if (use_emb and X_s3_mean is not None) else None
                Xtv_p, Xte_p = fit_preprocess_strict(X_raw[trva_idx], X_raw[te_idx], emb_tv, emb_te, pca_k=pca_k, seed=seed + f_idx)
                if task_kind == "binary":
                    if learner == "linear":
                        preds = fit_predict_binary_logreg(Xf_p, y_fit, Xv_p, y_val, Xtv_p, Xte_p, seed=seed + f_idx)
                    else:
                        preds = fit_predict_binary_gbdt(Xf_p, y_fit, Xv_p, y_val, Xtv_p, Xte_p, seed=seed + f_idx)
                else:
                    assert t_fit is not None and e_fit is not None and s_fit is not None
                    assert t_val is not None and e_val is not None and s_val is not None
                    if learner == "linear":
                        preds = fit_predict_survival_cox(Xf_p, t_fit, e_fit, s_fit, Xv_p, t_val, e_val, s_val, Xtv_p, Xte_p, seed=seed + f_idx)
                    else:
                        preds = fit_predict_survival_gbdt(Xf_p, t_fit, e_fit, s_fit, Xv_p, t_val, e_val, s_val, Xtv_p, Xte_p, seed=seed + f_idx)
            else:
                assert bag_objs is not None
                preds = fit_predict_tristream_mil(
                    task_kind=task_kind,
                    X_fit=Xf_p, X_val=Xv_p, X_test=Xte_from_fit,
                    bags_fit=[bag_objs[i] for i in tr_idx],
                    bags_val=[bag_objs[i] for i in va_idx],
                    bags_test=[bag_objs[i] for i in te_idx],
                    y_fit=y_fit, y_val=y_val,
                    t_fit=t_fit, e_fit=e_fit, s_fit=s_fit,
                    t_val=t_val, e_val=e_val, s_val=s_val,
                    emb_dim=emb_dim,
                    epochs=mil_epochs,
                    seed=seed + f_idx,
                )

            for local_i, g_i in enumerate(te_idx):
                prow = pat_df.iloc[g_i]
                oof_rows.append({
                    "endpoint": endpoint_name,
                    "task_kind": task_kind,
                    "model": m_name,
                    "fold_id": str(fold["fold_id"]),
                    "cohort_id": test_cohort,
                    "disease": str(prow["disease"]),
                    "car_target": str(prow["car_target"]),
                    "primary_branch": str(prow.get("primary_branch", "unknown")),
                    "blind_external_loco": blind_flag,
                    "patient_id": str(prow["patient_id"]),
                    "y_true": int(y_te[local_i]) if task_kind == "binary" else None,
                    "surv_time": float(t_te[local_i]) if (task_kind == "survival" and t_te is not None) else None,
                    "surv_event": int(e_te[local_i]) if (task_kind == "survival" and e_te is not None) else None,
                    "pred": float(preds[local_i]),
                })

            # Per-cohort fold summary row
            if task_kind == "binary":
                m_coh = bootstrap_binary_metrics(y_te, preds, n_boot=100, seed=seed + f_idx)
            else:
                assert t_te is not None and e_te is not None and s_te is not None
                m_coh = bootstrap_survival_metrics(t_te, e_te, preds, np.asarray(s_te), np.asarray([test_cohort] * len(te_idx)), n_boot=100, seed=seed + f_idx)
            per_cohort_rows.append({
                "endpoint": endpoint_name,
                "task_kind": task_kind,
                "model": m_name,
                "cohort_id": test_cohort,
                "disease": str(fold.get("disease", "unknown")),
                "blind_external_loco": blind_flag,
                **m_coh,
            })

    # Aggregate OOF summaries by scope (BLIND_EXTERNAL_LOCO_OOF vs POOLED_ALL_LOCO_OOF)
    oof_df = pd.DataFrame(oof_rows)
    summary_rows: list[dict[str, Any]] = []
    if oof_df.empty:
        return summary_rows, per_cohort_rows, oof_rows

    for m_name in [ms[0] for ms in model_specs]:
        msub = oof_df[oof_df["model"] == m_name]
        is_blind = msub["blind_external_loco"] == True
        is_new_v31 = msub["cohort_id"].astype(str).isin(V3_1_ALL_NEW_CLINICAL_COHORTS)
        for scope_name, mask in (
            ("BLIND_V2_MATCHED_LOCO_OOF", is_blind & (~is_new_v31)),
            ("BLIND_NEW_V3_1_LOCO_OOF", is_blind & is_new_v31),
            ("BLIND_EXTERNAL_LOCO_OOF", is_blind),
            ("POOLED_ALL_LOCO_OOF", pd.Series(True, index=msub.index)),
        ):
            sub = msub[mask]
            if sub.empty:
                continue
            if task_kind == "binary":
                metrics = bootstrap_binary_metrics(
                    sub["y_true"].to_numpy(dtype=np.int64),
                    sub["pred"].to_numpy(dtype=np.float64),
                    n_boot=500,
                    seed=seed,
                )
            else:
                metrics = bootstrap_survival_metrics(
                    sub["surv_time"].to_numpy(dtype=np.float64),
                    sub["surv_event"].to_numpy(dtype=np.int64),
                    sub["pred"].to_numpy(dtype=np.float64),
                    sub["disease"].to_numpy(),
                    sub["cohort_id"].to_numpy(),
                    n_boot=500,
                    seed=seed,
                )
            summary_rows.append({
                "endpoint": endpoint_name,
                "task_kind": task_kind,
                "scope": scope_name,
                "model": m_name,
                "n_cohorts": int(sub["cohort_id"].nunique()),
                **metrics,
            })

    return summary_rows, per_cohort_rows, oof_rows


def run_landmark_dynamic_comparison(
    lm_df: pd.DataFrame,
    lm_folds_payload: dict[str, Any],
    stream1_cols: list[str],
    s2_map: dict[str, np.ndarray] | None,
    s2_dim: int,
    sft_exposed_cohorts: set[str],
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluates Baseline-Only vs Landmark-Updated (base + delta_obs) on IDENTICAL immortal-time-guarded patients."""
    summary_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    if lm_df.empty or "by_landmark" not in lm_folds_payload:
        return summary_rows, oof_rows

    for lm_tp in ("early_post", "d28"):
        tp_block = lm_folds_payload["by_landmark"].get(lm_tp, {})
        tp_df = lm_df[lm_df["landmark_timepoint"].astype(str) == lm_tp].reset_index(drop=True)
        if tp_df.empty:
            continue

        base_cols = [f"base_{c}" for c in stream1_cols if f"base_{c}" in tp_df.columns]
        delta_cols = [f"delta_obs_{c}" for c in stream1_cols if f"delta_obs_{c}" in tp_df.columns]
        if not base_cols or not delta_cols:
            continue

        # Base feature matrix + same_compartment indicator
        X_base = tp_df[base_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        same_c = tp_df["same_compartment_pair"].astype(bool).to_numpy(dtype=np.float32).reshape(-1, 1)
        X_base_aug = np.concatenate([X_base, same_c], axis=1)
        X_delta = tp_df[delta_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)

        X_s2_lm: np.ndarray | None = None
        if s2_map is not None and s2_dim > 0 and "primary_bag_id" in tp_df.columns:
            z = np.zeros((s2_dim,), dtype=np.float32)
            X_s2_lm = np.stack([s2_map.get(str(b), z) for b in tp_df["primary_bag_id"].fillna("").astype(str)], axis=0)

        feature_arms: list[tuple[str, np.ndarray]] = [
            ("Landmark_Baseline_Only", X_base_aug),
            ("Landmark_Baseline_Plus_ObsDelta", np.concatenate([X_base_aug, X_delta], axis=1)),
        ]
        if X_s2_lm is not None:
            feature_arms.append(("Landmark_Baseline_Plus_VirtualDelta", np.concatenate([X_base_aug, X_s2_lm], axis=1)))
            feature_arms.append(("Landmark_Full_Base_Virtual_ObsDelta", np.concatenate([X_base_aug, X_s2_lm, X_delta], axis=1)))

        pid_to_idx = {str(p): i for i, p in enumerate(tp_df["patient_id"].astype(str))}

        for ep_key, task_kind in (("responder_folds", "binary"), ("survival_folds", "survival")):
            folds = tp_block.get(ep_key, {}).get("folds", [])
            if not folds:
                continue
            ep_label = f"landmark_{lm_tp}_{'responder' if task_kind == 'binary' else 'survival'}"

            # Double-assert Immortal-Time Bias Guard for every survival fold patient!
            if task_kind == "survival":
                for fold in folds:
                    for pid in fold["train_patients"] + fold["val_patients"] + fold["test_patients"]:
                        if pid in pid_to_idx:
                            row = tp_df.iloc[pid_to_idx[pid]]
                            assert bool(row["landmark_eligible_primary"]), f"Immortal-time violation: ineligible {pid}"
                            assert float(row["primary_surv_months_post_lm"]) > 0.0, f"Non-positive post-landmark time for {pid}"

            arm_oof: dict[str, list[dict[str, Any]]] = {}
            for arm_name, X_mat in feature_arms:
                for learner in ("LinearCox", "GBDT"):
                    m_name = f"{arm_name}_{learner}"
                    arm_oof[m_name] = []
                    for f_idx, fold in enumerate(folds):
                        test_c = str(fold["test_cohort"])
                        blind_flag = bool(fold["blind_external_loco"])
                        if blind_flag and test_c in sft_exposed_cohorts:
                            raise RuntimeError(f"Landmark blindness violation in {test_c}")
                        tr_i = [pid_to_idx[p] for p in fold["train_patients"] if p in pid_to_idx]
                        va_i = [pid_to_idx[p] for p in fold["val_patients"] if p in pid_to_idx]
                        te_i = [pid_to_idx[p] for p in fold["test_patients"] if p in pid_to_idx]
                        if len(tr_i) < 4 or len(va_i) < 2 or len(te_i) < 1:
                            continue

                        Xf, Xv = fit_preprocess_strict(X_mat[tr_i], X_mat[va_i], seed=seed + f_idx)
                        Xtv, Xte = fit_preprocess_strict(X_mat[tr_i + va_i], X_mat[te_i], seed=seed + f_idx)

                        if task_kind == "binary":
                            yf = tp_df.iloc[tr_i]["responder_binary"].to_numpy(dtype=np.int64)
                            yv = tp_df.iloc[va_i]["responder_binary"].to_numpy(dtype=np.int64)
                            yte = tp_df.iloc[te_i]["responder_binary"].to_numpy(dtype=np.int64)
                            if learner == "LinearCox":
                                preds = fit_predict_binary_logreg(Xf, yf, Xv, yv, Xtv, Xte, seed=seed + f_idx)
                            else:
                                preds = fit_predict_binary_gbdt(Xf, yf, Xv, yv, Xtv, Xte, seed=seed + f_idx)
                            for li, gi in enumerate(te_i):
                                prow = tp_df.iloc[gi]
                                r_o = {
                                    "endpoint": ep_label, "landmark_timepoint": lm_tp, "task_kind": task_kind,
                                    "model": m_name, "cohort_id": test_c, "disease": str(prow["disease"]),
                                    "blind_external_loco": blind_flag, "patient_id": str(prow["patient_id"]),
                                    "y_true": int(yte[li]), "surv_time": None, "surv_event": None, "pred": float(preds[li]),
                                }
                                arm_oof[m_name].append(r_o)
                                oof_rows.append(r_o)
                        else:
                            tf = pd.to_numeric(tp_df.iloc[tr_i]["primary_surv_months_post_lm"], errors="coerce").to_numpy(dtype=np.float64)
                            ef = tp_df.iloc[tr_i]["primary_surv_event_post_lm"].to_numpy(dtype=np.int64)
                            sf = tp_df.iloc[tr_i]["disease"].astype(str).tolist()
                            tv = pd.to_numeric(tp_df.iloc[va_i]["primary_surv_months_post_lm"], errors="coerce").to_numpy(dtype=np.float64)
                            ev = tp_df.iloc[va_i]["primary_surv_event_post_lm"].to_numpy(dtype=np.int64)
                            sv = tp_df.iloc[va_i]["disease"].astype(str).tolist()
                            tte = pd.to_numeric(tp_df.iloc[te_i]["primary_surv_months_post_lm"], errors="coerce").to_numpy(dtype=np.float64)
                            ete = tp_df.iloc[te_i]["primary_surv_event_post_lm"].to_numpy(dtype=np.int64)
                            if learner == "LinearCox":
                                preds = fit_predict_survival_cox(Xf, tf, ef, sf, Xv, tv, ev, sv, Xtv, Xte, seed=seed + f_idx)
                            else:
                                preds = fit_predict_survival_gbdt(Xf, tf, ef, sf, Xv, tv, ev, sv, Xtv, Xte, seed=seed + f_idx)
                            for li, gi in enumerate(te_i):
                                prow = tp_df.iloc[gi]
                                r_o = {
                                    "endpoint": ep_label, "landmark_timepoint": lm_tp, "task_kind": task_kind,
                                    "model": m_name, "cohort_id": test_c, "disease": str(prow["disease"]),
                                    "blind_external_loco": blind_flag, "patient_id": str(prow["patient_id"]),
                                    "y_true": None, "surv_time": float(tte[li]), "surv_event": int(ete[li]), "pred": float(preds[li]),
                                }
                                arm_oof[m_name].append(r_o)
                                oof_rows.append(r_o)

            for m_name, rows_m in arm_oof.items():
                if not rows_m:
                    continue
                mdf = pd.DataFrame(rows_m)
                is_blind_lm = mdf["blind_external_loco"] == True
                is_new_v31_lm = mdf["cohort_id"].astype(str).isin(V3_1_ALL_NEW_CLINICAL_COHORTS)
                for scope_name, mask in (
                    ("BLIND_V2_MATCHED_LOCO_OOF", is_blind_lm & (~is_new_v31_lm)),
                    ("BLIND_NEW_V3_1_LOCO_OOF", is_blind_lm & is_new_v31_lm),
                    ("BLIND_EXTERNAL_LOCO_OOF", is_blind_lm),
                    ("POOLED_ALL_LOCO_OOF", pd.Series(True, index=mdf.index)),
                ):
                    sub = mdf[mask]
                    if sub.empty:
                        continue
                    if task_kind == "binary":
                        met = bootstrap_binary_metrics(sub["y_true"].to_numpy(dtype=np.int64), sub["pred"].to_numpy(dtype=np.float64), n_boot=500, seed=seed)
                    else:
                        met = bootstrap_survival_metrics(
                            sub["surv_time"].to_numpy(dtype=np.float64),
                            sub["surv_event"].to_numpy(dtype=np.int64),
                            sub["pred"].to_numpy(dtype=np.float64),
                            sub["disease"].to_numpy(),
                            sub["cohort_id"].to_numpy(),
                            n_boot=500,
                            seed=seed,
                        )
                    summary_rows.append({
                        "endpoint": ep_label,
                        "landmark_timepoint": lm_tp,
                        "task_kind": task_kind,
                        "scope": scope_name,
                        "model": m_name,
                        "n_cohorts": int(sub["cohort_id"].nunique()),
                        **met,
                    })

    return summary_rows, oof_rows


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="CAR-CellGemma v3.1 P2: 102-Cohort 3-Stream Clinical Outcome, Survival & Landmark Predictor")
    ap.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)
    ap.add_argument("--corpus-dir", type=Path, default=Path("./workspace/v3_1/corpus"))
    ap.add_argument("--gene-vocab", type=Path, default=Path("./workspace/v3_1/data/processed/gene_vocab.json"))
    ap.add_argument("--dense-ckpt-dir", type=Path, default=None, help="Trained v3.1-Dense checkpoint dir for Stream-2 Δ_virtual")
    ap.add_argument("--stream3-lora-adapter", type=str, default=None, help="Optional v3.1 LoRA adapter for Stream-3 CellGemma embeddings")
    ap.add_argument("--skip-stream2", action="store_true", help="Skip Stream-2 virtual counterfactual simulation")
    ap.add_argument("--skip-stream3", action="store_true", help="Skip Stream-3 CellGemma bag embedding extraction")
    ap.add_argument("--output-dir", type=Path, default=Path("./workspace/v3_1/checkpoints/p2_tristream_survival_v3_1"))
    ap.add_argument("--pca-k", type=int, default=16)
    ap.add_argument("--mil-epochs", type=int, default=60)
    ap.add_argument("--max-prompt-tokens", type=int, default=2304)
    ap.add_argument("--embed-batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> int:
    t0 = time.perf_counter()
    args = parse_args()
    assert_rule0_safe_output_dir(args.output_dir)
    set_seed(args.seed)
    reset_cuda_peak_stats()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mil_dir = args.corpus_dir / "mil_v3"
    s1_meta = json.loads((mil_dir / "stream1_feature_names.json").read_text(encoding="utf-8"))
    stream1_cols: list[str] = list(s1_meta["feature_names"])
    pat_df = read_table_safe(mil_dir / "baseline_patients_v3")
    bag_records = load_jsonl(mil_dir / "baseline_bags_index_v3.jsonl")
    loco_payload = json.loads((mil_dir / "loco_folds_v3.json").read_text(encoding="utf-8"))
    genes, g2i, _, _ = load_gene_vocab(args.gene_vocab)

    # Runtime SFT exposure double-check
    sft_exposed = _get_sft_exposed_cohorts(args.corpus_dir / "sft")
    if not sft_exposed:
        sft_exposed = set(loco_payload.get("sft_exposed_cohorts", []))

    print(
        f"[P2-v3] Loaded {len(pat_df)} unique baseline patients, {len(bag_records)} typed bags, "
        f"{len(stream1_cols)} Stream-1 features, {len(sft_exposed)} SFT-exposed cohorts."
    )

    # Stream 1 matrix
    X_s1, s1_used_cols = build_stream1_dataframe(pat_df, stream1_cols, include_typed_branch_onehot=True)

    # Stream 2: v3-Dense Δ_virtual
    s2_map: dict[str, np.ndarray] | None = None
    s2_fnames: list[str] = []
    s2_prov: dict[str, Any] = {"enabled": False}
    X_s2: np.ndarray | None = None
    if (not args.skip_stream2) and args.dense_ckpt_dir is not None:
        s2_map, s2_fnames, s2_prov = extract_or_load_stream2_virtual_deltas(
            bag_records=bag_records,
            mil_dir=mil_dir,
            corpus_dir=args.corpus_dir,
            model_path=args.model_path,
            dense_ckpt_dir=args.dense_ckpt_dir,
            genes=genes,
            g2i=g2i,
            cache_path=args.output_dir / "stream2_virtual_deltas.npz",
            max_prompt_tokens=args.max_prompt_tokens,
        )
        s2_prov["enabled"] = True
        zero_s2 = np.zeros((len(s2_fnames),), dtype=np.float32)
        X_s2 = np.stack([s2_map.get(str(b), zero_s2) for b in pat_df["primary_bag_id"].fillna("").astype(str)], axis=0)

    # Stream 3: CellGemma bag embeddings
    emb_map: dict[str, dict[str, np.ndarray]] | None = None
    emb_dim = 0
    s3_prov: dict[str, Any] = {"enabled": False}
    if not args.skip_stream3:
        emb_map, emb_dim, s3_prov = extract_or_load_stream3_embeddings(
            bag_records=bag_records,
            mil_dir=mil_dir,
            corpus_dir=args.corpus_dir,
            model_path=args.model_path,
            lora_adapter=args.stream3_lora_adapter,
            cache_path=args.output_dir / "stream3_cellgemma_embeddings.npz",
            batch_size=args.embed_batch_size,
        )
        s3_prov["enabled"] = True

    all_summary: list[dict[str, Any]] = []
    all_per_cohort: list[dict[str, Any]] = []
    all_oof: list[dict[str, Any]] = []

    # Baseline Endpoints: responder_binary, cr_binary_granular, primary_survival
    endpoint_jobs = [
        ("responder_binary", "binary", loco_payload.get("responder_folds", {}).get("folds", []), "responder_binary", None, None),
        ("cr_binary_granular", "binary", loco_payload.get("cr_mm_folds", {}).get("folds", []), "cr_binary", None, None),
        ("primary_survival", "survival", loco_payload.get("survival_folds", {}).get("folds", []), "", "primary_surv_months", "primary_surv_event"),
    ]
    for ep_name, task_kind, folds, lbl_c, t_c, e_c in endpoint_jobs:
        if not folds:
            print(f"[P2-v3] Skipping {ep_name}: 0 LOCO folds.")
            continue
        print(f"[P2-v3] Evaluating {ep_name} ({task_kind}, {len(folds)} LOCO folds)...")
        s_rows, pc_rows, o_rows = run_baseline_endpoint_loco(
            endpoint_name=ep_name,
            task_kind=task_kind,
            folds=folds,
            pat_df=pat_df,
            X_s1=X_s1,
            X_s2=X_s2,
            emb_map=emb_map,
            emb_dim=emb_dim,
            label_col=lbl_c,
            time_col=t_c,
            event_col=e_c,
            sft_exposed_cohorts=sft_exposed,
            pca_k=args.pca_k,
            mil_epochs=args.mil_epochs,
            seed=args.seed,
        )
        all_summary.extend(s_rows)
        all_per_cohort.extend(pc_rows)
        all_oof.extend(o_rows)

    # Save baseline tables
    pd.DataFrame(all_summary).to_csv(args.output_dir / "baseline_loco_summary.csv", index=False)
    pd.DataFrame(all_per_cohort).to_csv(args.output_dir / "baseline_loco_per_cohort.csv", index=False)
    pd.DataFrame(all_oof).to_csv(args.output_dir / "oof_predictions_baseline.csv", index=False)

    # Landmark Dynamic Survival & Response Comparison
    lm_summary: list[dict[str, Any]] = []
    lm_oof: list[dict[str, Any]] = []
    lm_folds_p = mil_dir / "landmark_folds_v3.json"
    if lm_folds_p.is_file() and ((mil_dir / "landmark_dynamic_patients_v3.csv").is_file() or (mil_dir / "landmark_dynamic_patients_v3.parquet").is_file()):
        lm_df = read_table_safe(mil_dir / "landmark_dynamic_patients_v3")
        lm_folds_payload = json.loads(lm_folds_p.read_text(encoding="utf-8"))
        print(f"[P2-v3] Running Landmark Dynamic Survival & Response Comparison ({len(lm_df)} paired rows)...")
        lm_summary, lm_oof = run_landmark_dynamic_comparison(
            lm_df=lm_df,
            lm_folds_payload=lm_folds_payload,
            stream1_cols=stream1_cols,
            s2_map=s2_map,
            s2_dim=len(s2_fnames),
            sft_exposed_cohorts=sft_exposed,
            seed=args.seed + 101,
        )
    pd.DataFrame(lm_summary).to_csv(args.output_dir / "landmark_dynamic_loco_summary.csv", index=False)
    pd.DataFrame(lm_oof).to_csv(args.output_dir / "oof_predictions_landmark.csv", index=False)

    report = {
        "schema_version": "3.1.0",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "vram_stats_gb": get_vram_stats_gb(),
        "n_baseline_patients": int(len(pat_df)),
        "n_stream1_features_used": int(len(s1_used_cols)),
        "stream2_provenance": s2_prov,
        "stream3_provenance": s3_prov,
        "baseline_summary": all_summary,
        "landmark_summary": lm_summary,
    }
    (args.output_dir / "tristream_v3_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Compact console digest
    print("\n[P2-v3] === BASELINE LOCO SUMMARY ===")
    for row in all_summary:
        if row["task_kind"] == "binary":
            print(
                f"  {row['endpoint']:18s} | {row['scope']:23s} | {row['model']:38s} | "
                f"n={row['n_patients']:3d} | AUROC={row['auroc']} ({row['auroc_ci95_low']}-{row['auroc_ci95_high']}) | "
                f"AUPRC={row['auprc']} | Brier={row['brier_score']} | CalSlope={row['cal_slope']} | DCA@0.5={row['dca_nb_at_0.5']}"
            )
        else:
            print(
                f"  {row['endpoint']:18s} | {row['scope']:23s} | {row['model']:38s} | "
                f"n={row['n_patients']:3d} (ev={row['n_events']:2d}) | DisStratC={row['disease_stratified_c_index']} "
                f"({row['disease_stratified_c_ci95_low']}-{row['disease_stratified_c_ci95_high']}) | OverallC={row['harrell_c_index']}"
            )
    if lm_summary:
        print("\n[P2-v3] === LANDMARK DYNAMIC SUMMARY (IMMORTAL-TIME GUARDED) ===")
        for row in lm_summary:
            if row["task_kind"] == "binary":
                print(f"  {row['endpoint']:28s} | {row['scope']:23s} | {row['model']:42s} | n={row['n_patients']:3d} | AUROC={row['auroc']}")
            else:
                print(
                    f"  {row['endpoint']:28s} | {row['scope']:23s} | {row['model']:42s} | "
                    f"n={row['n_patients']:3d} (ev={row['n_events']:2d}) | DisStratC={row['disease_stratified_c_index']} | OverallC={row['harrell_c_index']}"
                )
    print(f"[P2-v3] COMPLETE ({report['elapsed_s']}s) -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
