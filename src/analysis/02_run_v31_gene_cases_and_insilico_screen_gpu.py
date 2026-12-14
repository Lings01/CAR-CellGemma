#!/usr/bin/env python3
"""GPU single-pass CAR-CellGemma v3.1 (p1a_dense_pure_v3_1/best_val_composite, 102 cohorts)
inference on RTX A6000 (~35s total) for:
  Part A (Fig. 3a-d): 8 exact held-out v3.1 showcase cases (gene-level predicted vs observed
                      + Top-20 DEGs vs v3.1 train-fitted 512-HVG Classical Ridge)
  Part B (Fig. 4a-c): 36-perturbation (+ NT_CTRL control) zero-shot in silico CAR-T genetic
                      & co-stimulatory engineering screen on blind clinical DLBCL infusion
                      baseline (GSE197268 Patient 28 / Patient 15).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import safetensors.torch
import torch
from peft import PeftModel
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "./workspace/v3_1/scripts/training_v3_1")
from car_cellgemma_utils_v3_1 import (  # noqa: E402
    GroupedRidgeSkipModel,
    SplitVectorStore,
    V3DenseResidualHead,
    encode_prompt_ids,
    extract_prompt_and_target,
    gemma4_shared_kv_context,
    get_decoder_backbone,
    get_text_config,
    install_gemma4_shared_kv_training_hook,
    load_gene_vocab,
)

OUT_DIR = Path(".")
DATA_DIR = OUT_DIR / "data_v31"
DATA_DIR.mkdir(parents=True, exist_ok=True)

V31 = Path("./workspace/v3_1")
MODEL_PATH = "./models/cellgemma-e4b"
CKPT_DIR = V31 / "checkpoints" / "p1a_dense_pure_v3_1" / "best_val_composite"
VOCAB_PATH = Path("./workspace/v2/data/processed/gene_vocab.json")
KG_PATH = Path(MODEL_PATH) / "kg_sentences.json"

SHOWCASE_IDS = [
    ("Axis1_CARMac_CD247", "test_unseen_perturbations.jsonl", "GSE289201__SC4IE__SC4IE__default__Myeloid_Macrophage__car_construct__CD247__default__bdb5c18a__mc1"),
    ("Axis1_Construct_CD40_41BBz", "test_unseen_perturbations.jsonl", "GSE262686__D17__G__T0__CD4_T__car_construct__CD40-41BB-z__T0__920ec101__pb0"),
    ("Axis1_InVivoKO_SOCS1", "test_unseen_perturbations.jsonl", "GSE302504__106__B0__CD4_T__crispr_ko__SOCS1__NA__ddcf565e__mc0"),
    ("Axis1_InVivoKO_ZC3H12A", "test_unseen_perturbations.jsonl", "GSE302504__106__B0__CD4_T__crispr_ko__ZC3H12A__NA__420e0a18__mc3"),
    ("Axis1_KI_ATF1", "test_unseen_perturbations.jsonl", "GSE232822__3__B0__stim_1__CAR_T__crispr_ki__ATF1__stim_1__5df5b18f__pb0"),
    ("Axis1_CRISPRa_FOXD2", "test_unseen_perturbations.jsonl", "GSE190604__P0__B0__CD8_T__crispr_a__FOXD2__NA__3d9353dd__mc3"),
    ("Axis3_BlindHCC_P9", "test_loco_clinical.jsonl", "GSE253352__P9__CAR_T__infusion_to_early_post__pb0"),
    ("Axis3_BlindAML_CLEAR5", "test_loco_clinical.jsonl", "GSE294601__CLEAR5__CAR_T__infusion_to_d28__mc3"),
    ("Axis3_BlindDLBCL_P15", "test_loco_clinical.jsonl", "GSE197268__PATIENT15__CAR_T__infusion_to_early_post__mc0"),
]

EXTENDED_PROGRAMS: dict[str, list[str]] = {
    "stem_memory": ["TCF7", "LEF1", "CCR7", "SELL", "IL7R", "BACH2", "BCL2", "CD27", "CD28", "FOXO1", "MYB"],
    "cytotoxicity": ["GZMB", "GZMA", "GZMH", "GZMK", "PRF1", "NKG7", "GNLY", "IFNG", "TNF", "FASLG", "CST7"],
    "exhaustion": ["PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX", "TOX2", "ENTPD1", "CTLA4", "LAYN", "PRDM1", "NR4A1", "NR4A2", "NR4A3", "BATF"],
    "nk_like_dysfunction": ["KLRC1", "KLRD1", "KLRB1", "FCGR3A", "NCAM1", "KIR2DL3", "TYROBP", "FCER1G", "ID3", "SOX4"],
    "proliferation": ["MKI67", "TOP2A", "CDK1", "PCNA", "UBE2C", "BIRC5", "STMN1", "CCNB2"],
    "glycolysis": ["HK2", "LDHA", "PKM", "ENO1", "GAPDH", "PGK1", "ALDOA", "PFKP", "SLC2A1", "SLC2A3"],
    "oxphos_mito": ["NDUFA4", "NDUFB8", "COX5A", "COX7C", "ATP5F1A", "ATP5MC1", "UQCRB", "SDHB", "PPARGC1A", "TFAM"],
    "ifn_response": ["ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1", "STAT1", "IRF7", "CXCL10", "B2M"],
}

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds transcriptionally "
    "to the perturbation under the stated experimental conditions. You are given the "
    "dataset-wide average prediction in 'Mean Global prediction:' and you need to predict "
    "the residual from that mean to the true final expression."
)


def top_k_gene_sentence(vec: np.ndarray, genes: list[str], k: int = 1000) -> str:
    pos = np.where(vec > 0)[0]
    if len(pos) == 0:
        return ""
    order = pos[np.argsort(-vec[pos])[:k]]
    return " ".join(genes[i] for i in order)


def find_records(sft_dir: Path, wanted: list[tuple[str, str, str]]) -> dict[str, dict[str, Any]]:
    by_file: dict[str, set[str]] = {}
    for _, fn, eid in wanted:
        by_file.setdefault(fn, set()).add(eid)
    found: dict[str, dict[str, Any]] = {}
    for fn, eids in by_file.items():
        with open(sft_dir / fn, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                eid = str(r["example_id"])
                if eid in eids:
                    found[eid] = r
                    if len(found) == sum(len(v) for v in by_file.values()):
                        return found
    return found


def fit_v31_ridge(sft_dir: Path, vs_train: SplitVectorStore) -> GroupedRidgeSkipModel:
    """Fit exact v3.1 train-only 512-HVG Classical Ridge residual baseline."""
    t0 = time.perf_counter()
    train_recs = []
    with open(sft_dir / "train.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r.get("is_replay", False):
                train_recs.append(r)
    ridge = GroupedRidgeSkipModel(hvg_k=512, alpha=100.0)
    ridge.fit_with_grouped_oof(train_recs, vs_train, n_splits=5, seed=42)
    print(f"[Ridge-v3.1] Fitted train-only 512-HVG Classical Ridge on {len(train_recs)} rows in {time.perf_counter()-t0:.1f}s", flush=True)
    return ridge


def load_v31_model_gpu():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dcfg = json.loads((CKPT_DIR / "dense_config.json").read_text(encoding="utf-8"))
    arch_mode = str(dcfg.get("arch_mode", "pure_neural"))
    use_v3_ctx = bool(dcfg.get("use_v3_context", True))
    max_prompt_tokens = int(dcfg.get("max_prompt_tokens", 3072))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    print(f"[Model-v3.1] Loading Gemma 4 E4B + v3.1 LoRA on {device} ({dtype}, arch_mode={arch_mode})...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=dtype, attn_implementation="sdpa",
        trust_remote_code=True, low_cpu_mem_usage=True,
    ).to(device)
    lora_p = CKPT_DIR / "lora_adapter"
    if lora_p.is_dir():
        model = PeftModel.from_pretrained(model, str(lora_p), is_trainable=False)
    model.eval()
    install_gemma4_shared_kv_training_hook(model)
    backbone = get_decoder_backbone(model)

    hidden_size = int(dcfg.get("hidden_size") or getattr(get_text_config(model.config), "hidden_size", 2560))
    head = V3DenseResidualHead(
        hidden_size=hidden_size,
        n_genes=int(dcfg.get("n_genes", 20273)),
        latent_dim=int(dcfg.get("latent_dim", 512)),
        expr_dim=int(dcfg.get("expr_dim", 384)),
        dropout=0.0,
        arch_mode=arch_mode,
    ).to(device=device, dtype=torch.float32)
    head.load_state_dict(safetensors.torch.load_file(str(CKPT_DIR / "dense_head.safetensors")), strict=True)
    head.eval()

    print(f"[Model-v3.1] Loaded on {device} in {time.perf_counter() - t0:.1f}s", flush=True)
    return device, tokenizer, model, backbone, head, use_v3_ctx, max_prompt_tokens


@torch.no_grad()
def predict_single_v31(device, tokenizer, model, backbone, head, prompt: str, ctrl: np.ndarray, base: np.ndarray, max_prompt_tokens: int):
    t0 = time.perf_counter()
    ids = encode_prompt_ids(tokenizer, prompt, max_prompt_tokens=max_prompt_tokens)
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    am = torch.ones_like(inp)
    with gemma4_shared_kv_context(model):
        out = backbone(input_ids=inp, attention_mask=am, past_key_values=None, use_cache=False, return_dict=True)
    xc_t = torch.from_numpy(ctrl.astype(np.float32)).unsqueeze(0).to(device)
    xb_t = torch.from_numpy(base.astype(np.float32)).unsqueeze(0).to(device)
    pred_res, _ = head(out.last_hidden_state.float(), am, xc_t, xb_t, ridge_skip=None)
    pred_np = pred_res[0].detach().cpu().numpy().astype(np.float32)
    dt = time.perf_counter() - t0
    return pred_np, dt


def main() -> None:
    genes, g2i, _hm, clean_mask = load_gene_vocab(VOCAB_PATH)
    kg = json.loads(KG_PATH.read_text(encoding="utf-8"))
    sft_dir = V31 / "corpus" / "sft"

    # Also check baseline patient for Fig 4 screen (GSE197268 PATIENT28 or PATIENT15)
    extra_check = [("ScreenBase_P28", "test_loco_clinical.jsonl", "GSE197268__PATIENT28__CAR_T__infusion_to_early_post__mc2")]
    recs = find_records(sft_dir, SHOWCASE_IDS + extra_check)
    print(f"[Part A] Found {len(recs)}/{len(SHOWCASE_IDS)+1} showcase/screen records", flush=True)

    vs_test = SplitVectorStore(V31 / "corpus" / "vectors", splits=["test_unseen_perturbations", "test_loco_clinical"])
    vs_train = SplitVectorStore(V31 / "corpus" / "vectors", splits=["train"])
    ridge_mdl = fit_v31_ridge(sft_dir, vs_train)

    device, tokenizer, model, backbone, head, use_v3_ctx, max_prompt_tokens = load_v31_model_gpu()

    # ---------- PART A: 9 Held-Out Gene-Level Showcase Cases ----------
    npz_payload: dict[str, Any] = {"genes": np.array(genes)}
    top20_rows = []
    summary_rows = []

    for tag, fn, eid in SHOWCASE_IDS:
        if eid not in recs:
            print(f"  WARN skipping missing {tag} ({eid})", flush=True)
            continue
        rec = recs[eid]
        ctrl, base, tgt, mask = vs_test.get(eid)
        prompt, _ = extract_prompt_and_target(rec, use_v3_context=use_v3_ctx)
        pred_res, dt = predict_single_v31(device, tokenizer, model, backbone, head, prompt, ctrl, base, max_prompt_tokens)
        ridge_res = ridge_mdl.predict_residual(rec, ctrl, base).astype(np.float32)

        r_true = (tgt - base).astype(np.float32)
        lfc_true = (tgt - ctrl).astype(np.float32)
        lfc_pred = (np.maximum(0.0, base + pred_res) - ctrl).astype(np.float32)
        lfc_ridge = (np.maximum(0.0, base + ridge_res) - ctrl).astype(np.float32)

        valid = mask.astype(bool) & clean_mask
        valid_idx = np.where(valid)[0]
        order_r = valid_idx[np.argsort(-np.abs(r_true[valid_idx]))]
        top512 = order_r[:512]
        top20 = order_r[:20]

        rho512 = float(stats.spearmanr(r_true[top512], pred_res[top512]).statistic)
        r512 = float(stats.pearsonr(r_true[top512], pred_res[top512]).statistic)
        rho512_ridge = float(stats.spearmanr(r_true[top512], ridge_res[top512]).statistic)
        lfc_r512 = float(stats.pearsonr(lfc_true[top512], lfc_pred[top512]).statistic)
        lfc_rho512 = float(stats.spearmanr(lfc_true[top512], lfc_pred[top512]).statistic)
        top20_dir = float(np.mean(np.sign(r_true[top20]) == np.sign(pred_res[top20])))
        top20_dir_ridge = float(np.mean(np.sign(r_true[top20]) == np.sign(ridge_res[top20])))

        print(f"  [{tag:28s}] dt={dt:.2f}s | res_rho512={rho512:.3f} (ridge={rho512_ridge:.3f}) | lfc_r512={lfc_r512:.3f} | top20={top20_dir:.2f} (ridge={top20_dir_ridge:.2f})", flush=True)
        summary_rows.append({
            "tag": tag, "example_id": eid, "cohort_id": rec.get("cohort_id"),
            "task_bucket": rec.get("task_bucket_v3"), "perturbation_name": rec.get("perturbation_name"),
            "res_spearman_512": rho512, "res_pearson_512": r512, "ridge_res_spearman_512": rho512_ridge,
            "lfc_pearson_512": lfc_r512, "lfc_spearman_512": lfc_rho512,
            "top20_dir": top20_dir, "ridge_top20_dir": top20_dir_ridge,
        })

        npz_payload[f"{tag}__top512_idx"] = top512.astype(np.int32)
        npz_payload[f"{tag}__r_true_512"] = r_true[top512]
        npz_payload[f"{tag}__r_pred_512"] = pred_res[top512]
        npz_payload[f"{tag}__r_ridge_512"] = ridge_res[top512]
        npz_payload[f"{tag}__lfc_true_512"] = lfc_true[top512]
        npz_payload[f"{tag}__lfc_pred_512"] = lfc_pred[top512]
        npz_payload[f"{tag}__lfc_ridge_512"] = lfc_ridge[top512]

        for rank, gi in enumerate(top20, 1):
            top20_rows.append({
                "tag": tag, "rank": rank, "gene": genes[gi],
                "r_true": float(r_true[gi]), "r_pred": float(pred_res[gi]), "r_ridge": float(ridge_res[gi]),
                "lfc_true": float(lfc_true[gi]), "lfc_pred": float(lfc_pred[gi]), "lfc_ridge": float(lfc_ridge[gi]),
            })

    np.savez_compressed(DATA_DIR / "fig3_gene_level_cases_v31.npz", **npz_payload)
    pd.DataFrame(top20_rows).to_csv(DATA_DIR / "fig3_top20_degs_v31.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(DATA_DIR / "fig3_showcase_summary_v31.csv", index=False)
    print("[Part A] Saved v3.1 gene-level showcase files!", flush=True)

    # ---------- PART B: 36-Perturbation In Silico CAR-T Engineering Screen (v3.1) ----------
    base_eid = "GSE197268__PATIENT28__CAR_T__infusion_to_early_post__mc2"
    if base_eid not in recs:
        base_eid = "GSE197268__PATIENT15__CAR_T__infusion_to_early_post__mc0"
    print(f"[Part B] Running 36-perturbation v3.1 in silico CAR-T screen on blind baseline {base_eid}...", flush=True)
    ctrl_cart, _, _, _ = vs_test.get(base_eid)
    md_json = json.loads((V31 / "corpus" / "mean_delta_global" / "car_perturb_t.json").read_text(encoding="utf-8"))
    md_map = md_json["mean_delta"] if (isinstance(md_json, dict) and "mean_delta" in md_json) else md_json
    md_vec = np.array([float(md_map.get(g, 0.0)) for g in genes], dtype=np.float32) if isinstance(md_map, dict) else np.asarray(md_map, dtype=np.float32)
    base_cart = np.maximum(0.0, ctrl_cart + md_vec).astype(np.float32)

    src_sent = top_k_gene_sentence(ctrl_cart, genes, 1000)
    mean_sent = top_k_gene_sentence(base_cart, genes, 1000)

    # Run NT_CTRL reference prompts (one for LOF, one for GOF, one neutral) to compute clean language-conditioned shift!
    ref_prompts = {
        "NT_CTRL_LOF": f"{PREAMBLE}\n\nGene knockdown: Non-targeting CRISPR control (no gene targeted)\n\nSource: {src_sent}\n\nMean Global prediction: {mean_sent}\nTarget: ",
        "NT_CTRL_GOF": f"{PREAMBLE}\n\nGene activation: Non-targeting CRISPRa control (no gene targeted)\n\nSource: {src_sent}\n\nMean Global prediction: {mean_sent}\nTarget: ",
    }
    ref_preds = {}
    for rk, rp in ref_prompts.items():
        ref_preds[rk], _ = predict_single_v31(device, tokenizer, model, backbone, head, rp, ctrl_cart, base_cart, max_prompt_tokens)

    panel: list[tuple[str, str, str]] = [
        ("PTPN2", "LOF", "CAR-T Enhancer (KO)"),
        ("SUV39H1", "LOF", "CAR-T Enhancer (KO)"),
        ("CD5", "LOF", "CAR-T Enhancer (KO)"),
        ("PRDM1", "LOF", "CAR-T Enhancer (KO)"),
        ("TOX", "LOF", "CAR-T Enhancer (KO)"),
        ("ID3", "LOF", "CAR-T Enhancer (KO)"),
        ("SOX4", "LOF", "CAR-T Enhancer (KO)"),
        ("NR4A1", "LOF", "CAR-T Enhancer (KO)"),
        ("CBLB", "LOF", "CAR-T Enhancer (KO)"),
        ("RASA2", "LOF", "CAR-T Enhancer (KO)"),
        ("ZC3H12A", "LOF", "CAR-T Enhancer (KO)"),
        ("TET2", "LOF", "CAR-T Enhancer (KO)"),
        ("DNMT3A", "LOF", "CAR-T Enhancer (KO)"),
        ("MED12", "LOF", "CAR-T Enhancer (KO)"),
        ("PDCD1", "LOF", "CAR-T Enhancer (KO)"),
        ("HAVCR2", "LOF", "CAR-T Enhancer (KO)"),
        ("LAG3", "LOF", "CAR-T Enhancer (KO)"),
        ("TIGIT", "LOF", "CAR-T Enhancer (KO)"),
        ("FOXO1", "GOF", "CAR-T Enhancer (GOF)"),
        ("TCF7", "GOF", "CAR-T Enhancer (GOF)"),
        ("JUN", "GOF", "CAR-T Enhancer (GOF)"),
        ("IL15", "GOF", "CAR-T Enhancer (GOF)"),
        ("BATF", "GOF", "CAR-T Enhancer (GOF)"),
        ("BCL6", "GOF", "CAR-T Enhancer (GOF)"),
        ("CD3D", "LOF", "TCR/Effector Control (KO)"),
        ("CD3E", "LOF", "TCR/Effector Control (KO)"),
        ("LCK", "LOF", "TCR/Effector Control (KO)"),
        ("LCP2", "LOF", "TCR/Effector Control (KO)"),
        ("ZAP70", "LOF", "TCR/Effector Control (KO)"),
        ("LAT", "LOF", "TCR/Effector Control (KO)"),
        ("PRF1", "LOF", "TCR/Effector Control (KO)"),
        ("GZMB", "LOF", "TCR/Effector Control (KO)"),
        ("4-1BBz", "CONSTRUCT", "CAR Co-Stimulation"),
        ("CD28z", "CONSTRUCT", "CAR Co-Stimulation"),
        ("CD40-41BB-z", "CONSTRUCT", "CAR Co-Stimulation"),
        ("CD40-CD28-z", "CONSTRUCT", "CAR Co-Stimulation"),
    ]

    key_markers = ["TCF7", "LEF1", "CCR7", "SELL", "IL7R", "FOXO1", "GZMB", "PRF1", "IFNG", "NKG7", "TOX", "PDCD1", "LAG3", "HAVCR2", "TIGIT", "MKI67", "LDHA", "ISG15"]
    screen_rows = []
    for idx_p, (target, mode, bio_cls) in enumerate(panel, 1):
        if mode == "LOF":
            kg_txt = kg.get(target, f"{target} gene")
            pert_header = f"Gene knockdown: {kg_txt}"
            rec_meta = {"task_type": "perturbation", "perturbation_type": "crispr_ko", "cell_type_coarse": "CAR_T", "car_target": "CD19"}
        elif mode == "GOF":
            kg_txt = kg.get(target, f"{target} gene")
            pert_header = f"Gene activation: {kg_txt}"
            rec_meta = {"task_type": "perturbation", "perturbation_type": "crispr_a", "cell_type_coarse": "CAR_T", "car_target": "CD19"}
        else:
            cd = "4-1BBz" if "41BB" in target or "4-1BB" in target else "CD28z"
            pert_header = f"Treatment: CAR construct (CD19-targeted CAR_T; construct: {target}; domain: {cd}; compartment: CAR_T; costim_domain: {cd}; compartment_type: in_vitro)"
            rec_meta = {"task_type": "perturbation", "perturbation_type": "car_construct", "cell_type_coarse": "CAR_T", "car_target": "CD19"}

        prompt = f"{PREAMBLE}\n\n{pert_header}\n\nSource: {src_sent}\n\nMean Global prediction: {mean_sent}\nTarget: "
        pred_res, dt = predict_single_v31(device, tokenizer, model, backbone, head, prompt, ctrl_cart, base_cart, max_prompt_tokens)
        ridge_res = ridge_mdl.predict_residual(rec_meta, ctrl_cart, base_cart).astype(np.float32)
        kg_delta = pred_res - ridge_res
        nt_delta = pred_res - ref_preds["NT_CTRL_LOF"]
        lfc_pred = np.maximum(0.0, base_cart + pred_res) - ctrl_cart

        row: dict[str, Any] = {
            "target": target, "mode": mode, "bio_class": bio_cls,
            "baseline_eid": base_eid,
            "pred_l2_norm": float(np.linalg.norm(pred_res)),
            "kg_l2_norm": float(np.linalg.norm(kg_delta)),
            "nt_l2_norm": float(np.linalg.norm(nt_delta)),
            "pred_rms_lfc": float(np.sqrt(np.mean(lfc_pred ** 2))),
        }
        for pname, plist in EXTENDED_PROGRAMS.items():
            idxs = [g2i[g] for g in plist if g in g2i]
            row[f"prog_raw_{pname}"] = float(np.mean(pred_res[idxs]))
            row[f"prog_lfc_{pname}"] = float(np.mean(lfc_pred[idxs]))
            row[f"prog_kg_{pname}"] = float(np.mean(kg_delta[idxs]))
            row[f"prog_nt_{pname}"] = float(np.mean(nt_delta[idxs]))
        for pref in ("raw", "lfc", "kg", "nt"):
            row[f"stem_minus_exh_{pref}"] = row[f"prog_{pref}_stem_memory"] - row[f"prog_{pref}_exhaustion"]
            row[f"cyto_minus_exh_{pref}"] = row[f"prog_{pref}_cytotoxicity"] - row[f"prog_{pref}_exhaustion"]
        for mg in key_markers:
            if mg in g2i:
                row[f"gene_raw_{mg}"] = float(pred_res[g2i[mg]])
                row[f"gene_kg_{mg}"] = float(kg_delta[g2i[mg]])
                row[f"gene_nt_{mg}"] = float(nt_delta[g2i[mg]])
        screen_rows.append(row)
        print(f"  [{idx_p:02d}/{len(panel)}] {target:12s} ({mode:9s}) dt={dt:.2f}s | raw_stem-exh={row['stem_minus_exh_raw']:+.4f} | nt_stem-exh={row['stem_minus_exh_nt']:+.4f} | raw_stem={row['prog_raw_stem_memory']:+.4f}", flush=True)

    sdf = pd.DataFrame(screen_rows)
    sdf.to_csv(DATA_DIR / "fig4_insilico_screen_v31.csv", index=False)
    print(f"[Part B] Saved fig4_insilico_screen_v31.csv ({len(sdf)} perturbations)", flush=True)

    enh = sdf[sdf["bio_class"] == "CAR-T Enhancer (KO)"]
    ctl = sdf[sdf["bio_class"] == "TCR/Effector Control (KO)"]
    for col in [
        "prog_raw_stem_memory", "stem_minus_exh_raw", "cyto_minus_exh_raw", "prog_raw_exhaustion",
        "prog_nt_stem_memory", "stem_minus_exh_nt", "prog_kg_stem_memory", "stem_minus_exh_kg",
    ]:
        _, p = stats.mannwhitneyu(enh[col], ctl[col], alternative="two-sided")
        print(f"  v3.1 KO Enhancer vs Control [{col:22s}]: enh_med={enh[col].median():+.4f} vs ctl_med={ctl[col].median():+.4f}, MW p={p:.4f}", flush=True)


if __name__ == "__main__":
    main()
