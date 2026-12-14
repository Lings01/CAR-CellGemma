#!/usr/bin/env python3
"""Minimal single-GPU inference example for CAR-CellGemma.

Predicts a continuous 20,273-gene residual expression vector in a single forward
pass (~0.71 s per perturbation, 21.75 GiB peak VRAM in bfloat16) by pairing
base `google/cellgemma-e4b` with the CAR-CellGemma shared-KV LoRA adapter and
bounded FiLM continuous residual head (`Rongsong/CAR-CellGemma`).

Example:
    python src/inference/predict_perturbation.py \\
        --base-model google/cellgemma-e4b \\
        --checkpoint Rongsong/CAR-CellGemma \\
        --perturbation "FOXO1 overexpression (CRISPRa/OE) in human CAR-T cells" \\
        --x-ctrl baseline_log1p.npy \\
        --x-base domain_prior_log1p.npy \\
        --out predicted_residual.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "training"))

from car_cellgemma_utils_v3_1 import (  # noqa: E402
    V3DenseResidualHead,
    build_cellgemma_prompt,
    encode_prompt_ids,
    gemma4_shared_kv_context,
    get_decoder_backbone,
    install_gemma4_shared_kv_training_hook,
    top_genes_sentence,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-pass continuous perturbation inference with CAR-CellGemma.")
    p.add_argument(
        "--base-model",
        default="google/cellgemma-e4b",
        help="Local path or Hugging Face ID for base CellGemma-E4B (default: google/cellgemma-e4b).",
    )
    p.add_argument(
        "--checkpoint",
        default="Rongsong/CAR-CellGemma",
        help="Local directory or Hugging Face repo ID containing lora_adapter/, dense_head.safetensors, and dense_config.json.",
    )
    p.add_argument(
        "--vocab",
        default=str(REPO_ROOT / "data" / "gene_vocab.json"),
        help="Path to 20,273-gene vocabulary JSON (falls back to checkpoint/gene_vocab.json if absent).",
    )
    p.add_argument("--perturbation", required=True, help="Natural-language perturbation or CAR construct description.")
    p.add_argument("--x-ctrl", required=True, help="Path to control/baseline log(1+x) vector (.npy, shape [20273]).")
    p.add_argument("--x-base", required=True, help="Path to perturbation-domain mean prior vector (.npy, shape [20273]).")
    p.add_argument("--max-prompt-tokens", type=int, default=2560, help="Right-truncation prompt token budget.")
    p.add_argument("--out", required=True, help="Output .npz path for r_hat, x_pred, delta_log1p, and h_ctx.")
    return p.parse_args()


def resolve_checkpoint_dir(ckpt: str) -> Path:
    local = Path(ckpt)
    if local.exists():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=ckpt))


@torch.no_grad()
def main() -> None:
    args = parse_args()
    ckpt_dir = resolve_checkpoint_dir(args.checkpoint)

    vocab_path = Path(args.vocab)
    if not vocab_path.exists():
        vocab_path = ckpt_dir / "gene_vocab.json"
    vocab_raw = json.loads(vocab_path.read_text(encoding="utf-8"))
    genes = vocab_raw["genes"] if isinstance(vocab_raw, dict) and "genes" in vocab_raw else vocab_raw

    x_ctrl = np.load(args.x_ctrl).astype(np.float32).reshape(-1)
    x_base = np.load(args.x_base).astype(np.float32).reshape(-1)
    if x_ctrl.shape != (len(genes),) or x_base.shape != (len(genes),):
        raise ValueError(
            f"Expected expression vectors of length {len(genes)}, got {x_ctrl.shape} and {x_base.shape}."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir / "lora_adapter")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=dtype, device_map={"": device}
    )
    model = PeftModel.from_pretrained(base_model, ckpt_dir / "lora_adapter")
    model.eval()
    install_gemma4_shared_kv_training_hook(model)

    dense_cfg = json.loads((ckpt_dir / "dense_config.json").read_text(encoding="utf-8"))
    head = V3DenseResidualHead(
        hidden_size=int(dense_cfg.get("hidden_size", 2560)),
        n_genes=int(dense_cfg.get("n_genes", len(genes))),
        latent_dim=int(dense_cfg.get("latent_dim", 512)),
        expr_dim=int(dense_cfg.get("expr_dim", 384)),
        dropout=float(dense_cfg.get("head_dropout", 0.15)),
        arch_mode=str(dense_cfg.get("arch_mode", "pure_neural")),
    ).to(device=device, dtype=torch.float32)
    head.load_state_dict(
        safetensors.torch.load_file(str(ckpt_dir / "dense_head.safetensors"), device=str(device)),
        strict=True,
    )
    head.eval()

    src_sentence = top_genes_sentence(x_ctrl, genes, k=1000)
    mean_sentence = top_genes_sentence(x_base, genes, k=1000)
    prompt = build_cellgemma_prompt(
        perturbation_text=args.perturbation,
        source_genes_str=src_sentence,
        mean_global_genes_str=mean_sentence,
    )
    input_ids = torch.tensor(
        [encode_prompt_ids(tokenizer, prompt, max_prompt_tokens=args.max_prompt_tokens)],
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.ones_like(input_ids)

    backbone = get_decoder_backbone(model)
    with gemma4_shared_kv_context(model):
        out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
        h_seq = out.last_hidden_state.to(torch.float32)

    xc_t = torch.from_numpy(x_ctrl).unsqueeze(0).to(device=device, dtype=torch.float32)
    xb_t = torch.from_numpy(x_base).unsqueeze(0).to(device=device, dtype=torch.float32)
    pred_res, h_ctx = head(h_seq, attention_mask, xc_t, xb_t)

    r_hat = pred_res.squeeze(0).cpu().numpy()
    h_ctx_np = h_ctx.squeeze(0).cpu().numpy()
    x_pred = np.maximum(0.0, x_base + r_hat)
    delta_log1p = x_pred - x_ctrl

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, r_hat=r_hat, x_pred=x_pred, delta_log1p=delta_log1p, h_ctx=h_ctx_np)
    print(f"Saved prediction to {out_path} (genes={len(genes)}, max |delta|={np.abs(delta_log1p).max():.4f})")


if __name__ == "__main__":
    main()
