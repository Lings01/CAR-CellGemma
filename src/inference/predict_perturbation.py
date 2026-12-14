#!/usr/bin/env python3
"""Minimal single-GPU inference example for CAR-CellGemma.

Predicts a continuous 20,273-gene residual expression vector in a single forward
pass (~0.71 s per perturbation, 21.75 GiB peak VRAM in bfloat16) by pairing a
base CellGemma-E4B model with the CAR-CellGemma shared-KV LoRA adapter and
bounded FiLM continuous residual head.

Example:
    python src/inference/predict_perturbation.py \
        --base-model ./models/cellgemma-e4b \
        --checkpoint ./checkpoints/car_cellgemma_v3_1 \
        --vocab data/gene_vocab.json \
        --perturbation "FOXO1 overexpression (CRISPRa/OE)" \
        --cell-type "CAR_T" \
        --x-ctrl baseline_expr.npy \
        --x-base domain_prior_expr.npy \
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
    get_text_config,
    install_gemma4_shared_kv_training_hook,
    top_genes_sentence,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-pass continuous perturbation inference with CAR-CellGemma.")
    p.add_argument("--base-model", required=True, help="Local path or Hugging Face ID for base CellGemma-E4B.")
    p.add_argument("--checkpoint", required=True, help="Directory containing lora_adapter/, dense_head.safetensors, and dense_config.json.")
    p.add_argument("--vocab", default=str(REPO_ROOT / "data" / "gene_vocab.json"), help="Path to 20,273-gene vocabulary JSON.")
    p.add_argument("--perturbation", required=True, help="Natural-language perturbation or CAR construct description.")
    p.add_argument("--cell-type", default="CAR_T", help="Target cell compartment label (e.g., CAR_T, CD8_T, CD4_T).")
    p.add_argument("--x-ctrl", required=True, help="Path to control/baseline log(1+x) vector (.npy, shape [20273]).")
    p.add_argument("--x-base", required=True, help="Path to perturbation-domain mean prior vector (.npy, shape [20273]).")
    p.add_argument("--max-prompt-tokens", type=int, default=2560, help="Right-truncation prompt token budget.")
    p.add_argument("--out", required=True, help="Output .npz path for r_hat, x_pred, and delta_log1p.")
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    ckpt_dir = Path(args.checkpoint)
    genes = json.loads(Path(args.vocab).read_text(encoding="utf-8"))
    if isinstance(genes, dict) and "genes" in genes:
        genes = genes["genes"]

    x_ctrl = np.load(args.x_ctrl).astype(np.float32).reshape(-1)
    x_base = np.load(args.x_base).astype(np.float32).reshape(-1)
    assert x_ctrl.shape == (len(genes),) and x_base.shape == (len(genes),), (
        f"Expected expression vectors of length {len(genes)}, got {x_ctrl.shape} and {x_base.shape}."
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir / "lora_adapter")
    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype, device_map={"": device})
    model = PeftModel.from_pretrained(base_model, ckpt_dir / "lora_adapter")
    model.eval()
    install_gemma4_shared_kv_training_hook(model)

    dense_cfg = json.loads((ckpt_dir / "dense_config.json").read_text(encoding="utf-8"))
    hidden_size = int(get_text_config(model.config).hidden_size)
    head = V3DenseResidualHead(
        hidden_size=hidden_size,
        num_genes=len(genes),
        bottleneck_dim=int(dense_cfg.get("bottleneck_dim", 512)),
        rank=int(dense_cfg.get("rank", 256)),
        use_skip_anchor=bool(dense_cfg.get("use_skip_anchor", False)),
    ).to(device=device, dtype=torch.float32)
    head.load_state_dict(safetensors.torch.load_file(ckpt_dir / "dense_head.safetensors", device=str(device)))
    head.eval()

    src_sentence = top_genes_sentence(x_ctrl, genes, k=1000)
    mean_sentence = top_genes_sentence(x_base, genes, k=1000)
    prompt = build_cellgemma_prompt(
        perturbation=args.perturbation,
        cell_type=args.cell_type,
        source_sentence=src_sentence,
        mean_sentence=mean_sentence,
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
    r_hat = head(h_seq, attention_mask, xc_t, xb_t).squeeze(0).cpu().numpy()
    x_pred = np.maximum(0.0, x_base + r_hat)
    delta_log1p = x_pred - x_ctrl

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, r_hat=r_hat, x_pred=x_pred, delta_log1p=delta_log1p)
    print(f"Saved prediction to {out_path} (genes={len(genes)}, max |delta|={np.abs(delta_log1p).max():.4f})")


if __name__ == "__main__":
    main()
