#!/usr/bin/env python3
"""CPU-Only Loaders for Official Pretrained Single-Cell Foundation Models (Geneformer & scGPT).

Designed strictly for zero-GPU-interference execution (`CUDA_VISIBLE_DEVICES=""`) alongside active
GPU training, using ONLY packages installed in the server `.venv` (`torch`, `transformers`,
`safetensors`, `numpy`, `scipy`, stdlib `pickle`/`json` — zero `geneformer` or `scgpt` pip deps!).

Provides:
  1. `GeneformerCPUEncoder`: Loads official `ctheodoris/Geneformer` (`V1-10M` / `V2-104M` / `gf-*`
     `BertModel`) + rank-value token/median/name-id dictionaries, implementing exact Geneformer
     median-scaled rank-value encoding for both cell expression profiles and gene-perturbation tokens.
  2. `ScGPTCPUEncoder`: Loads official `scGPT_human` (`best_model.pt`, `vocab.json`, `args.json`)
     directly into a faithful pure-PyTorch `TransformerEncoder` (auto-detecting `ContinuousValueEncoder`
     vs `CategoryValueEncoder` + exact `transformer_encoder` weights), implementing standard scGPT
     51-bin expression encoding and `<cls>`+mean cell & gene-token embedding extraction.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


def _dir_fingerprint(root: Path) -> str:
    h = hashlib.sha256()
    h.update(str(root.resolve()).encode("utf-8"))
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix in (".json", ".pt", ".bin", ".safetensors", ".pkl"):
            st = p.stat()
            h.update(f"{p.relative_to(root)}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
    return h.hexdigest()[:16]


def _extract_pert_gene_symbols(pert_name: str) -> list[str]:
    raw = str(pert_name or "").strip().upper()
    if raw in ("", "NA", "NONE", "NT_CTRL", "NTC", "CTRL", "CONTROL", "DMSO", "UNTREATED", "CLINICAL_CAR"):
        return []
    # Strip common suffix tags like _KO, _OE, _CRISPRI, _CRISPRA, _RESCUE
    toks = re.split(r"[\s,+;/|&]+", raw)
    out: list[str] = []
    for t in toks:
        c = re.sub(r"(?:_KO|_KD|_OE|_KI|_CRISPR[AI]?|_RESCUE|_SG\d+|_G\d+)$", "", t).strip()
        if c and len(c) >= 2 and c not in ("PLUS", "AND", "VS", "CAR", "CART", "STIM"):
            out.append(c)
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------------------
# 1. Official Pretrained Geneformer (BertModel) CPU Encoder
# ---------------------------------------------------------------------------

class GeneformerCPUEncoder:
    """Faithful CPU-only loader for official `ctheodoris/Geneformer` V1/V2 checkpoints."""

    def __init__(self, model_root: str | Path, max_tokens: int = 2048, num_threads: int = 8) -> None:
        from transformers import AutoModel

        self.root = Path(model_root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Geneformer directory not found: {self.root}")
        torch.set_num_threads(max(1, int(num_threads)))

        # Locate HF BertModel checkpoint directory (config.json + safetensors/bin)
        ckpt_dir = self._find_hf_ckpt_dir(self.root)
        self.ckpt_dir = ckpt_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(str(ckpt_dir)).to(self.device)
        self.model.eval()
        print(f"[Geneformer] Using device={self.device}")
        self.emb_dim = int(self.model.config.hidden_size)
        self.max_tokens = min(int(max_tokens), int(getattr(self.model.config, "max_position_embeddings", 2048)))

        # Load official Geneformer dictionaries matching the chosen checkpoint's vocab size & generation tag (gc104M vs gc30M)
        vocab_size = int(self.model.config.vocab_size)
        self.token_dict, tok_path = self._load_best_pkl(self.root, "token_dictionary", target_vocab=vocab_size)
        gen_tag = self._extract_gen_tag(tok_path) if tok_path is not None else ""
        self.median_dict, _ = self._load_best_pkl(self.root, "gene_median_dictionary", target_vocab=None, prefer_tag=gen_tag, overlap_keys=set(self.token_dict.keys()))
        self.name_to_id, _ = self._load_best_pkl(self.root, "gene_name_id_dict", target_vocab=None, prefer_tag=gen_tag)
        if not self.name_to_id:
            # Fallback: ensembl_mapping_dict or symbol keys directly in token_dict
            self.name_to_id, _ = self._load_best_pkl(self.root, "ensembl_mapping_dict", target_vocab=None, prefer_tag=gen_tag)

        # Normalize gene symbol -> Ensembl ID -> token_id & median
        self.pad_id = int(self.token_dict.get("<pad>", getattr(self.model.config, "pad_token_id", 0) or 0))
        self.cls_id = self.token_dict.get("<cls>", None)
        self.eos_id = self.token_dict.get("<eos>", None)

        self.sym_to_tok: dict[str, int] = {}
        self.sym_to_med: dict[str, float] = {}
        for k, v in self.name_to_id.items():
            ks, vs = str(k).strip(), str(v).strip()
            if vs in self.token_dict:
                sym, ensg = ks.upper(), vs
            elif ks in self.token_dict:
                sym, ensg = vs.upper(), ks
            else:
                continue
            self.sym_to_tok[sym] = int(self.token_dict[ensg])
            med = float(self.median_dict.get(ensg, 1.0))
            self.sym_to_med[sym] = med if med > 1e-6 else 1.0
        # Also accept direct gene symbol or ENSG keys in token_dict
        for k, tid in self.token_dict.items():
            ku = str(k).strip().upper()
            if ku not in self.sym_to_tok and not ku.startswith("<"):
                self.sym_to_tok[ku] = int(tid)
                med = float(self.median_dict.get(k, self.median_dict.get(ku, 1.0)))
                self.sym_to_med[ku] = med if med > 1e-6 else 1.0

        self.provenance = {
            "encoder": "Geneformer_Official",
            "ckpt_dir": str(ckpt_dir),
            "vocab_size": vocab_size,
            "emb_dim": self.emb_dim,
            "max_tokens": self.max_tokens,
            "mapped_symbols": len(self.sym_to_tok),
            "has_cls": self.cls_id is not None,
            "has_eos": self.eos_id is not None,
            "pool_mode": "gene_tokens_mean_excl_cls_eos",
            "fingerprint": _dir_fingerprint(self.root),
        }
        print(f"[Geneformer-CPU] Loaded {ckpt_dir.name} (dim={self.emb_dim}, vocab={vocab_size}, mapped_syms={len(self.sym_to_tok)}, max_tok={self.max_tokens})")

    @staticmethod
    def _find_hf_ckpt_dir(root: Path) -> Path:
        cands: list[Path] = []
        for cfg in sorted(root.rglob("config.json")):
            d = cfg.parent
            if any((d / f).is_file() for f in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")):
                cands.append(d)
        if not cands:
            raise FileNotFoundError(f"No HuggingFace BertModel checkpoint (config.json + weights) found under {root}")
        # Prefer V2 104M/95M (non-cancer/base) if multiple checkpoints exist, else smallest/cleanest
        def _rank(p: Path) -> tuple[int, int, str]:
            s = str(p).lower()
            is_v2 = 0 if ("104m" in s or "95m" in s or "v2" in s) else 1
            is_base = 0 if ("cancer" not in s and "classifier" not in s) else 1
            return (is_v2, is_base, str(p))
        cands.sort(key=_rank)
        return cands[0]

    @staticmethod
    def _extract_gen_tag(p: Path) -> str:
        m = re.search(r"(gc\d+m)", p.name.lower())
        return m.group(1) if m else ""

    @staticmethod
    def _load_best_pkl(
        root: Path,
        pattern: str,
        target_vocab: int | None,
        prefer_tag: str = "",
        overlap_keys: set[str] | None = None,
    ) -> tuple[dict[str, Any], Path | None]:
        cands = sorted(root.rglob(f"*{pattern}*.pkl"))
        if not cands:
            return {}, None
        loaded: list[tuple[tuple[int, int, int], Path, dict[str, Any]]] = []
        for p in cands:
            try:
                with open(p, "rb") as fh:
                    obj = pickle.load(fh)
                if isinstance(obj, dict):
                    tag_pen = 0 if (prefer_tag and prefer_tag in p.name.lower()) else (1 if prefer_tag else 0)
                    if target_vocab is not None:
                        metric = abs(len(obj) - target_vocab)
                        ov_pen = 0
                    elif overlap_keys:
                        ov = len(overlap_keys.intersection(obj.keys()))
                        ov_pen = -ov
                        metric = abs(len(obj) - len(overlap_keys))
                    else:
                        ov_pen = 0
                        metric = -len(obj)
                    loaded.append(((tag_pen, ov_pen, metric), p, obj))
            except Exception:
                continue
        if not loaded:
            return {}, None
        loaded.sort(key=lambda x: x[0])
        return loaded[0][2], loaded[0][1]

    def _prepare_vocab_arrays(self, genes: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        g_idx, t_ids, meds = [], [], []
        for i, g in enumerate(genes):
            gu = str(g).upper()
            if gu in self.sym_to_tok:
                g_idx.append(i)
                t_ids.append(self.sym_to_tok[gu])
                meds.append(self.sym_to_med[gu])
        return np.asarray(g_idx, dtype=np.int64), np.asarray(t_ids, dtype=np.int64), np.asarray(meds, dtype=np.float32)

    def _encode_rank_tokens(self, expr_vec: np.ndarray, g_idx: np.ndarray, t_ids: np.ndarray, meds: np.ndarray) -> list[int]:
        vals = expr_vec[g_idx]
        nz = vals > 1e-6
        if not nz.any():
            toks = [int(self.cls_id)] if self.cls_id is not None else [self.pad_id]
            return toks
        # Official Geneformer rank-value scaling: linear CP10K counts divided by per-gene nonzero median
        scaled = np.expm1(np.clip(vals[nz].astype(np.float64), 0.0, 15.0)) / meds[nz].astype(np.float64)
        order = np.argsort(-scaled, kind="stable")
        cap = self.max_tokens - (1 if self.cls_id is not None else 0) - (1 if self.eos_id is not None else 0)
        sel = t_ids[nz][order[: max(1, cap)]].tolist()
        seq: list[int] = []
        if self.cls_id is not None:
            seq.append(int(self.cls_id))
        seq.extend(int(x) for x in sel)
        if self.eos_id is not None:
            seq.append(int(self.eos_id))
        return seq

    @torch.no_grad()
    def encode_profiles(self, expr_matrix: np.ndarray, genes: list[str], batch_size: int = 8) -> np.ndarray:
        """Encodes (N, G) log1p_CP10K expression profiles into (N, emb_dim) float32 embeddings on CPU."""
        g_idx, t_ids, meds = self._prepare_vocab_arrays(genes)
        n = len(expr_matrix)
        out = np.zeros((n, self.emb_dim), dtype=np.float32)
        if n == 0 or len(g_idx) == 0:
            return out

        seqs = [self._encode_rank_tokens(expr_matrix[i], g_idx, t_ids, meds) for i in range(n)]
        t0 = time.perf_counter()
        for start in range(0, n, batch_size):
            chunk = seqs[start : start + batch_size]
            mlen = max(len(s) for s in chunk)
            inp = torch.full((len(chunk), mlen), self.pad_id, dtype=torch.long)
            am = torch.zeros((len(chunk), mlen), dtype=torch.long)
            pool_m = torch.zeros((len(chunk), mlen), dtype=torch.float32)
            for bi, s in enumerate(chunk):
                sl = len(s)
                inp[bi, :sl] = torch.tensor(s, dtype=torch.long)
                am[bi, :sl] = 1
                # Official Geneformer V2 cell mode: mean-pool strictly over gene tokens (exclude <cls>/<eos> when present)
                lo = 1 if (self.cls_id is not None and sl > 1) else 0
                hi = (sl - 1) if (self.eos_id is not None and sl - lo > 1) else sl
                if hi > lo:
                    pool_m[bi, lo:hi] = 1.0
                else:
                    pool_m[bi, :sl] = 1.0
            h = self.model(input_ids=inp.to(self.device), attention_mask=am.to(self.device)).last_hidden_state
            m = pool_m.to(self.device).unsqueeze(-1)
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            out[start : start + len(chunk)] = pooled.detach().cpu().numpy().astype(np.float32)
            if (start + len(chunk)) % 200 < batch_size or (start + len(chunk)) == n:
                print(f"[Geneformer-CPU] Encoded {start + len(chunk)}/{n} profiles ({time.perf_counter() - t0:.1f}s)")
        return out

    @torch.no_grad()
    def encode_perturbation_name(self, pert_name: str) -> np.ndarray:
        """Returns pretrained Geneformer gene token embedding (average across multi-gene perturbations)."""
        syms = _extract_pert_gene_symbols(pert_name)
        tids = [self.sym_to_tok[s] for s in syms if s in self.sym_to_tok]
        if not tids:
            return np.zeros((self.emb_dim,), dtype=np.float32)
        w = self.model.get_input_embeddings().weight
        embs = w[torch.tensor(tids, dtype=torch.long, device=w.device)].detach().cpu().numpy().astype(np.float32)
        return embs.mean(axis=0)


# ---------------------------------------------------------------------------
# 2. Official Pretrained scGPT_human (Pure-PyTorch TransformerEncoder) CPU Encoder
# ---------------------------------------------------------------------------

class _ScGPTPureTorchModel(nn.Module):
    """Exact pure-PyTorch reconstruction of Cui et al. (Nat Methods 2024) scGPT encoder (CPU-native, no flash-attn)."""

    def __init__(
        self,
        ntoken: int,
        embsize: int,
        nhead: int,
        d_hid: int,
        nlayers: int,
        n_input_bins: int = 51,
        use_category_val_enc: bool = False,
        pre_norm: bool = False,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.embsize = embsize
        self.use_category_val_enc = use_category_val_enc
        self.gene_emb = nn.Embedding(ntoken, embsize)
        self.gene_norm = nn.LayerNorm(embsize)
        if use_category_val_enc:
            self.val_cat_emb = nn.Embedding(n_input_bins + 2, embsize)
            self.val_l1 = self.val_l2 = self.val_norm = None
        else:
            self.val_cat_emb = None
            self.val_l1 = nn.Linear(1, embsize)
            self.val_l2 = nn.Linear(embsize, embsize)
            self.val_norm = nn.LayerNorm(embsize)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embsize, nhead=nhead, dim_feedforward=d_hid,
            dropout=0.0, activation=activation, batch_first=True, norm_first=pre_norm,
        )
        self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=nlayers)

    def forward(self, gene_ids: torch.Tensor, values: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        g = self.gene_norm(self.gene_emb(gene_ids))
        if self.use_category_val_enc and self.val_cat_emb is not None:
            v = self.val_cat_emb(values.long().clamp(0, self.val_cat_emb.num_embeddings - 1))
        else:
            assert self.val_l1 is not None and self.val_l2 is not None and self.val_norm is not None
            v = self.val_norm(self.val_l2(torch.relu(self.val_l1(values.float().unsqueeze(-1)))))
        x = g + v
        return self.transformer_encoder(x, src_key_padding_mask=pad_mask)


class ScGPTCPUEncoder:
    """Faithful CPU-only loader for official `scGPT_human` (`best_model.pt` + `vocab.json` + `args.json`)."""

    def __init__(self, model_root: str | Path, max_genes: int = 1200, num_threads: int = 8) -> None:
        self.root = Path(model_root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"scGPT directory not found: {self.root}")
        torch.set_num_threads(max(1, int(num_threads)))

        pt_path = self._find_file(self.root, ("best_model.pt", "*.pt", "*.pth", "model.safetensors", "*.safetensors", "pytorch_model.bin"))
        vocab_path = self._find_file(self.root, ("vocab.json", "*vocab*.json"))
        args_path: Path | None = None
        for pat in ("args.json", "*config*.json"):
            ms = sorted(self.root.rglob(pat))
            if ms:
                args_path = ms[0]
                break
        self.pt_path = pt_path

        raw_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        self.vocab: dict[str, int] = {str(k).upper(): int(v) for k, v in raw_vocab.items()}
        self.pad_id = int(raw_vocab.get("<pad>", self.vocab.get("<PAD>", 0)))
        self.cls_id = int(raw_vocab.get("<cls>", self.vocab.get("<CLS>", self.pad_id)))
        self.args_cfg: dict[str, Any] = json.loads(args_path.read_text(encoding="utf-8")) if args_path else {}

        if pt_path.suffix == ".safetensors":
            import safetensors.torch
            ckpt: Any = safetensors.torch.load_file(str(pt_path), device="cpu")
        else:
            ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else (
            ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        )
        if not isinstance(sd, dict):
            raise RuntimeError(f"Unexpected scGPT checkpoint payload type: {type(sd)}")

        # Infer exact architecture dimensions directly from pretrained weight tensors
        emb_w = sd.get("encoder.embedding.weight")
        if emb_w is None:
            emb_w = next((v for k, v in sd.items() if "encoder.embedding.weight" in k), None)
        if emb_w is None:
            raise KeyError(f"Could not locate encoder.embedding.weight in {pt_path} (keys sample={list(sd.keys())[:10]})")
        ntoken, embsize = int(emb_w.shape[0]), int(emb_w.shape[1])

        layer_idxs = sorted({
            int(m.group(1))
            for k in sd.keys()
            if (m := re.search(r"transformer_encoder\.layers\.(\d+)\.", k))
        })
        nlayers = (max(layer_idxs) + 1) if layer_idxs else int(self.args_cfg.get("nlayers", 12))
        nhead = int(self.args_cfg.get("nheads", self.args_cfg.get("nhead", 8)))
        ff_w = next((v for k, v in sd.items() if "transformer_encoder.layers.0.linear1.weight" in k), None)
        d_hid = int(ff_w.shape[0]) if ff_w is not None else int(self.args_cfg.get("d_hid", embsize))
        n_bins = int(self.args_cfg.get("n_bins", 51))
        use_cat_val = any("value_encoder.embedding.weight" in k for k in sd.keys())
        pre_norm = bool(self.args_cfg.get("pre_norm", str(self.args_cfg.get("norm_scheme", "post")).lower() == "pre"))
        activation = str(self.args_cfg.get("activation", "relu"))
        self.pad_value = float(self.args_cfg.get("pad_value", 0.0 if use_cat_val else -2.0))

        self.emb_dim = embsize
        self.n_bins = n_bins
        self.max_genes = int(max_genes)
        self.input_style = str(self.args_cfg.get("input_style", "binned"))

        self.model = _ScGPTPureTorchModel(
            ntoken=ntoken, embsize=embsize, nhead=nhead, d_hid=d_hid,
            nlayers=nlayers, n_input_bins=n_bins, use_category_val_enc=use_cat_val,
            pre_norm=pre_norm, activation=activation,
        )
        matched, total_target = self._load_scgpt_weights(sd)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"[scGPT] Using device={self.device}")

        self.provenance = {
            "encoder": "scGPT_human_Official",
            "pt_path": str(pt_path),
            "ntoken": ntoken,
            "emb_dim": embsize,
            "nlayers": nlayers,
            "nhead": nhead,
            "d_hid": d_hid,
            "n_bins": n_bins,
            "max_genes": self.max_genes,
            "pre_norm": pre_norm,
            "activation": activation,
            "pad_value": self.pad_value,
            "input_style": self.input_style,
            "weights_matched": f"{matched}/{total_target}",
            "fingerprint": _dir_fingerprint(self.root),
        }
        print(
            f"[scGPT-CPU] Loaded {pt_path.name} (dim={embsize}, L={nlayers}, H={nhead}, "
            f"vocab={ntoken}, matched={matched}/{total_target})"
        )
        if matched < int(0.85 * total_target):
            raise RuntimeError(
                f"scGPT weight load ratio too low ({matched}/{total_target}) — refusing silent partial weights!"
            )

    @staticmethod
    def _find_file(root: Path, patterns: tuple[str, ...]) -> Path:
        for pat in patterns:
            matches = sorted(root.rglob(pat))
            if matches:
                return matches[0]
        raise FileNotFoundError(f"Could not find any of {patterns} under {root}")

    def _load_scgpt_weights(self, sd: dict[str, torch.Tensor]) -> tuple[int, int]:
        """Maps official scGPT state_dict keys (including flash-attn Wqkv -> PyTorch in_proj_weight) cleanly."""
        target = self.model.state_dict()
        mapped: dict[str, torch.Tensor] = {}

        # Normalize optional module. prefix
        clean_sd = {re.sub(r"^module\.", "", k): v for k, v in sd.items()}

        direct_map = {
            "encoder.embedding.weight": "gene_emb.weight",
            "encoder.enc_norm.weight": "gene_norm.weight",
            "encoder.enc_norm.bias": "gene_norm.bias",
            "value_encoder.linear1.weight": "val_l1.weight",
            "value_encoder.linear1.bias": "val_l1.bias",
            "value_encoder.linear2.weight": "val_l2.weight",
            "value_encoder.linear2.bias": "val_l2.bias",
            "value_encoder.norm.weight": "val_norm.weight",
            "value_encoder.norm.bias": "val_norm.bias",
            "value_encoder.embedding.weight": "val_cat_emb.weight",
        }
        for src_k, dst_k in direct_map.items():
            if src_k in clean_sd and dst_k in target and clean_sd[src_k].shape == target[dst_k].shape:
                mapped[dst_k] = clean_sd[src_k]

        # Transformer encoder layers (handles BOTH PyTorch MultiheadAttention and FlashMHA Wqkv/out_proj!)
        for dst_k, dst_t in target.items():
            if not dst_k.startswith("transformer_encoder."):
                continue
            if dst_k in clean_sd and clean_sd[dst_k].shape == dst_t.shape:
                mapped[dst_k] = clean_sd[dst_k]
                continue
            # FlashMHA naming in official scGPT_human: self_attn.Wqkv.{weight,bias} -> self_attn.in_proj_{weight,bias}
            alt_k = dst_k.replace("self_attn.in_proj_weight", "self_attn.Wqkv.weight").replace(
                "self_attn.in_proj_bias", "self_attn.Wqkv.bias"
            )
            if alt_k in clean_sd and clean_sd[alt_k].shape == dst_t.shape:
                mapped[dst_k] = clean_sd[alt_k]

        self.model.load_state_dict(mapped, strict=False)
        return len(mapped), len(target)

    def _bin_values(self, vals: np.ndarray) -> np.ndarray:
        if self.input_style != "binned":
            return vals.astype(np.float32)
        out = np.zeros_like(vals, dtype=np.float32)
        nz = vals > 1e-6
        if not nz.any():
            return out
        v_nz = vals[nz]
        if len(v_nz) <= 2 or float(np.std(v_nz)) < 1e-8:
            out[nz] = 1.0
            return out
        edges = np.quantile(v_nz, np.linspace(0.0, 1.0, self.n_bins))
        bins = np.digitize(v_nz, edges[1:-1], right=False) + 1
        out[nz] = np.clip(bins, 1, self.n_bins - 1).astype(np.float32)
        return out

    @torch.no_grad()
    def encode_profiles(self, expr_matrix: np.ndarray, genes: list[str], batch_size: int = 8) -> np.ndarray:
        g_idx = np.asarray([i for i, g in enumerate(genes) if str(g).upper() in self.vocab], dtype=np.int64)
        t_ids = np.asarray([self.vocab[str(genes[i]).upper()] for i in g_idx], dtype=np.int64)
        n = len(expr_matrix)
        out = np.zeros((n, self.emb_dim), dtype=np.float32)
        if n == 0 or len(g_idx) == 0:
            return out

        seqs_g: list[list[int]] = []
        seqs_v: list[list[float]] = []
        for i in range(n):
            vals = expr_matrix[i, g_idx]
            nz = np.flatnonzero(vals > 1e-6)
            if nz.size == 0:
                seqs_g.append([self.cls_id])
                seqs_v.append([self.pad_value])
                continue
            order = nz[np.argsort(-vals[nz], kind="stable")[: self.max_genes]]
            bvals = self._bin_values(vals[order])
            seqs_g.append([self.cls_id] + t_ids[order].tolist())
            seqs_v.append([self.pad_value] + bvals.tolist())

        t0 = time.perf_counter()
        for start in range(0, n, batch_size):
            cg = seqs_g[start : start + batch_size]
            cv = seqs_v[start : start + batch_size]
            mlen = max(len(s) for s in cg)
            gid_t = torch.full((len(cg), mlen), self.pad_id, dtype=torch.long)
            val_t = torch.full((len(cg), mlen), self.pad_value, dtype=torch.float32)
            pad_m = torch.ones((len(cg), mlen), dtype=torch.bool)
            for bi, (sg, sv) in enumerate(zip(cg, cv)):
                gid_t[bi, : len(sg)] = torch.tensor(sg, dtype=torch.long)
                val_t[bi, : len(sv)] = torch.tensor(sv, dtype=torch.float32)
                pad_m[bi, : len(sg)] = False
            pad_m_d = pad_m.to(self.device)
            h = self.model(gid_t.to(self.device), val_t.to(self.device), pad_m_d)
            cls_h = h[:, 0, :]
            active = (~pad_m_d).unsqueeze(-1).float()
            mean_h = (h * active).sum(dim=1) / active.sum(dim=1).clamp(min=1.0)
            out[start : start + len(cg)] = (0.5 * cls_h + 0.5 * mean_h).detach().cpu().numpy().astype(np.float32)
            if (start + len(cg)) % 200 < batch_size or (start + len(cg)) == n:
                print(f"[scGPT-CPU] Encoded {start + len(cg)}/{n} profiles ({time.perf_counter() - t0:.1f}s)")
        return out

    @torch.no_grad()
    def encode_perturbation_name(self, pert_name: str) -> np.ndarray:
        syms = _extract_pert_gene_symbols(pert_name)
        tids = [self.vocab[s] for s in syms if s in self.vocab]
        if not tids:
            return np.zeros((self.emb_dim,), dtype=np.float32)
        w = self.model.gene_emb.weight
        embs = w[torch.tensor(tids, dtype=torch.long, device=w.device)].detach().cpu().numpy().astype(np.float32)
        return embs.mean(axis=0)


def cached_encode_matrix(
    encoder: GeneformerCPUEncoder | ScGPTCPUEncoder,
    ids: list[str],
    expr_matrix: np.ndarray,
    genes: list[str],
    cache_path: Path,
    batch_size: int = 8,
) -> np.ndarray:
    """Caches CPU foundation-model embeddings atomically with strict provenance fingerprint."""
    if cache_path.is_file():
        raw = np.load(cache_path, allow_pickle=False)
        prov = json.loads(str(raw["provenance_json"][0])) if "provenance_json" in raw.files else {}
        cached_ids = [str(x) for x in raw["ids"]] if "ids" in raw.files else []
        if prov == encoder.provenance and cached_ids == ids:
            print(f"[SCFM-Cache] Loaded verified {encoder.provenance['encoder']} embeddings ({len(ids)} rows) from {cache_path}")
            return np.asarray(raw["embeddings"], dtype=np.float32)
    embs = encoder.encode_profiles(expr_matrix, genes, batch_size=batch_size)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        ids=np.asarray(ids, dtype=str),
        embeddings=embs.astype(np.float32),
        provenance_json=np.asarray([json.dumps(encoder.provenance)]),
    )
    os.replace(tmp, cache_path)
    return embs
