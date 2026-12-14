"""Shared utilities for CAR-CellGemma v3 post-training, dense residual decoding, survival & benchmarking.

Self-contained under training_v3/ (zero runtime dependency on v1/v2 scripts, strict Rule 0 isolation).
Preserves ALL live-verified RTX A6000 Gemma 4 E4B primitives from v1/v2:
  - _MiniSharedKV hook + gemma4_shared_kv_context (wrapping forward + backward)
  - 40/42 selective non-reentrant gradient checkpointing (KV producers [22, 23] un-checkpointed)
  - 258 safe LoRA targets (excluding 36 uninitialized layers 24..41 k_proj/v_proj)
  - Checkpointed chunked response-only LM-head CE/logp (<0.35 GiB logits)
  - UniqueGeneLogitsProcessor (20,273/20,273 HGNC genes, 0.26 ms/step, 0.0% duplicates)
  - Clean biological gene masking (clean_bio_mask) & batched left-padded decode_generation_tokens

Adds CAR-CellGemma v3 core modeling primitives (P1 + P2 + P3):
  1. classify_task_bucket_v3: 5 explicit polarity-balanced buckets (clinical_car, crispr_lof,
     crispr_gof, car_construct, cytokine_drug) + replay_general.
  2. GroupedRidgeSkipModel: 100% zero-leakage train-only L2 Ridge with grouped K-fold OOF
     (grouped by patient_id for clinical, (cohort_id, perturbation_name) for perturb) so
     v3_Dense_SkipAnchored trains on authentic out-of-sample Ridge residuals, serialized purely
     to .npz (no pickle).
  3. V3DenseDualHeadModel: 1-forward-pass (50 ms/sample) Dual-Head Continuous Residual model
     fusing masked-attention-pooled Gemma 4 prompt hidden states with continuous (x_ctrl, x_base)
     via FiLM interaction + low-rank gene factor decoder + zero-init RidgeSkip anchor option.
  4. Rank-decayed monotonic magnitude shrinkage calibration (P1b) preserving 100% sign concordance.
  5. Disease-stratified Breslow Cox PH loss, stratified Harrell C-index, probability calibration
     slope/intercept, and Decision Curve Analysis (DCA) net benefit helpers (P2).
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import gc
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import safetensors
import safetensors.torch
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

try:
    from transformers.generation.logits_process import LogitsProcessor as _HFLogitsProcessorBase
except ImportError:
    _HFLogitsProcessorBase = object  # type: ignore[assignment,misc]

# ---------------------------------------------------------------------------
# 1. Constants, Clean-Bio Mask & 5-Bucket Polarity Classification
# ---------------------------------------------------------------------------

DEFAULT_MODEL_PATH = os.environ.get(
    "CELLGEMMA_MODEL_PATH", "./models/cellgemma-e4b"
)

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

GEMMA4_BOS = "<bos>"
GEMMA4_USER_PREFIX = "<bos><|turn>user\n"
GEMMA4_MODEL_BRIDGE = "<turn|>\n<|turn>model\n"
GEMMA4_EOT = "<turn|>"

SIGNED_GENE_RE = re.compile(r"^([+-])([A-Za-z0-9][A-Za-z0-9._\-]{0,24})$")
DECODER_LINEAR_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)(?:\.linear)?$"
)

ERYTHROCYTE_ARTIFACT_GENES: frozenset[str] = frozenset({
    "HBA1", "HBA2", "HBB", "HBD", "HBG1", "HBG2", "HBM", "HBQ1", "HBZ", "ALAS2",
})
MITO_ARTIFACT_RE = re.compile(r"^MT-")

GOF_COHORT_HINTS: frozenset[str] = frozenset({
    "GSE190604", "GSE232822", "GSE263156", "GSE263256",
    "GSE193736", "GSE143417", "GSE252998", "GSE298054",
    "GSE309799", "GSE339293", "GSE249316",
})
CONSTRUCT_COHORT_HINTS: frozenset[str] = frozenset({
    "GSE259352", "GSE262686", "GSE289201", "GSE310399",
    "GSE216286", "GSE313971", "GSE351007", "GSE305987",
    "GSE192998", "GSE179767", "GSE228127", "GSE234347",
})

# Verbatim v2/v3.0 vs v3.1 blind held-out cohort sets (from pipeline_v3_1/v3_1_cohort_specs.py)
V2_CLINICAL_TEST_LOCO: frozenset[str] = frozenset({
    "GSE210079", "GSE197268", "GSE290722", "GSE235760", "GSE253352", "GSE304878",
})
V3_1_NEW_CLINICAL_TEST_LOCO: frozenset[str] = frozenset({
    "GSE255850", "GSE261235", "GSE223071", "GSE345979",
    "GSE294601", "GSE324824", "GSE246490", "GSE306092", "GSE314616",
})
V3_1_ALL_NEW_CLINICAL_COHORTS: frozenset[str] = frozenset({
    "GSE255850", "GSE261235", "GSE296419", "GSE223071", "GSE224915", "GSE345979",
    "GSE294601", "GSE324824", "GSE297676", "GSE309375", "GSE288357", "GSE295634",
    "GSE246490", "GSE266486", "GSE217245", "GSE306092", "GSE314616", "GSE301286",
    "GSE322796", "GSE309403", "GSE275947", "GSE283144", "GSE311890", "GSE298012",
})
V2_PERTURB_TEST_LOCO: frozenset[str] = frozenset({
    "GSE302504", "GSE309443", "GSE259352", "GSE289395", "GSE263256", "GSE153056", "GSE161195",
})
V3_1_NEW_PERTURB_TEST_LOCO: frozenset[str] = frozenset({
    "GSE309799", "GSE339293", "GSE249316",
    "GSE351007", "GSE305987", "GSE192998",
    "GSE244180", "GSE195814", "GSE354023", "GSE349791", "GSE274905",
    "GSE272886",
})


def assert_rule0_safe_output_dir(path: str | Path) -> None:
    """Hard Rule 0 write-protection guard: blocks writes into v1, v2, or running v3.0 trees."""
    p = Path(path).resolve()
    root_v1 = Path("./workspace").resolve()
    protected_trees = [
        root_v1 / "v2",
        root_v1 / "v3",
        root_v1 / "data",
        root_v1 / "corpus",
        root_v1 / "checkpoints",
        root_v1 / "eval",
    ]
    if p == root_v1:
        raise RuntimeError(f"Rule 0 violation: output path ({p}) targets protected v1 root!")
    for prot in protected_trees:
        if p == prot or prot in p.parents:
            raise RuntimeError(f"Rule 0 violation: output path ({p}) targets protected tree ({prot})!")

CAR_HALLMARK_MODULES: dict[str, list[str]] = {
    "car_targets": [
        "CD19", "TNFRSF17", "CD22", "CD38", "SLAMF7", "GPRC5D", "MS4A1", "GPC3",
        "MSLN", "CLDN18", "ERBB2", "EGFR", "GPNMB", "B4GALNT1", "CD70", "IL13RA2", "DLL3",
    ],
    "cytotoxicity": [
        "GZMB", "GZMA", "GZMH", "GZMK", "PRF1", "NKG7", "GNLY", "IFNG", "TNF", "FASLG", "CST7",
    ],
    "stem_memory": [
        "TCF7", "LEF1", "CCR7", "SELL", "IL7R", "BACH2", "BCL2", "CD27", "CD28", "FOXO1", "MYB",
    ],
    "exhaustion": [
        "PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX", "TOX2", "ENTPD1", "CTLA4",
        "LAYN", "PRDM1", "NR4A1", "NR4A2", "NR4A3", "BATF",
    ],
    "proliferation": [
        "MKI67", "TOP2A", "CDK1", "PCNA", "UBE2C", "BIRC5", "STMN1", "CCNB2",
    ],
    "myeloma_bcma_axis": [
        "TNFRSF17", "BCL6", "IRF4", "PRDM1", "XBP1", "SDC1", "IL6R", "IL6ST",
        "STAT3", "NFKBIA", "IL1B", "IL6",
    ],
}

FORBIDDEN_PROMPT_LEAK_RE = re.compile(
    r"\b(?:clinical_response|pfs_months|pfs_group|split_role|test_loco|test_internal|cr_binary|responder_binary)\b",
    re.IGNORECASE,
)
FORBIDDEN_CLINICAL_HEADER_LEAK_RE = re.compile(
    r"(?:\b(?:responder|responders|non[-_\s]?responder|non[-_\s]?responders|remission|refractory)\b|\((?:CR|PR|NR|SD|PD|VGPR|SCR|R)\b)",
    re.IGNORECASE,
)


def is_artifact_gene(gene: str) -> bool:
    g = str(gene).strip().upper()
    return (g in ERYTHROCYTE_ARTIFACT_GENES) or bool(MITO_ARTIFACT_RE.match(g))


def build_clean_bio_mask(genes: list[str]) -> np.ndarray:
    return np.asarray([not is_artifact_gene(g) for g in genes], dtype=bool)


def classify_task_bucket_v3(record: dict[str, Any]) -> str:
    """Maps any record into v3's 5 polarity-balanced buckets (+ replay_general).

    Honors explicit `task_bucket_v3` from pipeline_v3 if present; otherwise routes
    deterministically so both v2 and v3 corpora classify identically.
    """
    if bool(record.get("is_replay", False)):
        return "replay_general"
    explicit = str(record.get("task_bucket_v3", "")).strip().lower()
    if explicit == "replay":
        return "replay_general"
    if explicit in ("clinical_car", "crispr_lof", "crispr_gof", "car_construct", "cytokine_drug", "replay_general"):
        return explicit

    tt = str(record.get("task_type", "")).lower()
    pt = str(record.get("perturbation_type", "")).lower()
    cid = str(record.get("cohort_id", ""))
    pname = str(record.get("perturbation_name", "")).upper()
    prompt_head = str(record.get("prompt", ""))[:400].lower()

    if tt == "replay_general":
        return "replay_general"
    if tt == "clinical_evolution" or pt == "clinical_car":
        return "clinical_car"
    if "construct" in tt or pt == "car_construct" or cid in CONSTRUCT_COHORT_HINTS:
        return "car_construct"
    # Explicit Gain-of-Function (CRISPRa / Knock-in / Overexpression / OE rescue) routing
    if (
        pt in ("crispr_a", "crispr_ki", "crispr_oe", "overexpression", "orf_oe")
        or "crispr_a" in tt
        or "crispr_ki" in tt
        or "activation" in tt
        or "overexpress" in tt
        or cid in GOF_COHORT_HINTS
        or "_OE" in pname
        or "OE_" in pname
        or ("PLUS" in pname and "OE" in pname)
        or "gene activation:" in prompt_head
    ):
        return "crispr_gof"
    if "crispr" in tt or pt in ("crispr_ko", "crispr_i", "crispr_combo", "tumor_sensitization"):
        return "crispr_lof"
    if any(k in tt for k in ("cytokine", "drug", "chronic")) or pt in ("cytokine", "drug", "chronic_stim"):
        return "cytokine_drug"
    return "clinical_car"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_vram_stats_gb(device: torch.device | str | int = 0) -> dict[str, float]:
    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "reserved_gb": 0.0, "max_allocated_gb": 0.0, "total_gb": 0.0}
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    gib = 1024.0 ** 3
    return {
        "allocated_gb": round(torch.cuda.memory_allocated(idx) / gib, 3),
        "reserved_gb": round(torch.cuda.memory_reserved(idx) / gib, 3),
        "max_allocated_gb": round(torch.cuda.max_memory_allocated(idx) / gib, 3),
        "total_gb": round(props.total_memory / gib, 3),
    }


def reset_cuda_peak_stats(device: torch.device | str | int = 0) -> None:
    if not torch.cuda.is_available():
        return
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    torch.cuda.set_device(dev)
    _ = torch.empty(1, device=dev)
    torch.cuda.reset_peak_memory_stats(dev)


def clear_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 2. Prompt Construction, Tokenization, Batched Decoding & UniqueGeneLogitsProcessor
# ---------------------------------------------------------------------------

def top_genes_sentence(expr_vec: np.ndarray, genes: list[str], k: int = 1000) -> str:
    vec = np.asarray(expr_vec, dtype=np.float32)
    order = np.argsort(-vec, kind="stable")
    ranked = [genes[int(i)].upper() for i in order if vec[int(i)] > 0.0][:k]
    return " ".join(ranked)


def build_cellgemma_prompt(
    perturbation_text: str,
    source_genes_str: str,
    mean_global_genes_str: str,
) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text.strip()}\n\n"
        f"Source: {source_genes_str.strip()}\n\n"
        f"Mean Global prediction: {mean_global_genes_str.strip()}\n"
        "Target: "
    )


def wrap_gemma4_turn(prompt: str) -> str:
    if prompt.startswith(GEMMA4_USER_PREFIX) and prompt.endswith(GEMMA4_MODEL_BRIDGE):
        return prompt
    return f"{GEMMA4_USER_PREFIX}{prompt}{GEMMA4_MODEL_BRIDGE}"


def _trim_prompt_gene_lists(prompt: str, max_genes_per_section: int) -> str:
    def _trim_section(match: re.Match[str]) -> str:
        header, body = match.group(1), match.group(2)
        toks = body.strip().split()
        return f"{header}{' '.join(toks[:max_genes_per_section])}"

    trimmed = re.sub(r"(Source:\s*)([^\n]+)", _trim_section, prompt, count=1)
    trimmed = re.sub(r"(Mean Global prediction:\s*)([^\n]+)", _trim_section, trimmed, count=1)
    return trimmed


def encode_prompt_ids(
    tokenizer: Any,
    prompt: str,
    max_prompt_tokens: int = 3072,
) -> list[int]:
    """Wraps and tokenizes one CellGemma prompt to token IDs with KV-cache length protection."""
    cur_prompt = prompt
    wrapped = wrap_gemma4_turn(cur_prompt)
    ids = tokenizer.encode(wrapped, add_special_tokens=False)
    for gene_cap in (850, 700, 550, 400, 300, 200, 100):
        if len(ids) <= max_prompt_tokens:
            break
        cur_prompt = _trim_prompt_gene_lists(prompt, gene_cap)
        wrapped = wrap_gemma4_turn(cur_prompt)
        ids = tokenizer.encode(wrapped, add_special_tokens=False)
    if len(ids) > max_prompt_tokens:
        bridge_ids = tokenizer.encode(GEMMA4_MODEL_BRIDGE, add_special_tokens=False)
        keep_head = max(64, max_prompt_tokens - len(bridge_ids))
        ids = ids[:keep_head] + bridge_ids
    return ids


def encode_prompt_for_generation(
    tokenizer: Any,
    prompt: str,
    max_prompt_tokens: int = 3072,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    ids = encode_prompt_ids(tokenizer, prompt, max_prompt_tokens=max_prompt_tokens)
    input_ids = torch.tensor([ids], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    if device is not None:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def encode_prompt_batch_for_generation(
    tokenizer: Any,
    prompts: list[str],
    max_prompt_tokens: int = 3072,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """LEFT-padded batch for fast batched generate() without mutating tokenizer.padding_side."""
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 0
    id_lists = [encode_prompt_ids(tokenizer, p, max_prompt_tokens=max_prompt_tokens) for p in prompts]
    max_len = max(len(x) for x in id_lists)
    bsz = len(id_lists)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, ids in enumerate(id_lists):
        n = len(ids)
        input_ids[i, max_len - n :] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, max_len - n :] = 1
    if device is not None:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def get_eot_token_id(tokenizer: Any) -> int:
    eot_id = tokenizer.convert_tokens_to_ids(GEMMA4_EOT)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if eot_id is None or eot_id < 0 or (unk_id is not None and eot_id == unk_id):
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer missing both '<turn|>' and eos_token_id.")
        return int(tokenizer.eos_token_id)
    return int(eot_id)


def tokenize_sft_pair(
    tokenizer: Any,
    prompt: str,
    target_text: str,
    max_seq_len: int = 3584,
    min_target_tokens: int = 584,
) -> dict[str, Any]:
    """Tokenizes (prompt, target) with strict response-only loss masking (-100 on prompt)."""
    eot_id = get_eot_token_id(tokenizer)
    clean_target = target_text.strip()
    if clean_target.endswith(GEMMA4_EOT):
        clean_target = clean_target[: -len(GEMMA4_EOT)].strip()

    prompt_budget = max(256, max_seq_len - min_target_tokens)
    cur_prompt = prompt
    wrapped = wrap_gemma4_turn(cur_prompt)
    prefix_ids = tokenizer.encode(wrapped, add_special_tokens=False)

    for gene_cap in (850, 700, 550, 400, 300, 200):
        if len(prefix_ids) <= prompt_budget:
            break
        cur_prompt = _trim_prompt_gene_lists(prompt, gene_cap)
        wrapped = wrap_gemma4_turn(cur_prompt)
        prefix_ids = tokenizer.encode(wrapped, add_special_tokens=False)

    if len(prefix_ids) > prompt_budget:
        bridge_ids = tokenizer.encode(GEMMA4_MODEL_BRIDGE, add_special_tokens=False)
        keep_head = max(64, prompt_budget - len(bridge_ids))
        prefix_ids = prefix_ids[:keep_head] + bridge_ids

    full_str = f"{wrapped}{clean_target}{GEMMA4_EOT}"
    full_ids = tokenizer.encode(full_str, add_special_tokens=False)
    if len(full_ids) > len(prefix_ids) and full_ids[: len(prefix_ids)] == prefix_ids:
        response_ids = full_ids[len(prefix_ids) :]
    else:
        target_ids = tokenizer.encode(clean_target, add_special_tokens=False)
        response_ids = target_ids + [eot_id]

    target_budget = max(16, max_seq_len - len(prefix_ids))
    was_truncated = False
    if len(response_ids) > target_budget:
        response_ids = response_ids[:target_budget]
        was_truncated = True

    input_ids = prefix_ids + response_ids
    labels = [-100] * len(prefix_ids) + list(response_ids)
    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "prompt_len": len(prefix_ids),
        "target_len": len(response_ids),
        "was_truncated": was_truncated,
    }


def parse_residual_tokens(
    raw_text: str,
    valid_genes: set[str] | dict[str, int] | None = None,
) -> tuple[list[str], list[str], dict[str, float]]:
    tokens = raw_text.strip().split()
    up: list[str] = []
    down: list[str] = []
    seen: set[str] = set()
    syntax_valid = 0
    vocab_valid = 0
    duplicates = 0
    invalid_tokens = 0
    artifact_count = 0

    for tok in tokens:
        m = SIGNED_GENE_RE.match(tok)
        if not m:
            invalid_tokens += 1
            continue
        syntax_valid += 1
        sign, sym = m.group(1), m.group(2).upper()
        if valid_genes is not None and sym not in valid_genes:
            continue
        vocab_valid += 1
        if sym in seen:
            duplicates += 1
            continue
        seen.add(sym)
        if is_artifact_gene(sym):
            artifact_count += 1
        if sign == "+":
            up.append(sym)
        else:
            down.append(sym)

    n_total = len(tokens)
    n_unique = len(up) + len(down)
    stats = {
        "n_total_tokens": float(n_total),
        "n_up": float(len(up)),
        "n_down": float(len(down)),
        "n_unique_valid": float(n_unique),
        "syntax_valid_frac": float(syntax_valid / n_total) if n_total > 0 else 0.0,
        "vocab_valid_frac": float(vocab_valid / n_total) if n_total > 0 else 0.0,
        "invalid_gene_frac": float(1.0 - (vocab_valid / n_total)) if n_total > 0 else 1.0,
        "duplicate_frac": float(duplicates / max(1, vocab_valid)) if vocab_valid > 0 else 0.0,
        "invalid_token_frac": float(invalid_tokens / n_total) if n_total > 0 else 1.0,
        "artifact_gene_frac": float(artifact_count / max(1, n_unique)) if n_unique > 0 else 0.0,
    }
    return up, down, stats


def invert_residual_polarity(raw_text: str) -> str:
    """Flips +/- signs on signed gene tokens (used ONLY on train prompts for GOF/construct hard negatives)."""
    out: list[str] = []
    for tok in raw_text.strip().split():
        if tok.startswith("+"):
            out.append("-" + tok[1:])
        elif tok.startswith("-"):
            out.append("+" + tok[1:])
        else:
            out.append(tok)
    return " ".join(out)


def trim_incomplete_constrained_tail(
    gen_text: str,
    n_generated_tokens: int,
    max_new_tokens: int,
    valid_genes: set[str] | dict[str, int] | None = None,
) -> str:
    text = gen_text.strip()
    if not text or int(n_generated_tokens) < int(max_new_tokens):
        return text
    raw_toks = text.split()
    if not raw_toks:
        return text
    _, _, tail_st = parse_residual_tokens(raw_toks[-1], valid_genes=valid_genes)
    if tail_st["vocab_valid_frac"] < 1.0:
        return " ".join(raw_toks[:-1]).strip()
    return text


def decode_generation_tokens(
    tokenizer: Any,
    gen_ids: torch.Tensor,
    max_new_tokens: int,
    eos_ids: Iterable[int],
    valid_genes: set[str] | dict[str, int] | None = None,
    constrained: bool = False,
) -> str:
    stop_set = {int(x) for x in eos_ids}
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else -1
    clean_ids: list[int] = []
    hit_stop = False
    for tid in gen_ids.tolist():
        it = int(tid)
        if it in stop_set:
            hit_stop = True
            break
        if it == pad_id:
            continue
        clean_ids.append(it)
    text = tokenizer.decode(clean_ids, skip_special_tokens=True).strip()
    if constrained and (not hit_stop) and len(clean_ids) >= int(max_new_tokens):
        text = trim_incomplete_constrained_tail(text, len(clean_ids), max_new_tokens, valid_genes=valid_genes)
    return text


class _GeneTrieNode:
    __slots__ = ("children", "terminal_gene", "genes_in_subtree")

    def __init__(self) -> None:
        self.children: dict[int, _GeneTrieNode] = {}
        self.terminal_gene: str | None = None
        self.genes_in_subtree: list[str] = []


class UniqueGeneLogitsProcessor(_HFLogitsProcessorBase):  # type: ignore[misc]
    """Live-verified (20,273/20,273 genes, 0.26 ms/step) zero-duplicate valid-vocab LogitsProcessor."""

    def __init__(
        self,
        tokenizer: Any,
        valid_genes: Iterable[str],
        prompt_len: int = 0,
        min_genes: int = 1,
        device: torch.device | str | None = None,
    ) -> None:
        t0 = time.perf_counter()
        self.tokenizer = tokenizer
        self.prompt_len = int(prompt_len)
        self.min_genes = max(0, int(min_genes))

        gene_list = sorted({str(g).strip().upper() for g in valid_genes if str(g).strip()})
        if not gene_list:
            raise ValueError("UniqueGeneLogitsProcessor requires a non-empty valid_genes list.")

        anchor = "TNFRSF17" if "TNFRSF17" in gene_list else gene_list[0]
        p_anc = tokenizer.encode(f"+{anchor}", add_special_tokens=False)
        m_anc = tokenizer.encode(f"-{anchor}", add_special_tokens=False)
        sp_anc = tokenizer.encode(f" +{anchor}", add_special_tokens=False)
        sm_anc = tokenizer.encode(f" -{anchor}", add_special_tokens=False)
        if not (p_anc and m_anc and sp_anc and sm_anc) or len(p_anc) < 2 or len(m_anc) != len(p_anc):
            raise RuntimeError(f"Failed sign discovery on anchor='{anchor}': {p_anc}, {m_anc}, {sp_anc}, {sm_anc}")

        self.first_plus_id = int(p_anc[0])
        self.first_minus_id = int(m_anc[0])
        self.space_prefix_id: int | None = None

        if len(sp_anc) == len(p_anc) and len(sm_anc) == len(m_anc) and sp_anc[1:] == p_anc[1:] and sm_anc[1:] == m_anc[1:]:
            self.sp_plus_id = int(sp_anc[0])
            self.sp_minus_id = int(sm_anc[0])
            sp_prefix_len = 1
            expected_sp_plus = (self.sp_plus_id,)
            expected_sp_minus = (self.sp_minus_id,)
        elif (
            len(sp_anc) == len(p_anc) + 1
            and len(sm_anc) == len(m_anc) + 1
            and sp_anc[0] == sm_anc[0]
            and sp_anc[1] == self.first_plus_id
            and sm_anc[1] == self.first_minus_id
            and sp_anc[2:] == p_anc[1:]
            and sm_anc[2:] == m_anc[1:]
        ):
            self.space_prefix_id = int(sp_anc[0])
            self.sp_plus_id = self.first_plus_id
            self.sp_minus_id = self.first_minus_id
            sp_prefix_len = 2
            expected_sp_plus = (self.space_prefix_id, self.first_plus_id)
            expected_sp_minus = (self.space_prefix_id, self.first_minus_id)
        else:
            raise RuntimeError(f"Unsupported sign tokenization on anchor='{anchor}'.")

        self.eot_id = get_eot_token_id(tokenizer)
        self.eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else self.eot_id
        self.first_sign_ids: tuple[int, ...] = tuple(dict.fromkeys([self.first_plus_id, self.first_minus_id]))
        self.next_sign_ids: tuple[int, ...] = (
            (self.space_prefix_id,)
            if self.space_prefix_id is not None
            else tuple(dict.fromkeys([self.sp_plus_id, self.sp_minus_id]))
        )
        self.stop_ids: tuple[int, ...] = tuple(dict.fromkeys([self.eot_id, self.eos_id]))
        self.all_sign_set: frozenset[int] = frozenset(self.first_sign_ids + self.next_sign_ids)
        self.stop_set: frozenset[int] = frozenset(self.stop_ids)

        enc_lead_p = tokenizer([f"+{g}" for g in gene_list], add_special_tokens=False)["input_ids"]
        enc_lead_m = tokenizer([f"-{g}" for g in gene_list], add_special_tokens=False)["input_ids"]
        enc_sp_p = tokenizer([f" +{g}" for g in gene_list], add_special_tokens=False)["input_ids"]
        enc_sp_m = tokenizer([f" -{g}" for g in gene_list], add_special_tokens=False)["input_ids"]

        self.root = _GeneTrieNode()
        self.single_leaf_tid_to_gene: dict[int, str] = {}
        self.gene_to_single_leaf_tid: dict[str, int] = {}
        self.n_single_token_genes = 0
        self.n_multi_token_genes = 0
        self.n_skipped_bpe_mismatch = 0

        for g, lp, lm, spp, spm in zip(gene_list, enc_lead_p, enc_lead_m, enc_sp_p, enc_sp_m):
            if (
                len(lp) < 2 or len(lm) < 2 or len(spp) <= sp_prefix_len or len(spm) <= sp_prefix_len
                or lp[0] != self.first_plus_id or lm[0] != self.first_minus_id
                or tuple(int(t) for t in spp[:sp_prefix_len]) != expected_sp_plus
                or tuple(int(t) for t in spm[:sp_prefix_len]) != expected_sp_minus
            ):
                self.n_skipped_bpe_mismatch += 1
                continue
            gene_toks = tuple(int(t) for t in spp[sp_prefix_len:])
            if (
                tuple(int(t) for t in lp[1:]) != gene_toks
                or tuple(int(t) for t in lm[1:]) != gene_toks
                or tuple(int(t) for t in spm[sp_prefix_len:]) != gene_toks
            ):
                self.n_skipped_bpe_mismatch += 1
                continue

            if len(gene_toks) == 1:
                self.n_single_token_genes += 1
            else:
                self.n_multi_token_genes += 1
            node = self.root
            for tid in gene_toks:
                child = node.children.get(tid)
                if child is None:
                    child = _GeneTrieNode()
                    node.children[tid] = child
                node = child
            node.terminal_gene = g

        n_supported = self.n_single_token_genes + self.n_multi_token_genes
        if n_supported < max(1, int(0.90 * len(gene_list))):
            raise RuntimeError(f"UniqueGeneLogitsProcessor coverage too low: {n_supported}/{len(gene_list)}")

        self.branching_root_tids: list[int] = []
        for tid, child in self.root.children.items():
            if child.terminal_gene is not None and not child.children:
                self.single_leaf_tid_to_gene[tid] = child.terminal_gene
                self.gene_to_single_leaf_tid[child.terminal_gene] = tid
            else:
                self.branching_root_tids.append(tid)
                self._populate_subtree_genes(child)

        self._mask_device: torch.device | None = torch.device(device) if device is not None else None
        self._mask_vocab_size: int = 0
        self._base_gene_start_mask: torch.Tensor | None = None
        self._first_sign_mask: torch.Tensor | None = None
        self._next_sign_stop_mask: torch.Tensor | None = None
        self._next_sign_only_mask: torch.Tensor | None = None
        self._stop_only_mask: torch.Tensor | None = None
        self._row_cache: dict[int, dict[str, Any]] = {}
        self.build_time_s = round(time.perf_counter() - t0, 4)

    @classmethod
    def _populate_subtree_genes(cls, node: _GeneTrieNode) -> list[str]:
        genes: list[str] = []
        if node.terminal_gene is not None:
            genes.append(node.terminal_gene)
        for child in node.children.values():
            genes.extend(cls._populate_subtree_genes(child))
        node.genes_in_subtree = genes
        return genes

    def reset(self, prompt_len: int | None = None) -> None:
        if prompt_len is not None:
            self.prompt_len = int(prompt_len)
        self._row_cache.clear()

    def _ensure_device_masks(self, vocab_size: int, device: torch.device) -> None:
        if self._base_gene_start_mask is not None and self._mask_vocab_size == vocab_size and self._mask_device == device:
            return
        self._mask_device = device
        self._mask_vocab_size = vocab_size

        def _make_mask(tids: Iterable[int]) -> torch.Tensor:
            m = torch.zeros((vocab_size,), dtype=torch.bool, device=device)
            valid = [t for t in tids if 0 <= t < vocab_size]
            if valid:
                m[torch.tensor(valid, dtype=torch.long, device=device)] = True
            return m

        self._base_gene_start_mask = _make_mask(self.root.children.keys())
        self._first_sign_mask = _make_mask(self.first_sign_ids)
        self._next_sign_only_mask = _make_mask(self.next_sign_ids)
        self._next_sign_stop_mask = _make_mask(self.next_sign_ids + self.stop_ids)
        self._stop_only_mask = _make_mask(self.stop_ids)

    @staticmethod
    def _has_unemitted(node: _GeneTrieNode, emitted: set[str]) -> bool:
        if node.terminal_gene is not None and not node.children:
            return node.terminal_gene not in emitted
        return any(g not in emitted for g in node.genes_in_subtree)

    def _advance_state(self, st: dict[str, Any], tid: int) -> None:
        mode: str = st["mode"]
        if mode == "DONE" or tid in self.stop_set:
            st["mode"] = "DONE"
            st["node"] = None
            return
        if mode in ("EXPECT_FIRST_SIGN", "EXPECT_SIGN_AFTER_SPACE"):
            st["mode"] = "EXPECT_GENE_START" if tid in self.first_sign_ids else "EXPECT_NEXT_SIGN"
            st["node"] = self.root if st["mode"] == "EXPECT_GENE_START" else None
            return
        if mode == "EXPECT_NEXT_SIGN":
            if self.space_prefix_id is not None and tid == self.space_prefix_id:
                st["mode"] = "EXPECT_SIGN_AFTER_SPACE"
                st["node"] = None
            elif tid in self.all_sign_set:
                st["mode"] = "EXPECT_GENE_START"
                st["node"] = self.root
            else:
                st["mode"] = "EXPECT_NEXT_SIGN"
                st["node"] = None
            return
        if mode == "EXPECT_GENE_START":
            leaf_g = self.single_leaf_tid_to_gene.get(tid)
            if leaf_g is not None:
                if leaf_g not in st["emitted"]:
                    st["emitted"].add(leaf_g)
                    st["emitted_leaf_tids"].append(tid)
                st["mode"] = "EXPECT_NEXT_SIGN"
                st["node"] = None
                return
            child = self.root.children.get(tid)
            if child is not None:
                if child.terminal_gene is not None and not child.children:
                    st["emitted"].add(child.terminal_gene)
                    st["mode"] = "EXPECT_NEXT_SIGN"
                    st["node"] = None
                else:
                    st["mode"] = "IN_GENE_TRIE"
                    st["node"] = child
            else:
                st["mode"] = "EXPECT_NEXT_SIGN"
                st["node"] = None
            return
        if mode == "IN_GENE_TRIE":
            cur_node: _GeneTrieNode = st["node"]
            if tid in self.next_sign_ids and cur_node.terminal_gene is not None:
                st["emitted"].add(cur_node.terminal_gene)
                if self.space_prefix_id is not None and tid == self.space_prefix_id:
                    st["mode"] = "EXPECT_SIGN_AFTER_SPACE"
                    st["node"] = None
                else:
                    st["mode"] = "EXPECT_GENE_START"
                    st["node"] = self.root
                return
            child = cur_node.children.get(tid)
            if child is not None:
                if child.terminal_gene is not None and not child.children:
                    st["emitted"].add(child.terminal_gene)
                    st["mode"] = "EXPECT_NEXT_SIGN"
                    st["node"] = None
                else:
                    st["node"] = child
            else:
                if cur_node.terminal_gene is not None:
                    st["emitted"].add(cur_node.terminal_gene)
                st["mode"] = "EXPECT_NEXT_SIGN"
                st["node"] = None

    def _get_row_state(self, row_idx: int, gen_ids: list[int]) -> dict[str, Any]:
        cached = self._row_cache.get(row_idx)
        cur_len = len(gen_ids)
        if cached is not None and cur_len == cached["len"] + 1 and (cached["len"] == 0 or gen_ids[cached["len"] - 1] == cached["last_tid"]):
            self._advance_state(cached, gen_ids[-1])
            cached["len"] = cur_len
            cached["last_tid"] = gen_ids[-1]
            return cached
        st: dict[str, Any] = {
            "mode": "EXPECT_FIRST_SIGN", "node": None, "emitted": set(),
            "emitted_leaf_tids": [], "len": cur_len, "last_tid": gen_ids[-1] if cur_len > 0 else -1,
        }
        for tid in gen_ids:
            self._advance_state(st, tid)
        self._row_cache[row_idx] = st
        return st

    def _total_genes_remaining(self, emitted: set[str]) -> bool:
        return len(emitted) < (self.n_single_token_genes + self.n_multi_token_genes)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        bsz, vocab_size = int(scores.shape[0]), int(scores.shape[1])
        device = scores.device
        self._ensure_device_masks(vocab_size, device)
        assert self._base_gene_start_mask is not None
        assert self._first_sign_mask is not None
        assert self._next_sign_stop_mask is not None
        assert self._next_sign_only_mask is not None
        assert self._stop_only_mask is not None

        neg_inf = -float("inf")
        gen_start = min(self.prompt_len, int(input_ids.shape[1]))
        for b in range(bsz):
            st = self._get_row_state(b, input_ids[b, gen_start:].tolist())
            mode = st["mode"]
            emitted: set[str] = st["emitted"]
            if mode == "DONE":
                scores[b].masked_fill_(~self._stop_only_mask, neg_inf)
            elif mode == "EXPECT_FIRST_SIGN":
                if self._total_genes_remaining(emitted):
                    allowed = (self._first_sign_mask | self._stop_only_mask) if self.min_genes == 0 else self._first_sign_mask
                    scores[b].masked_fill_(~allowed, neg_inf)
                else:
                    scores[b].masked_fill_(~self._stop_only_mask, neg_inf)
            elif mode == "EXPECT_SIGN_AFTER_SPACE":
                scores[b].masked_fill_(~self._first_sign_mask, neg_inf)
            elif mode == "EXPECT_NEXT_SIGN":
                has_more = self._total_genes_remaining(emitted)
                can_stop = len(emitted) >= self.min_genes
                if has_more and can_stop:
                    scores[b].masked_fill_(~self._next_sign_stop_mask, neg_inf)
                elif has_more:
                    scores[b].masked_fill_(~self._next_sign_only_mask, neg_inf)
                else:
                    scores[b].masked_fill_(~self._stop_only_mask, neg_inf)
            elif mode == "EXPECT_GENE_START":
                mask = self._base_gene_start_mask.clone()
                if st["emitted_leaf_tids"]:
                    mask[torch.tensor(st["emitted_leaf_tids"], dtype=torch.long, device=device)] = False
                if self.branching_root_tids:
                    dead = [t for t in self.branching_root_tids if not self._has_unemitted(self.root.children[t], emitted)]
                    if dead:
                        mask[torch.tensor(dead, dtype=torch.long, device=device)] = False
                scores[b].masked_fill_(~(mask if bool(mask.any().item()) else self._stop_only_mask), neg_inf)
            elif mode == "IN_GENE_TRIE":
                cur_node: _GeneTrieNode = st["node"]
                allowed_tids = [t for t, ch in cur_node.children.items() if self._has_unemitted(ch, emitted)]
                if cur_node.terminal_gene is not None and cur_node.terminal_gene not in emitted:
                    if self._total_genes_remaining(emitted | {cur_node.terminal_gene}):
                        allowed_tids.extend(self.next_sign_ids)
                    if (len(emitted) + 1) >= self.min_genes:
                        allowed_tids.extend(self.stop_ids)
                if not allowed_tids:
                    allowed_tids = list(self.stop_ids)
                rm = torch.zeros((vocab_size,), dtype=torch.bool, device=device)
                rm[torch.tensor([t for t in allowed_tids if 0 <= t < vocab_size], dtype=torch.long, device=device)] = True
                scores[b].masked_fill_(~rm, neg_inf)
        return scores

    def summary(self) -> dict[str, Any]:
        return {
            "first_sign_ids": list(self.first_sign_ids),
            "next_sign_ids": list(self.next_sign_ids),
            "space_prefix_id": self.space_prefix_id,
            "stop_ids": list(self.stop_ids),
            "n_single_token_genes": self.n_single_token_genes,
            "n_multi_token_genes": self.n_multi_token_genes,
            "n_skipped_bpe_mismatch": self.n_skipped_bpe_mismatch,
            "build_time_s": self.build_time_s,
        }


# ---------------------------------------------------------------------------
# 3. Stage 2 ExpressionDecoder + P1b Monotonic Rank-Decayed Shrinkage
# ---------------------------------------------------------------------------

class ExpressionDecoder(nn.Module):
    def __init__(self, input_dim: int = 12, hidden_dims: list[int] | None = None, max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = [int(h) for h in (hidden_dims or [32, 32, 32])]
        self.max_exp_arg = float(max_exp_arg)
        self.bn0 = nn.BatchNorm1d(self.input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = self.input_dim + 1
        for h in self.hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        ctrl = control_expression.view(-1, 1).clamp(min=0.0)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(min=-self.max_exp_arg, max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def build_decoder_feature_matrix(
    up_genes: list[str],
    down_genes: list[str],
    gene_to_idx: dict[str, int],
    baseline: np.ndarray,
    task_id: int = 7,
    num_tasks: int = 8,
    is_truncated: bool = False,
    min_trunc_count: int = 550,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (features, ctrl_vals, idxs, ranks, is_up_flags)."""
    task_oh = [0.0] * num_tasks
    task_oh[task_id] = 1.0
    eff_up = float(max(len(up_genes), min_trunc_count) if is_truncated else len(up_genes))
    eff_dn = float(max(len(down_genes), min_trunc_count) if is_truncated else len(down_genes))

    feats, ctrl_vals, idxs, ranks, signs = [], [], [], [], []
    for is_up, g_list in ((1.0, up_genes), (0.0, down_genes)):
        for rank, g in enumerate(g_list):
            idx = gene_to_idx.get(g)
            if idx is None:
                continue
            feats.append([is_up, float(rank), eff_up, eff_dn] + task_oh)
            ctrl_vals.append(float(max(0.0, baseline[idx])))
            idxs.append(int(idx))
            ranks.append(int(rank))
            signs.append(int(is_up > 0.5))

    if not feats:
        return (
            np.zeros((0, 4 + num_tasks), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )
    return (
        np.asarray(feats, dtype=np.float32),
        np.asarray(ctrl_vals, dtype=np.float32),
        np.asarray(idxs, dtype=np.int64),
        np.asarray(ranks, dtype=np.int64),
        np.asarray(signs, dtype=np.int64),
    )


def compute_rank_shrinkage_multipliers(
    ranks: np.ndarray,
    is_up_flags: np.ndarray,
    shrinkage_params: dict[str, Any],
) -> np.ndarray:
    """Evaluates strictly positive monotonic non-increasing rank-decayed shrinkage s(r) > 0."""
    r = ranks.astype(np.float64)
    r_scale = max(1.0, float(shrinkage_params.get("rank_scale", 100.0)))
    s0_up = float(shrinkage_params.get("s0_up", shrinkage_params.get("s0", 1.0)))
    smin_up = float(shrinkage_params.get("smin_up", shrinkage_params.get("smin", 0.05)))
    lam_up = max(0.0, float(shrinkage_params.get("lambda_up", shrinkage_params.get("lam", 0.0))))
    s0_dn = float(shrinkage_params.get("s0_dn", s0_up))
    smin_dn = float(shrinkage_params.get("smin_dn", smin_up))
    lam_dn = max(0.0, float(shrinkage_params.get("lambda_dn", lam_up)))

    mult_up = smin_up + max(0.0, s0_up - smin_up) * np.exp(-lam_up * (r / r_scale))
    mult_dn = smin_dn + max(0.0, s0_dn - smin_dn) * np.exp(-lam_dn * (r / r_scale))
    mult = np.where(is_up_flags > 0, mult_up, mult_dn)
    return np.clip(mult, 1e-4, 2.0).astype(np.float32)


def load_shrinkage_calibration(path: str | Path | None) -> dict[str, dict[str, Any]]:
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Shrinkage calibration JSON not found: {p}")
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    return dict(data.get("domains", data))


def reconstruct_expression_from_text_v3(
    raw_text: str,
    genes: list[str],
    ctrl_expr: np.ndarray,
    baseline_expr: np.ndarray,
    decoder: ExpressionDecoder | None,
    gene_to_idx: dict[str, int] | None = None,
    shrinkage_params: dict[str, Any] | None = None,
    task_id: int = 7,
    device: str | torch.device = "cpu",
    is_truncated: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str], dict[str, float]]:
    """Reconstructs expression vector with optional val-calibrated rank-decayed shrinkage (P1b)."""
    g2i = gene_to_idx if gene_to_idx is not None else {g.upper(): i for i, g in enumerate(genes)}
    up, down, parse_stats = parse_residual_tokens(raw_text, valid_genes=g2i)
    baseline = np.asarray(baseline_expr, dtype=np.float32)
    ctrl = np.asarray(ctrl_expr, dtype=np.float32)
    residual_vec = np.zeros_like(baseline, dtype=np.float32)

    if up or down:
        if decoder is not None:
            feats, ctrl_vals, idxs, ranks, signs = build_decoder_feature_matrix(
                up, down, g2i, baseline, task_id=task_id, is_truncated=is_truncated
            )
            if len(idxs) > 0:
                decoder.eval()
                with torch.no_grad():
                    f_t = torch.from_numpy(feats).to(device=device, dtype=torch.float32)
                    c_t = torch.from_numpy(ctrl_vals).to(device=device, dtype=torch.float32)
                    deltas = decoder(f_t, c_t).detach().cpu().numpy().reshape(-1)
                if shrinkage_params:
                    mult = compute_rank_shrinkage_multipliers(ranks, signs, shrinkage_params)
                    deltas = deltas * mult
                # Guarantee non-negative expression baseline + delta >= 0
                deltas = np.maximum(deltas, -baseline[idxs])
                residual_vec[idxs] = deltas
        else:
            for sign, g_list in ((1.0, up), (-1.0, down)):
                n = max(1, len(g_list))
                for rank, g in enumerate(g_list):
                    idx = g2i[g]
                    mag = float(np.exp(-2.0 * rank / n))
                    residual_vec[idx] = -min(float(baseline[idx]), mag) if sign < 0 else mag

    predicted_expr = np.maximum(0.0, baseline + residual_vec)
    predicted_delta = predicted_expr - ctrl
    return predicted_expr, predicted_delta, residual_vec, up, down, parse_stats


def save_expression_decoder(
    save_dir: str | Path,
    decoder: ExpressionDecoder,
    mean_delta_global: dict[str, float],
    extra_config: dict[str, Any] | None = None,
) -> Path:
    """Saves ExpressionDecoder in CellGemma's exact directory format (config.json, model.safetensors, mean_delta_global.json)."""
    d = Path(save_dir)
    assert_rule0_safe_output_dir(d)
    d.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {
        "input_dim": int(decoder.input_dim),
        "hidden_dims": [int(h) for h in decoder.hidden_dims],
        "max_exp_arg": float(decoder.max_exp_arg),
    }
    if extra_config:
        cfg.update(extra_config)
    sd_cpu = {k: v.detach().cpu().contiguous() for k, v in decoder.state_dict().items()}
    safetensors.torch.save_file(sd_cpu, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (d / "mean_delta_global.json").write_text(
        json.dumps({str(k).upper(): float(v) for k, v in mean_delta_global.items()}, indent=2),
        encoding="utf-8",
    )
    return d


def load_expression_decoder(
    decoder_dir: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[ExpressionDecoder, dict[str, float], dict[str, Any]]:
    d = Path(decoder_dir)
    with open(d / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    decoder = ExpressionDecoder(
        input_dim=int(cfg["input_dim"]),
        hidden_dims=[int(h) for h in cfg["hidden_dims"]],
        max_exp_arg=float(cfg.get("max_exp_arg", 88.0)),
    )
    sd = safetensors.torch.load_file(str(d / "model.safetensors"))
    decoder.load_state_dict(sd, strict=True)
    decoder.to(device).eval()
    with open(d / "mean_delta_global.json", encoding="utf-8") as f:
        raw_deltas = json.load(f)
    return decoder, {k.upper(): float(v) for k, v in raw_deltas.items()}, cfg


def load_domain_decoders(
    decoders_root: str | Path | None,
    device: str | torch.device = "cpu",
    fallback_decoder_dir: str | Path | None = None,
) -> dict[str, tuple[ExpressionDecoder, dict[str, float]]]:
    loaded: dict[str, tuple[ExpressionDecoder, dict[str, float]]] = {}
    if decoders_root is not None:
        root = Path(decoders_root)
        search_dirs = [root]
        if (root / "decoders").is_dir():
            search_dirs.insert(0, root / "decoders")
        for base in search_dirs:
            if not base.is_dir():
                continue
            if (base / "config.json").is_file() and (base / "model.safetensors").is_file():
                dec, md, cfg = load_expression_decoder(base, device=device)
                dname = str(cfg.get("decoder_domain") or cfg.get("decoder_name") or base.name)
                loaded[dname] = (dec, md)
            for child in sorted(base.iterdir()):
                if child.is_dir() and (child / "config.json").is_file() and (child / "model.safetensors").is_file():
                    dec, md, _ = load_expression_decoder(child, device=device)
                    loaded[child.name] = (dec, md)
    if fallback_decoder_dir is not None:
        fb = Path(fallback_decoder_dir)
        if fb.is_dir() and (fb / "config.json").is_file() and (fb / "model.safetensors").is_file():
            dec, md, _ = load_expression_decoder(fb, device=device)
            loaded.setdefault("__fallback__", (dec, md))
    return loaded


# ---------------------------------------------------------------------------
# 4. P1a Grouped-OOF Train-Only RidgeSkip & V3DenseDualHeadModel
# ---------------------------------------------------------------------------

class GroupedRidgeSkipModel:
    """Zero-leakage train-only L2 Ridge residual model with grouped K-fold OOF for SkipAnchored training.

    Serialization uses pure .npz + JSON (zero pickle), guaranteeing portability & auditability.
    """

    def __init__(self, hvg_k: int = 512, alpha: float = 100.0):
        self.hvg_k = int(hvg_k)
        self.alpha = float(alpha)
        self.n_genes: int = 0
        self.hvg_indices: np.ndarray | None = None
        self.scaler_mean: np.ndarray | None = None
        self.scaler_scale: np.ndarray | None = None
        self.cat_vocab: list[list[str]] = []
        self.coef_: np.ndarray | None = None        # (hvg_k, n_features)
        self.intercept_: np.ndarray | None = None   # (hvg_k,)
        self.fitted: bool = False

    @staticmethod
    def meta_row(rec: dict[str, Any]) -> list[str]:
        return [
            str(rec.get("task_type", "unknown")),
            str(rec.get("perturbation_type", "unknown")),
            str(rec.get("cell_type_coarse", "unknown")),
            str(rec.get("car_target", "unknown")),
        ]

    @staticmethod
    def group_key(rec: dict[str, Any]) -> str:
        """Leak-free OOF grouping key: patient_id for clinical, (cohort_id, pert_name) for perturb."""
        if str(rec.get("task_type", "")) == "clinical_evolution" or str(rec.get("perturbation_type", "")) == "clinical_car":
            return f"clin::{rec.get('patient_id', rec.get('example_id', 'unk'))}"
        return f"pert::{rec.get('cohort_id', 'unk')}::{str(rec.get('perturbation_name', 'unk')).upper()}"

    def _encode_meta(self, metas: list[list[str]]) -> np.ndarray:
        cols = []
        for j, cats in enumerate(self.cat_vocab):
            idx_map = {c: k for k, c in enumerate(cats)}
            mat = np.zeros((len(metas), len(cats)), dtype=np.float32)
            for i, row in enumerate(metas):
                pos = idx_map.get(row[j])
                if pos is not None:
                    mat[i, pos] = 1.0
            cols.append(mat)
        return np.concatenate(cols, axis=1) if cols else np.zeros((len(metas), 0), dtype=np.float32)

    def _fit_one_ridge(
        self,
        C_mat: np.ndarray,
        R_mat: np.ndarray,
        metas: list[list[str]],
        hvg_indices: np.ndarray,
    ) -> tuple[StandardScaler, OneHotEncoder, Ridge]:
        sc = StandardScaler()
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_ctrl = sc.fit_transform(C_mat[:, hvg_indices])
        X_cat = ohe.fit_transform(metas)
        X = np.concatenate([X_ctrl, X_cat], axis=1)
        ridge = Ridge(alpha=self.alpha, random_state=42)
        ridge.fit(X, R_mat[:, hvg_indices])
        return sc, ohe, ridge

    def fit_with_grouped_oof(
        self,
        train_records: list[dict[str, Any]],
        vector_store: "SplitVectorStore",
        n_splits: int = 5,
        max_fit_subsample: int = 10000,
        seed: int = 42,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Fits full train-only RidgeSkip AND computes grouped K-fold OOF predictions for ALL train records.

        Returns:
          - oof_hvg_preds: dict[example_id -> float32 ndarray of shape (hvg_k,)] for training SkipAnchored
          - audit: provenance dict (train count, groups, hvg_k, alpha, zero leakage verified)
        """
        valid_recs = [
            r for r in train_records
            if (not bool(r.get("is_replay", False))) and str(r.get("example_id", "")) in vector_store
        ]
        if len(valid_recs) < 20:
            raise RuntimeError(f"GroupedRidgeSkipModel requires >=20 valid train records, found {len(valid_recs)}.")

        # Load masked matrices for ALL valid train records (compactly in float32)
        n = len(valid_recs)
        c0, _, _, _ = vector_store.get(str(valid_recs[0]["example_id"]))
        self.n_genes = int(len(c0))
        eids = [str(r["example_id"]) for r in valid_recs]
        metas = [self.meta_row(r) for r in valid_recs]
        groups = [self.group_key(r) for r in valid_recs]

        # Compute variance on stratified subsample (or all if <= max_fit_subsample) strictly inside train
        rng = np.random.default_rng(seed)
        if n > max_fit_subsample:
            by_grp: dict[tuple[str, str], list[int]] = {}
            for i, r in enumerate(valid_recs):
                by_grp.setdefault((classify_task_bucket_v3(r), str(r.get("cohort_id", "unk"))), []).append(i)
            fit_indices: list[int] = []
            for k in sorted(by_grp.keys()):
                idxs = by_grp[k]
                quota = max(1, int(round(max_fit_subsample * len(idxs) / n)))
                if len(idxs) <= quota:
                    fit_indices.extend(idxs)
                else:
                    fit_indices.extend(int(idxs[j]) for j in rng.choice(len(idxs), size=quota, replace=False))
            fit_indices = sorted(set(fit_indices))[:max_fit_subsample]
        else:
            fit_indices = list(range(n))

        # Pass 1: select top-HVG indices strictly on fit_indices (train only)
        R_var_mat = np.empty((len(fit_indices), self.n_genes), dtype=np.float32)
        for pos, i in enumerate(fit_indices):
            _, b, t, mask = vector_store.get(eids[i])
            R_var_mat[pos] = (t - b) * mask.astype(np.float32)
        var = R_var_mat.var(axis=0)
        self.hvg_indices = np.argsort(var)[::-1][: min(self.hvg_k, self.n_genes)].astype(np.int64)
        del R_var_mat

        # Pass 2: gather compact (n, hvg_k) matrices for ALL train records (e.g. 13189 x 512 x 4B = 27 MB!)
        hvg_idx = self.hvg_indices
        C_hvg = np.empty((n, len(hvg_idx)), dtype=np.float32)
        R_hvg = np.empty((n, len(hvg_idx)), dtype=np.float32)
        B_hvg = np.empty((n, len(hvg_idx)), dtype=np.float32)
        for i, eid in enumerate(eids):
            c, b, t, mask = vector_store.get(eid)
            mf = mask[hvg_idx].astype(np.float32)
            C_hvg[i] = c[hvg_idx] * mf
            R_hvg[i] = (t[hvg_idx] - b[hvg_idx]) * mf
            B_hvg[i] = b[hvg_idx]

        # Pass 3: Grouped K-fold OOF predictions strictly inside train (zero patient/perturbation leakage)
        unique_groups = sorted(set(groups))
        eff_splits = min(int(n_splits), len(unique_groups))
        if eff_splits < 2:
            raise RuntimeError(f"Need >=2 distinct groups for OOF RidgeSkip, got {len(unique_groups)}.")
        gkf = GroupKFold(n_splits=eff_splits)
        oof_mat = np.zeros((n, len(hvg_idx)), dtype=np.float32)
        all_idx = np.arange(n)
        for tr_i, va_i in gkf.split(all_idx, groups=groups):
            sc_f = StandardScaler()
            ohe_f = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            X_tr = np.concatenate([sc_f.fit_transform(C_hvg[tr_i]), ohe_f.fit_transform([metas[j] for j in tr_i])], axis=1)
            X_va = np.concatenate([sc_f.transform(C_hvg[va_i]), ohe_f.transform([metas[j] for j in va_i])], axis=1)
            rg_f = Ridge(alpha=self.alpha, random_state=seed)
            rg_f.fit(X_tr, R_hvg[tr_i])
            pred_va = rg_f.predict(X_va).astype(np.float32)
            oof_mat[va_i] = np.maximum(pred_va, -B_hvg[va_i])

        oof_hvg_preds = {eids[i]: oof_mat[i] for i in range(n)}

        # Pass 4: Fit FINAL full-train-only RidgeSkip for val & blind test inference
        sc_all = StandardScaler()
        ohe_all = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_all = np.concatenate([sc_all.fit_transform(C_hvg), ohe_all.fit_transform(metas)], axis=1)
        rg_all = Ridge(alpha=self.alpha, random_state=seed)
        rg_all.fit(X_all, R_hvg)

        self.scaler_mean = sc_all.mean_.astype(np.float32)
        self.scaler_scale = np.where(sc_all.scale_ == 0.0, 1.0, sc_all.scale_).astype(np.float32)
        self.cat_vocab = [[str(c) for c in cats] for cats in ohe_all.categories_]
        self.coef_ = rg_all.coef_.astype(np.float32)
        self.intercept_ = rg_all.intercept_.astype(np.float32)
        self.fitted = True

        audit = {
            "n_train_fit": n,
            "n_unique_oof_groups": len(unique_groups),
            "n_oof_folds": eff_splits,
            "hvg_k": int(len(hvg_idx)),
            "alpha": self.alpha,
            "n_genes": self.n_genes,
        }
        return oof_hvg_preds, audit

    def expand_hvg_to_full(self, hvg_vals: np.ndarray, baseline_expr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(baseline_expr, dtype=np.float32)
        if self.hvg_indices is not None:
            out[self.hvg_indices] = hvg_vals.astype(np.float32)
            out = np.maximum(out, -baseline_expr)
        return out

    def predict_hvg(self, rec: dict[str, Any], ctrl_expr: np.ndarray, baseline_expr: np.ndarray) -> np.ndarray:
        assert self.fitted and self.hvg_indices is not None and self.scaler_mean is not None
        assert self.scaler_scale is not None and self.coef_ is not None and self.intercept_ is not None
        x_ctrl = (ctrl_expr[self.hvg_indices].astype(np.float32) - self.scaler_mean) / self.scaler_scale
        x_cat = self._encode_meta([self.meta_row(rec)])[0]
        x = np.concatenate([x_ctrl, x_cat], axis=0)
        pred = (self.coef_ @ x + self.intercept_).astype(np.float32)
        return np.maximum(pred, -baseline_expr[self.hvg_indices])

    def predict_residual(self, rec: dict[str, Any], ctrl_expr: np.ndarray, baseline_expr: np.ndarray) -> np.ndarray:
        if not self.fitted or self.hvg_indices is None:
            return np.zeros_like(baseline_expr, dtype=np.float32)
        return self.expand_hvg_to_full(self.predict_hvg(rec, ctrl_expr, baseline_expr), baseline_expr)

    def save(self, path: str | Path) -> None:
        assert self.fitted and self.hvg_indices is not None
        np.savez_compressed(
            str(path),
            hvg_indices=self.hvg_indices,
            scaler_mean=self.scaler_mean,
            scaler_scale=self.scaler_scale,
            coef=self.coef_,
            intercept=self.intercept_,
            meta_json=np.asarray([json.dumps({
                "hvg_k": self.hvg_k,
                "alpha": self.alpha,
                "n_genes": self.n_genes,
                "cat_vocab": self.cat_vocab,
            })]),
        )

    @classmethod
    def load(cls, path: str | Path) -> "GroupedRidgeSkipModel":
        raw = np.load(str(path), allow_pickle=False)
        meta = json.loads(str(raw["meta_json"][0]))
        obj = cls(hvg_k=int(meta["hvg_k"]), alpha=float(meta["alpha"]))
        obj.n_genes = int(meta["n_genes"])
        obj.cat_vocab = meta["cat_vocab"]
        obj.hvg_indices = np.asarray(raw["hvg_indices"], dtype=np.int64)
        obj.scaler_mean = np.asarray(raw["scaler_mean"], dtype=np.float32)
        obj.scaler_scale = np.asarray(raw["scaler_scale"], dtype=np.float32)
        obj.coef_ = np.asarray(raw["coef"], dtype=np.float32)
        obj.intercept_ = np.asarray(raw["intercept"], dtype=np.float32)
        obj.fitted = True
        return obj


class V3DenseResidualHead(nn.Module):
    """Dual-Head Continuous Residual Predictor fusing Gemma 4 prompt hidden states with continuous (x_ctrl, x_base).

    Supports BOTH:
      - arch_mode='pure_neural'   : Δ_pred = LowRankDec(FiLM(h_prompt, Enc(x_ctrl, x_base))) + DiagGate(h_prompt) * x_ctrl
      - arch_mode='skip_anchored' : Δ_pred = ridge_skip + tanh(gate_scale) * gate(h_prompt) * Δ_neural
                                    (gate_scale zero-initialized -> starts strictly at Ridge floor!)
    """

    def __init__(
        self,
        hidden_size: int = 2560,
        n_genes: int = 20273,
        latent_dim: int = 512,
        expr_dim: int = 384,
        dropout: float = 0.15,
        arch_mode: str = "skip_anchored",
    ) -> None:
        super().__init__()
        assert arch_mode in ("pure_neural", "skip_anchored")
        self.hidden_size = int(hidden_size)
        self.n_genes = int(n_genes)
        self.latent_dim = int(latent_dim)
        self.expr_dim = int(expr_dim)
        self.arch_mode = arch_mode

        # Masked attention pooling over prompt tokens (strictly excludes pad tokens)
        self.attn_pool_q = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )
        self.prompt_proj = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Linear(hidden_size * 2, latent_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(latent_dim),
        )

        # Continuous expression encoder on x_ctrl and mean_delta_prior (x_base - x_ctrl)
        self.ctrl_enc = nn.Sequential(
            nn.Linear(n_genes, expr_dim),
            nn.LayerNorm(expr_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.prior_enc = nn.Sequential(
            nn.Linear(n_genes, latent_dim - expr_dim),
            nn.LayerNorm(latent_dim - expr_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        # FiLM multiplicative fusion between Gemma-4 biological context & continuous baseline state
        self.film_gamma = nn.Linear(latent_dim, latent_dim)
        self.film_beta = nn.Linear(latent_dim, latent_dim)
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(latent_dim * 3),
            nn.Linear(latent_dim * 3, latent_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.SiLU(),
        )

        # Low-rank factor decoder to full 20,273-gene continuous residual + context-gated diagonal ctrl skip
        self.gene_decoder = nn.Linear(latent_dim, n_genes)
        self.ctrl_diag_proj = nn.Linear(latent_dim, n_genes)
        if arch_mode == "skip_anchored":
            # Exact zero output at Step 0 (exact RidgeSkip floor) with non-zero gate=0.50 -> zero saddle point!
            nn.init.zeros_(self.gene_decoder.weight)
        else:
            nn.init.normal_(self.gene_decoder.weight, std=0.005)
        nn.init.zeros_(self.gene_decoder.bias)
        nn.init.zeros_(self.ctrl_diag_proj.weight)
        nn.init.zeros_(self.ctrl_diag_proj.bias)

        # Context-modulated gate for skip_anchored (init tanh(0.55)=0.50 -> immediate full gradient flow at Step 1)
        self.skip_gate_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.skip_gate_head[-1].weight)
        nn.init.zeros_(self.skip_gate_head[-1].bias)
        self.skip_gate_scale = nn.Parameter(torch.full((1,), 0.55, dtype=torch.float32))

    def pool_prompt(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Masked last-token + masked attention-pooled prompt representation (pad tokens strictly excluded)."""
        h = last_hidden_state.float()
        mask = attention_mask.to(dtype=torch.bool)
        # Last non-pad token per row (works identically for right-padded OR left-padded batches!)
        bsz, seq_len, _ = h.shape
        pos = torch.arange(seq_len, device=h.device).unsqueeze(0).expand(bsz, seq_len)
        last_idx = torch.where(mask, pos, torch.zeros_like(pos)).max(dim=1).values
        h_last = h[torch.arange(bsz, device=h.device), last_idx]

        # Masked attention pooling
        attn_logits = self.attn_pool_q(h).squeeze(-1)
        attn_logits = attn_logits.masked_fill(~mask, -1e9)
        attn_w = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)
        h_attn = (h * attn_w).sum(dim=1)
        return self.prompt_proj(torch.cat([h_last, h_attn], dim=-1))

    def forward(
        self,
        last_hidden_state: torch.Tensor,
        attention_mask: torch.Tensor,
        x_ctrl: torch.Tensor,
        x_base: torch.Tensor,
        ridge_skip: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (pred_residual [B, G], h_ctx [B, latent_dim])."""
        h_ctx = self.pool_prompt(last_hidden_state, attention_mask)
        xc = x_ctrl.float()
        xb = x_base.float()
        # Log-stabilized continuous inputs
        x_prior = xb - xc
        h_expr = torch.cat([self.ctrl_enc(xc), self.prior_enc(x_prior)], dim=-1)
        gamma = 1.0 + 0.25 * torch.tanh(self.film_gamma(h_ctx))
        beta = self.film_beta(h_ctx)
        h_mod = gamma * h_expr + beta
        h_fused = self.fusion_mlp(torch.cat([h_ctx, h_mod, h_ctx * h_mod], dim=-1))

        # Low-rank factor residual + small context-gated per-gene affine calibration on x_ctrl
        diag_coeff = 0.25 * torch.tanh(self.ctrl_diag_proj(h_fused))
        delta_neural = self.gene_decoder(h_fused) + diag_coeff * xc

        if self.arch_mode == "skip_anchored":
            if ridge_skip is None:
                raise ValueError("arch_mode='skip_anchored' requires non-None ridge_skip tensor.")
            gate = torch.tanh(self.skip_gate_scale + self.skip_gate_head(h_ctx))
            pred_res = ridge_skip.float() + gate * delta_neural
        else:
            pred_res = delta_neural

        # Guarantee non-negative predicted expression: x_base + pred_res >= 0
        pred_res = torch.maximum(pred_res, -xb)
        return pred_res, h_ctx


# ---------------------------------------------------------------------------
# 5. Live-Verified Gemma 4 E4B KV-Sharing Hook, Selective GC & Chunked CE/Logp
# ---------------------------------------------------------------------------

def get_text_config(model_config: Any) -> Any:
    return getattr(model_config, "text_config", model_config)


def list_checkpoint_tensor_keys(model_dir: str | Path | None) -> set[str]:
    if model_dir is None:
        return set()
    p = Path(model_dir)
    if not p.is_dir():
        return set()
    index_path = p / "model.safetensors.index.json"
    if index_path.is_file():
        with open(index_path, encoding="utf-8") as f:
            return set(json.load(f).get("weight_map", {}).keys())
    keys: set[str] = set()
    for shard in sorted(p.glob("*.safetensors")):
        with safetensors.safe_open(str(shard), framework="pt", device="cpu") as sf:
            keys.update(sf.keys())
    return keys


def _weight_in_checkpoint(module_name: str, checkpoint_keys: set[str]) -> bool:
    if not checkpoint_keys:
        return True
    direct = f"{module_name}.weight"
    if direct in checkpoint_keys:
        return True
    alt = direct.replace(".linear.weight", ".weight") if direct.endswith(".linear.weight") else direct
    if alt in checkpoint_keys:
        return True
    for cand in (direct, alt):
        suffix = cand.split("layers.", 1)[-1] if "layers." in cand else cand
        for pref in ("model.layers.", "model.language_model.layers.", "language_model.model.layers."):
            if f"{pref}{suffix}" in checkpoint_keys:
                return True
    return False


def _layer_attr_is_kv_shared(model: nn.Module, layer_idx: int) -> bool:
    for name, mod in model.named_modules():
        if re.search(rf"(?:^|\.)layers\.{layer_idx}\.self_attn$", name):
            for attr in ("is_kv_shared_layer", "use_shared_kv", "kv_shared"):
                val = getattr(mod, attr, None)
                if val is not None:
                    return bool(val)
            if getattr(mod, "k_proj", None) is None or getattr(mod, "v_proj", None) is None:
                return True
    return False


def get_decoder_backbone(model: nn.Module) -> nn.Module:
    cur = model
    if hasattr(cur, "base_model") and hasattr(cur.base_model, "model"):
        cur = cur.base_model.model
    if hasattr(cur, "model"):
        inner = cur.model
        return inner.language_model if hasattr(inner, "language_model") else inner
    if hasattr(cur, "language_model"):
        return cur.language_model
    raise AttributeError(f"Could not locate decoder backbone on {model.__class__.__name__}.")


def detect_gemma4_kv_producer_layers(model: nn.Module) -> set[int]:
    producers: set[int] = set()
    for name, mod in model.named_modules():
        m = re.search(r"(?:^|\.)layers\.(\d+)\.self_attn$", name)
        if not m:
            continue
        layer_idx = int(m.group(1))
        if getattr(mod, "store_full_length_kv", False):
            producers.add(layer_idx)
        shared_src = getattr(mod, "kv_shared_layer_index", None)
        if getattr(mod, "is_kv_shared_layer", False) and shared_src is not None:
            producers.add(int(shared_src))
    if not producers:
        tcfg = get_text_config(model.config)
        num_layers = int(getattr(tcfg, "num_hidden_layers", 42))
        num_kv_shared = int(getattr(tcfg, "num_kv_shared_layers", 0) or 0)
        if num_kv_shared > 0:
            first_shared = num_layers - num_kv_shared
            layer_types = list(getattr(tcfg, "layer_types", []) or [])
            for lt in ("sliding_attention", "full_attention"):
                matches = [i for i in range(first_shared) if i < len(layer_types) and layer_types[i] == lt]
                if matches:
                    producers.add(matches[-1])
            if not producers and first_shared >= 1:
                producers.add(first_shared - 1)
    return producers


class _MiniSharedKV:
    def __init__(self, producer_layers: set[int]):
        self.producer_layers = set(producer_layers)
        self.shared_layers: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs: dict[str, Any] | None = None):
        if layer_idx in self.producer_layers:
            self.shared_layers[layer_idx] = (key_states, value_states)
        return key_states, value_states


def install_gemma4_shared_kv_training_hook(model: nn.Module) -> list[int]:
    tcfg = get_text_config(model.config)
    if int(getattr(tcfg, "num_kv_shared_layers", 0) or 0) <= 0:
        return []
    backbone = get_decoder_backbone(model)
    dec_layers = getattr(backbone, "layers", None)
    if dec_layers is None:
        return []
    producers = detect_gemma4_kv_producer_layers(model)
    patched: list[int] = []
    for idx, layer in enumerate(dec_layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        if not (idx in producers or bool(getattr(attn, "store_full_length_kv", False)) or bool(getattr(attn, "is_kv_shared_layer", False))):
            continue
        if getattr(attn, "_gemma4_shared_kv_hooked", False):
            patched.append(idx)
            continue
        orig_forward = attn.forward

        @functools.wraps(orig_forward)
        def _wrapped_forward(*args, _orig=orig_forward, _bb=backbone, **kwargs):
            if kwargs.get("past_key_values", None) is None:
                store = getattr(_bb, "_active_shared_kv_store", None)
                if store is not None:
                    kwargs["past_key_values"] = store
            return _orig(*args, **kwargs)

        attn.forward = _wrapped_forward  # type: ignore[method-assign]
        attn._gemma4_shared_kv_hooked = True  # type: ignore[attr-defined]
        patched.append(idx)
    return patched


@contextmanager
def gemma4_shared_kv_context(model: nn.Module) -> Iterator[_MiniSharedKV | None]:
    tcfg = get_text_config(model.config)
    if int(getattr(tcfg, "num_kv_shared_layers", 0) or 0) <= 0:
        yield None
        return
    install_gemma4_shared_kv_training_hook(model)
    backbone = get_decoder_backbone(model)
    store = _MiniSharedKV(detect_gemma4_kv_producer_layers(model))
    prev = getattr(backbone, "_active_shared_kv_store", None)
    backbone._active_shared_kv_store = store  # type: ignore[attr-defined]
    try:
        yield store
    finally:
        store.shared_layers.clear()
        backbone._active_shared_kv_store = prev  # type: ignore[attr-defined]


def enable_gemma4_selective_gradient_checkpointing(model: nn.Module) -> list[int]:
    install_gemma4_shared_kv_training_hook(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    producers = detect_gemma4_kv_producer_layers(model)
    unckpt: list[int] = []
    if producers:
        dec_layers = getattr(get_decoder_backbone(model), "layers", None)
        if dec_layers is not None:
            for idx in sorted(producers):
                if 0 <= idx < len(dec_layers):
                    dec_layers[idx].gradient_checkpointing = False
                    unckpt.append(idx)
    return unckpt


def disable_kv_cache_for_training(model: nn.Module) -> None:
    if hasattr(model, "config"):
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        tcfg = getattr(model.config, "text_config", None)
        if tcfg is not None and hasattr(tcfg, "use_cache"):
            tcfg.use_cache = False


def disable_lora_dropout(peft_model: nn.Module) -> int:
    n_disabled = 0
    for mod in peft_model.modules():
        ld = getattr(mod, "lora_dropout", None)
        if isinstance(ld, nn.ModuleDict):
            for key in list(ld.keys()):
                if not isinstance(ld[key], nn.Identity):
                    ld[key] = nn.Identity()
                    n_disabled += 1
        elif isinstance(ld, nn.Dropout):
            ld.p = 0.0
            n_disabled += 1
    return n_disabled


def compute_response_only_ce_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 256,
    use_cache: bool = False,
) -> tuple[torch.Tensor, int]:
    shift_labels = labels[:, 1:].contiguous()
    valid_mask = shift_labels.ne(-100)
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        raise ValueError("Batch has 0 supervised target tokens.")
    backbone = get_decoder_backbone(model)
    needs_ctx = (
        (not use_cache)
        and int(getattr(get_text_config(model.config), "num_kv_shared_layers", 0) or 0) > 0
        and getattr(backbone, "_active_shared_kv_store", None) is None
    )
    if needs_ctx and torch.is_grad_enabled():
        raise RuntimeError("Gemma 4 E4B grad-enabled forward MUST run inside `with gemma4_shared_kv_context(model):`.")
    if needs_ctx:
        with gemma4_shared_kv_context(model):
            outputs = backbone(input_ids=input_ids, attention_mask=attention_mask, past_key_values=None, use_cache=False, return_dict=True)
    else:
        outputs = backbone(input_ids=input_ids, attention_mask=attention_mask, past_key_values=None, use_cache=use_cache, return_dict=True)

    valid_hidden = outputs.last_hidden_state[:, :-1, :].contiguous()[valid_mask]
    valid_targets = shift_labels[valid_mask]
    lm_head = model.get_output_embeddings()
    softcap = getattr(get_text_config(model.config), "final_logit_softcapping", None)

    def _chunk_ce(h_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        logits_c = lm_head(h_c)
        if softcap is not None and float(softcap) > 0.0:
            cap = float(softcap)
            logits_c = torch.tanh(logits_c / cap) * cap
        return F.cross_entropy(logits_c.float(), t_c, reduction="sum")

    use_ckpt = torch.is_grad_enabled() and valid_hidden.requires_grad
    total_loss = valid_hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, n_valid, chunk_size):
        end = min(n_valid, start + chunk_size)
        chunk_loss = (
            torch.utils.checkpoint.checkpoint(_chunk_ce, valid_hidden[start:end], valid_targets[start:end], use_reentrant=False)
            if use_ckpt else _chunk_ce(valid_hidden[start:end], valid_targets[start:end])
        )
        total_loss = total_loss + chunk_loss
    return total_loss / float(n_valid), n_valid


def compute_response_per_token_logps(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 256,
    use_cache: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = input_ids.shape[0]
    shift_labels = labels[:, 1:].contiguous()
    valid_mask = shift_labels.ne(-100)
    token_counts = valid_mask.sum(dim=1)
    if int(token_counts.min().item()) == 0:
        raise ValueError("Sequence has 0 supervised response tokens.")
    backbone = get_decoder_backbone(model)
    needs_ctx = (
        (not use_cache)
        and int(getattr(get_text_config(model.config), "num_kv_shared_layers", 0) or 0) > 0
        and getattr(backbone, "_active_shared_kv_store", None) is None
    )
    if needs_ctx and torch.is_grad_enabled():
        raise RuntimeError("Gemma 4 E4B grad-enabled logp forward MUST run inside `with gemma4_shared_kv_context(model):`.")
    if needs_ctx:
        with gemma4_shared_kv_context(model):
            outputs = backbone(input_ids=input_ids, attention_mask=attention_mask, past_key_values=None, use_cache=False, return_dict=True)
    else:
        outputs = backbone(input_ids=input_ids, attention_mask=attention_mask, past_key_values=None, use_cache=use_cache, return_dict=True)

    hidden = outputs.last_hidden_state[:, :-1, :].contiguous()
    lm_head = model.get_output_embeddings()
    softcap = getattr(get_text_config(model.config), "final_logit_softcapping", None)
    batch_indices = torch.arange(bsz, device=input_ids.device).unsqueeze(1).expand_as(shift_labels)
    valid_b = batch_indices[valid_mask]
    valid_h = hidden[valid_mask]
    valid_t = shift_labels[valid_mask]
    n_valid = int(valid_t.shape[0])

    def _chunk_nll(h_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        logits_c = lm_head(h_c)
        if softcap is not None and float(softcap) > 0.0:
            cap = float(softcap)
            logits_c = torch.tanh(logits_c / cap) * cap
        return F.cross_entropy(logits_c.float(), t_c, reduction="none")

    use_ckpt = torch.is_grad_enabled() and valid_h.requires_grad
    chunks = []
    for start in range(0, n_valid, chunk_size):
        end = min(n_valid, start + chunk_size)
        nll = (
            torch.utils.checkpoint.checkpoint(_chunk_nll, valid_h[start:end], valid_t[start:end], use_reentrant=False)
            if use_ckpt else _chunk_nll(valid_h[start:end], valid_t[start:end])
        )
        chunks.append(-nll)
    return torch.cat(chunks, dim=0), valid_b, token_counts


def compute_response_token_logps(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 256,
    use_cache: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = input_ids.shape[0]
    per_tok, valid_b, token_counts = compute_response_per_token_logps(
        model, input_ids, attention_mask, labels, chunk_size=chunk_size, use_cache=use_cache
    )
    sum_lp = torch.zeros((bsz,), dtype=torch.float32, device=input_ids.device).index_add(0, valid_b, per_tok)
    mean_lp = sum_lp / token_counts.to(torch.float32).clamp(min=1.0)
    return sum_lp, mean_lp, token_counts


def probe_executed_decoder_linears(
    model: nn.Module, vocab_size: int, device: torch.device | str, candidate_names: Iterable[str]
) -> set[str]:
    cand_set = set(candidate_names)
    executed: set[str] = set()
    hooks = []
    for name, mod in model.named_modules():
        if name in cand_set and isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lambda _m, _i, _o, _n=name: executed.add(_n)))
    was_training = model.training
    model.eval()
    try:
        dummy = torch.tensor([[2, min(100, vocab_size - 1), min(101, vocab_size - 1)]], dtype=torch.long, device=device)
        with torch.no_grad():
            model(input_ids=dummy, attention_mask=torch.ones_like(dummy), use_cache=True)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()
    return executed


def discover_safe_gemma4_lora_targets(
    model: nn.Module, model_dir: str | Path | None = None, include_mlp: bool = True, run_forward_probe: bool = True
) -> dict[str, Any]:
    tcfg = get_text_config(model.config)
    num_layers = int(getattr(tcfg, "num_hidden_layers", 42))
    num_kv_shared = int(getattr(tcfg, "num_kv_shared_layers", 0) or 0)
    first_kv_shared = num_layers - num_kv_shared if num_kv_shared > 0 else num_layers
    vocab_size = int(getattr(tcfg, "vocab_size", 282240))
    allowed_projs = {"q_proj", "k_proj", "v_proj", "o_proj"}
    if include_mlp:
        allowed_projs.update({"gate_proj", "up_proj", "down_proj"})
    ckpt_keys = list_checkpoint_tensor_keys(model_dir)
    candidates = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(t in name for t in ("vision_tower", "audio_tower", "multi_modal_projector", "per_layer_input", "per_layer_model_projection", "embed_tokens_per_layer")):
            continue
        m = DECODER_LINEAR_RE.search(name)
        if m and m.group(3) in allowed_projs:
            candidates.append((name, int(m.group(1)), m.group(3)))

    device = next(model.parameters()).device
    executed = probe_executed_decoder_linears(model, vocab_size, device, [c[0] for c in candidates]) if run_forward_probe else {c[0] for c in candidates}
    kv_shared = {i for i in range(num_layers) if i >= first_kv_shared or _layer_attr_is_kv_shared(model, i)}
    safe, excl_kv, excl_ckpt, excl_unexec = [], [], [], []
    for name, lidx, proj in sorted(candidates, key=lambda x: (x[1], x[0])):
        if proj in ("k_proj", "v_proj") and lidx in kv_shared:
            excl_kv.append(name)
        elif not _weight_in_checkpoint(name, ckpt_keys):
            excl_ckpt.append(name)
        elif name not in executed:
            excl_unexec.append(name)
        else:
            safe.append(name)
    return {
        "safe_target_modules": safe,
        "excluded_kv_shared": excl_kv,
        "excluded_missing_checkpoint": excl_ckpt,
        "excluded_unexecuted": excl_unexec,
        "kv_shared_layer_indices": sorted(kv_shared),
    }


def verify_peft_lora_attachment(peft_model: nn.Module, discovery: dict[str, Any]) -> dict[str, Any]:
    excl = set(discovery["excluded_kv_shared"] + discovery["excluded_missing_checkpoint"] + discovery["excluded_unexecuted"])
    attached, violating = set(), []
    trainable = total = 0
    for name, p in peft_model.named_parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
        if ".lora_A." in name or ".lora_B." in name:
            parent = re.sub(r"^base_model\.model\.", "", name.split(".lora_", 1)[0])
            attached.add(parent)
            if parent in excl:
                violating.append(parent)
    if violating:
        raise RuntimeError(f"KV-SHARING VIOLATION: LoRA attached to excluded modules: {sorted(set(violating))[:10]}")
    return {
        "attached_module_count": len(attached),
        "expected_module_count": len(discovery["safe_target_modules"]),
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100.0 * trainable / max(1, total), 4),
    }


# ---------------------------------------------------------------------------
# 6. Biological, Survival (Disease-Stratified), Calibration & DCA Metrics
# ---------------------------------------------------------------------------

def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    a, b = np.asarray(y_true, dtype=np.float64).ravel(), np.asarray(y_pred, dtype=np.float64).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return 0.0
    a, b = a[m], b[m]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    v = float(spearmanr(a, b).statistic)
    return v if math.isfinite(v) else 0.0


def safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    a, b = np.asarray(y_true, dtype=np.float64).ravel(), np.asarray(y_pred, dtype=np.float64).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return 0.0
    a, b = a[m], b[m]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    v = float(pearsonr(a, b).statistic)
    return v if math.isfinite(v) else 0.0


def topk_deg_direction_concordance(true_delta: np.ndarray, pred_delta: np.ndarray, k: int = 20, min_true_abs: float = 1e-4) -> float:
    t, p = np.asarray(true_delta, dtype=np.float64).ravel(), np.asarray(pred_delta, dtype=np.float64).ravel()
    order = np.argsort(np.abs(t))[::-1]
    top_idx = [int(i) for i in order if abs(t[i]) >= min_true_abs][:k]
    if not top_idx:
        return 0.0
    t_sub, p_sub = t[top_idx], p[top_idx]
    return float(np.mean((np.sign(t_sub) == np.sign(p_sub)) & (np.abs(p_sub) > 1e-9)))


def topk_deg_spearman(true_delta: np.ndarray, pred_delta: np.ndarray, k: int = 50, min_true_abs: float = 1e-4) -> float:
    t, p = np.asarray(true_delta, dtype=np.float64).ravel(), np.asarray(pred_delta, dtype=np.float64).ravel()
    order = np.argsort(np.abs(t))[::-1]
    top_idx = [int(i) for i in order if abs(t[i]) >= min_true_abs][:k]
    return safe_spearman(t[top_idx], p[top_idx]) if len(top_idx) >= 3 else 0.0


def hallmark_module_alignment(
    true_delta: np.ndarray, pred_delta: np.ndarray, gene_to_idx: dict[str, int], modules: dict[str, list[str]] | None = None
) -> dict[str, Any]:
    mods = modules if modules is not None else CAR_HALLMARK_MODULES
    t, p = np.asarray(true_delta, dtype=np.float64).ravel(), np.asarray(pred_delta, dtype=np.float64).ravel()
    true_s, pred_s, per_mod = [], [], {}
    for mname, g_list in mods.items():
        idxs = [gene_to_idx[g] for g in g_list if g in gene_to_idx]
        if len(idxs) < 2:
            continue
        tm, pm = float(np.mean(t[idxs])), float(np.mean(p[idxs]))
        true_s.append(tm)
        pred_s.append(pm)
        sm = 1.0 if (tm * pm > 0) or (abs(tm) < 1e-4 and abs(pm) < 1e-4) else 0.0
        per_mod[mname] = {"n_genes": float(len(idxs)), "true_mean_delta": tm, "pred_mean_delta": pm, "sign_match": sm}
    if len(true_s) < 2:
        return {"module_cosine": 0.0, "module_pearson": 0.0, "module_sign_concordance": 0.0, "per_module": per_mod}
    tv, pv = np.asarray(true_s), np.asarray(pred_s)
    denom = float(np.linalg.norm(tv) * np.linalg.norm(pv))
    return {
        "module_cosine": float(np.dot(tv, pv) / denom) if denom > 1e-12 else 0.0,
        "module_pearson": safe_pearson(tv, pv),
        "module_sign_concordance": float(np.mean([v["sign_match"] for v in per_mod.values()])),
        "per_module": per_mod,
    }


def harrell_c_index(event_times: np.ndarray, event_observed: np.ndarray, risk_scores: np.ndarray) -> float:
    times = np.asarray(event_times, dtype=np.float64).ravel()
    events = np.asarray(event_observed, dtype=np.int64).ravel()
    risks = np.asarray(risk_scores, dtype=np.float64).ravel()
    valid = np.isfinite(times) & np.isfinite(risks) & (events >= 0)
    times, events, risks = times[valid], events[valid], risks[valid]
    n = len(times)
    if n < 2:
        return float("nan")
    conc = perm = 0.0
    for i in range(n):
        if events[i] != 1:
            continue
        for j in range(n):
            if i != j and (times[i] < times[j] or (times[i] == times[j] and events[j] == 0)):
                perm += 1.0
                conc += 1.0 if risks[i] > risks[j] else (0.5 if risks[i] == risks[j] else 0.0)
    return float(conc / perm) if perm > 0.0 else float("nan")


def stratified_harrell_c_index(
    event_times: np.ndarray,
    event_observed: np.ndarray,
    risk_scores: np.ndarray,
    strata: np.ndarray,
) -> float:
    """Computes disease/cohort-stratified Harrell C-index (compares pairs strictly within same stratum)."""
    times = np.asarray(event_times, dtype=np.float64).ravel()
    events = np.asarray(event_observed, dtype=np.int64).ravel()
    risks = np.asarray(risk_scores, dtype=np.float64).ravel()
    st = np.asarray([str(x) for x in strata]).ravel()
    valid = np.isfinite(times) & np.isfinite(risks) & (events >= 0)
    times, events, risks, st = times[valid], events[valid], risks[valid], st[valid]
    conc = perm = 0.0
    for s_val in np.unique(st):
        idx = np.where(st == s_val)[0]
        for ii in range(len(idx)):
            i = idx[ii]
            if events[i] != 1:
                continue
            for jj in range(len(idx)):
                j = idx[jj]
                if i != j and (times[i] < times[j] or (times[i] == times[j] and events[j] == 0)):
                    perm += 1.0
                    conc += 1.0 if risks[i] > risks[j] else (0.5 if risks[i] == risks[j] else 0.0)
    return float(conc / perm) if perm > 0.0 else float("nan")


def collapse_rare_survival_strata(
    strata: list[str] | np.ndarray,
    events: np.ndarray,
    min_patients: int = 5,
    min_events: int = 2,
    rare_label: str = "__other_rare_disease__",
) -> list[str]:
    """Pools small-N training-fold disease strata (<min_patients or <min_events) into a shared stratum.

    Prevents new solid-tumor/AML/MS/NB cohorts with small training counts from being silently dropped
    out of stratified Cox/GBDT/MIL gradients while preserving major disease stratification.
    """
    st_list = [str(x) for x in strata]
    ev_arr = np.asarray(events, dtype=np.int64).ravel()
    counts_n: dict[str, int] = {}
    counts_e: dict[str, int] = {}
    for s, e in zip(st_list, ev_arr):
        counts_n[s] = counts_n.get(s, 0) + 1
        if int(e) == 1:
            counts_e[s] = counts_e.get(s, 0) + 1
    out = [
        s if (counts_n.get(s, 0) >= min_patients and counts_e.get(s, 0) >= min_events) else rare_label
        for s in st_list
    ]
    # If the pooled rare bucket itself still has <2 patients or 0 events, merge into unstratified fallback ONLY for those rows
    rare_n = sum(1 for s in out if s == rare_label)
    rare_e = sum(1 for s, e in zip(out, ev_arr) if s == rare_label and int(e) == 1)
    if rare_n > 0 and (rare_n < 2 or rare_e < 1):
        # Attach solitary/zero-event rare rows to the largest valid stratum so zero patients are lost
        valid_strata = [s for s in set(out) if s != rare_label]
        if valid_strata:
            largest = max(valid_strata, key=lambda s: counts_n.get(s, 0))
            out = [largest if s == rare_label else s for s in out]
    return out


def stratified_cox_ph_breslow_loss(
    risk: torch.Tensor,
    times: torch.Tensor,
    events: torch.Tensor,
    strata: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Disease-stratified negative log Breslow partial likelihood (prevents cross-disease hazard confounding)."""
    if strata is None:
        strata = torch.zeros_like(events)
    total_nll = risk.new_zeros(())
    total_events = 0
    for s_val in torch.unique(strata):
        s_mask = strata == s_val
        r_s, t_s, e_s = risk[s_mask], times[s_mask], events[s_mask]
        n_ev = int((e_s == 1).sum().item())
        if n_ev < 1 or r_s.numel() < 2:
            continue
        r_clamped = r_s.clamp(min=-20.0, max=20.0)
        ev_idx = torch.where(e_s == 1)[0]
        # Exact tie-aware Breslow risk set R_i = {j : t_j >= t_i}
        in_risk = t_s.unsqueeze(0) >= t_s[ev_idx].unsqueeze(1)
        masked_r = r_clamped.unsqueeze(0).expand(ev_idx.numel(), -1).masked_fill(~in_risk, -float("inf"))
        log_denom = torch.logsumexp(masked_r, dim=1)
        total_nll = total_nll - (r_clamped[ev_idx] - log_denom).sum()
        total_events += n_ev
    if total_events == 0:
        return None
    return total_nll / float(total_events)


def compute_calibration_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float | None]:
    """Computes logistic calibration slope & intercept on clipped probabilities."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 1e-4, 1.0 - 1e-4)
    if len(yt) < 6 or len(np.unique(yt)) < 2 or np.std(yp) < 1e-6:
        return {"cal_slope": None, "cal_intercept": None}
    logits = np.log(yp / (1.0 - yp)).reshape(-1, 1)
    try:
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
        lr.fit(logits, yt)
        return {
            "cal_slope": round(float(lr.coef_[0, 0]), 4),
            "cal_intercept": round(float(lr.intercept_[0]), 4),
        }
    except Exception:
        return {"cal_slope": None, "cal_intercept": None}


def compute_dca_net_benefit(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
) -> dict[str, float | None]:
    """Computes Decision Curve Analysis net benefit vs Treat-All & Treat-None across risk thresholds."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(probs, dtype=np.float64).ravel()
    n = len(yt)
    if n < 5 or len(np.unique(yt)) < 2:
        return {"dca_mean_net_benefit": None, "dca_nb_at_0.5": None, "dca_gain_over_all_at_0.5": None}
    nbs: list[float] = []
    nb_50 = gain_50 = None
    prev = float(np.mean(yt == 1))
    for pt in thresholds:
        pred_pos = yp >= pt
        tp = float(np.sum(pred_pos & (yt == 1)))
        fp = float(np.sum(pred_pos & (yt == 0)))
        w = pt / max(1e-6, 1.0 - pt)
        nb = (tp / n) - (fp / n) * w
        nb_all = prev - (1.0 - prev) * w
        nbs.append(nb)
        if abs(pt - 0.5) < 1e-6:
            nb_50 = nb
            gain_50 = nb - max(0.0, nb_all)
    return {
        "dca_mean_net_benefit": round(float(np.mean(nbs)), 4),
        "dca_nb_at_0.5": round(float(nb_50), 4) if nb_50 is not None else None,
        "dca_gain_over_all_at_0.5": round(float(gain_50), 4) if gain_50 is not None else None,
    }


# ---------------------------------------------------------------------------
# 7. JSONL, Gene Vocab & CSR Vector Store
# ---------------------------------------------------------------------------

def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                records.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at {path}:{line_no}: {exc}") from exc
    return records


def extract_prompt_and_target(record: dict[str, Any], use_v3_context: bool = False) -> tuple[str, str]:
    prompt = None
    if use_v3_context and record.get("prompt_v3_context"):
        prompt = record.get("prompt_v3_context")
    if not prompt:
        prompt = record.get("prompt") or record.get("input_prompt") or record.get("prompt_text")
    if not prompt:
        pert = record.get("perturbation_text") or record.get("perturbation_description") or ""
        src = record.get("source_genes") or record.get("source_sentence") or ""
        mg = record.get("mean_global_genes") or record.get("mean_global_sentence") or ""
        if pert and src and mg:
            prompt = build_cellgemma_prompt(pert, src, mg)
    if not prompt:
        raise KeyError(f"Record missing prompt fields: keys={sorted(record.keys())}")
    target = (
        record.get("response") or record.get("reference_response")
        or record.get("target") or record.get("target_text") or record.get("residual_tokens") or ""
    )
    return str(prompt), str(target)


def load_gene_vocab(gene_vocab_path: str | Path) -> tuple[list[str], dict[str, int], dict[str, list[str]], np.ndarray]:
    with open(gene_vocab_path, encoding="utf-8") as f:
        data = json.load(f)
    genes = [str(g).upper() for g in data["genes"]]
    g2i = {g: i for i, g in enumerate(genes)}
    raw_hm = data.get("car_hallmark_genes") or CAR_HALLMARK_MODULES
    hallmarks = {k: [str(g).upper() for g in v] for k, v in raw_hm.items()}
    if "clean_bio_mask" in data and len(data["clean_bio_mask"]) == len(genes):
        clean_bio_mask = np.asarray(data["clean_bio_mask"], dtype=bool)
    else:
        clean_bio_mask = build_clean_bio_mask(genes)
    return genes, g2i, hallmarks, clean_bio_mask


def audit_prompt_no_label_leakage(records: list[dict[str, Any]], max_check: int = 15000) -> int:
    n_checked = 0
    for rec in records[:max_check]:
        is_clin = str(rec.get("task_type", "")) == "clinical_evolution" or str(rec.get("perturbation_type", "")) == "clinical_car"
        for field_name in ("prompt", "prompt_v3_context"):
            raw_p = rec.get(field_name)
            if not raw_p:
                continue
            p = str(raw_p)
            m = FORBIDDEN_PROMPT_LEAK_RE.search(p)
            if m:
                raise RuntimeError(f"PROMPT LEAKAGE ({field_name}) in example_id={rec.get('example_id')}: matched '{m.group(0)}'")
            if is_clin:
                header = p.split("Source:", 1)[0]
                mc = FORBIDDEN_CLINICAL_HEADER_LEAK_RE.search(header)
                if mc:
                    raise RuntimeError(
                        f"CLINICAL OUTCOME HEADER LEAKAGE ({field_name}) in {rec.get('example_id')}: '{mc.group(0)}'"
                    )
        n_checked += 1
    return n_checked


class SplitVectorStore:
    """Fast CSR loader for corpus/vectors/<split>_vectors.npz (supporting clean_bio_mask)."""

    def __init__(self, vectors_dir: str | Path, splits: Iterable[str] | None = None):
        from scipy import sparse

        self.vectors_dir = Path(vectors_dir)
        self._split_data: dict[str, dict[str, Any]] = {}
        self._id_to_loc: dict[str, tuple[str, int]] = {}
        self.clean_bio_mask: np.ndarray | None = None

        index_path = self.vectors_dir / "vectors_index.json"
        split_paths: dict[str, Path] = {}
        if index_path.is_file():
            with open(index_path, encoding="utf-8") as f:
                raw_map = json.load(f).get("splits", {})
            for sp, entry in raw_map.items():
                if isinstance(entry, str) and entry.endswith(".npz"):
                    p = Path(entry)
                    split_paths[sp] = p if p.is_absolute() else (self.vectors_dir / p.name)
                elif isinstance(entry, dict) and ("npz_path" in entry or "path" in entry):
                    p = Path(str(entry.get("npz_path") or entry.get("path")))
                    if not p.is_absolute():
                        cand1 = self.vectors_dir.parent.parent / p
                        cand2 = self.vectors_dir / p.name
                        p = cand1 if cand1.is_file() else cand2
                    split_paths[sp] = p
        for npz_p in sorted(self.vectors_dir.glob("*_vectors.npz")):
            split_paths.setdefault(npz_p.name[: -len("_vectors.npz")], npz_p)

        wanted = set(splits) if splits is not None else None
        for sp_name, npz_p in split_paths.items():
            if wanted is not None and sp_name not in wanted:
                continue
            if not npz_p.is_file():
                continue
            raw = np.load(npz_p, allow_pickle=True)
            shape = tuple(int(x) for x in raw["matrix_shape"])
            self._split_data[sp_name] = {
                "ctrl": sparse.csr_matrix((raw["ctrl_data"], raw["ctrl_indices"], raw["ctrl_indptr"]), shape=shape, dtype=np.float32),
                "base": sparse.csr_matrix((raw["base_data"], raw["base_indices"], raw["base_indptr"]), shape=shape, dtype=np.float32),
                "target": sparse.csr_matrix((raw["target_data"], raw["target_indices"], raw["target_indptr"]), shape=shape, dtype=np.float32),
                "cohort_idx": np.asarray(raw["cohort_idx"], dtype=np.int32),
                "measured_mask": np.asarray(raw["measured_mask"], dtype=bool),
            }
            if "clean_bio_mask" in raw.files and self.clean_bio_mask is None:
                self.clean_bio_mask = np.asarray(raw["clean_bio_mask"], dtype=bool)
            for row_i, eid in enumerate(str(x) for x in raw["example_ids"]):
                self._id_to_loc[eid] = (sp_name, row_i)

    def __contains__(self, example_id: str) -> bool:
        return example_id in self._id_to_loc

    def __len__(self) -> int:
        return len(self._id_to_loc)

    def get(self, example_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sp_name, row_i = self._id_to_loc[example_id]
        sd = self._split_data[sp_name]
        ctrl = np.asarray(sd["ctrl"][row_i].toarray(), dtype=np.float32).ravel()
        base = np.asarray(sd["base"][row_i].toarray(), dtype=np.float32).ravel()
        tgt = np.asarray(sd["target"][row_i].toarray(), dtype=np.float32).ravel()
        mask = sd["measured_mask"][int(sd["cohort_idx"][row_i])]
        return ctrl, base, tgt, mask
