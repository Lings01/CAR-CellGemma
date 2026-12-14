#!/usr/bin/env python3
"""Faithful CPU-Native External Perturbation Baselines for CAR-CellGemma v3 Head-to-Head Benchmark.

Strictly train-only fitting on `v3/corpus/sft/train.jsonl` + `train_vectors.npz` with early stopping
strictly on `val.jsonl` (ZERO test leakage!). Implements:
  1. `Coexpr_SVD_Linear` (Ahlmann-Eltze, Nature Methods 2025): Train-only gene coexpression SVD +
     bilinear Ridge predicting full 20,273-gene residuals.
  2. `GEARS_GO_GNN` (Roohani, Nature Biotechnology 2024 architecture): 2-layer GO/Hallmark+Coexpr
     perturbation graph GCN + 2-layer gene co-expression graph GCN generalizing to unseen Axis 1 targets.
  3. `CPA_Compositional_AE` (Lotfollahi, Mol Syst Biol 2023 architecture): Nonlinear basal autoencoder +
     compositional additive perturbation & covariate latent embeddings.
  4. `scGen_CondVAE` (Lotfollahi, Nat Methods 2019 architecture): Conditional VAE + train-only latent
     perturbation arithmetic `z_ctrl + Δz_pert` (with coexpression-weighted transfer to unseen targets).
  5. `Matched_Dense_ResNet_NoLLM`: Exact same `V3DenseResidualHead` FiLM + low-rank residual decoder +
     6-term differentiable biological loss as `CAR-CellGemma V3_Dense_PureNeural`, WITHOUT the
     Gemma 4 E4B LLM backbone (isolating causal foundation-model representation value).
  6. `kNN_Cosine_Perturb` & `HistGBDT_PCA128`: Non-parametric retrieval & tree-based baselines.
  7. `SCFM_LinearProbe` & `SCFM_FiLM_DenseHead`: Fair apples-to-apples adapters on top of official
     pretrained `Geneformer` and `scGPT_human` CPU cell + gene-perturbation embeddings.
"""

from __future__ import annotations

import copy
import math
import re
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

from scfm_cpu_encoders import _extract_pert_gene_symbols

HALLMARK_MODULES_15: dict[str, list[str]] = {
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

CORE_6_HALLMARKS: tuple[str, ...] = (
    "car_targets", "cytotoxicity", "stem_memory", "exhaustion", "proliferation", "myeloma_bcma_axis"
)


def _meta_fields(rec: dict[str, Any]) -> list[str]:
    return [
        str(rec.get("task_type", "unknown")),
        str(rec.get("perturbation_type", "unknown")),
        str(rec.get("cell_type_coarse", "unknown")),
        str(rec.get("car_target", "unknown")),
        str(rec.get("costim_domain", "none")),
        str(rec.get("compartment_type", "unknown")),
        str(rec.get("task_bucket_v3", "unknown")),
    ]


def _normalize_adj(adj: np.ndarray) -> torch.Tensor:
    """Symmetric normalization D^{-1/2} (A + I) D^{-1/2}."""
    a = np.maximum(adj.astype(np.float32), 0.0)
    np.fill_diagonal(a, 1.0)
    a = 0.5 * (a + a.T)
    deg = a.sum(axis=1)
    d_inv_sqrt = np.where(deg > 1e-8, 1.0 / np.sqrt(deg), 0.0).astype(np.float32)
    norm_a = (d_inv_sqrt[:, None] * a) * d_inv_sqrt[None, :]
    return torch.from_numpy(norm_a.astype(np.float32))


# ---------------------------------------------------------------------------
# 1. Train-Only Co-Expression, SVD Basis & Biological Graph Bank (ZERO Leakage)
# ---------------------------------------------------------------------------

class TrainOnlyCoexprBank:
    """Computes train-only gene coexpression SVD, residual SVD basis, and GO/Coexpr graphs."""

    def __init__(
        self,
        train_recs: list[dict[str, Any]],
        C_tr: np.ndarray,
        B_tr: np.ndarray,
        T_tr: np.ndarray,
        M_tr: np.ndarray,
        genes: list[str],
        g2i: dict[str, int],
        svd_dim: int = 128,
        graph_genes: int = 2048,
        seed: int = 42,
    ) -> None:
        t0 = time.perf_counter()
        self.genes = genes
        self.g2i = g2i
        self.n_genes = len(genes)
        self.svd_dim = min(int(svd_dim), max(8, min(len(train_recs) - 1, self.n_genes - 1)))

        R_tr = (T_tr - B_tr) * M_tr.astype(np.float32)
        C_m = C_tr * M_tr.astype(np.float32)

        # 1. Train-only OneHot metadata encoder
        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.X_meta_tr = self.ohe.fit_transform([_meta_fields(r) for r in train_recs]).astype(np.float32)

        # 2. Train-only Ctrl PCA/SVD (128) & Residual SVD (128) for full-genome reconstruction
        self.ctrl_mean = C_m.mean(axis=0).astype(np.float32)
        self.ctrl_svd = TruncatedSVD(n_components=self.svd_dim, random_state=seed)
        self.Z_ctrl_tr = self.ctrl_svd.fit_transform(C_m - self.ctrl_mean).astype(np.float32)
        self.ctrl_sc = StandardScaler()
        self.Z_ctrl_tr_s = self.ctrl_sc.fit_transform(self.Z_ctrl_tr).astype(np.float32)

        self.res_mean = R_tr.mean(axis=0).astype(np.float32)
        self.res_svd = TruncatedSVD(n_components=self.svd_dim, random_state=seed + 1)
        self.Z_res_tr = self.res_svd.fit_transform(R_tr - self.res_mean).astype(np.float32)
        self.V_res = self.res_svd.components_.astype(np.float32)  # (svd_dim, n_genes)

        # 3. Train-only Gene Co-Expression Embeddings G_emb (n_genes, svd_dim):
        # Rows of V_ctrl_T & V_res_T capture how each gene co-varies across all train cells & residuals!
        g_ctrl = self.ctrl_svd.components_.T.astype(np.float32)  # (n_genes, svd_dim)
        g_res = self.res_svd.components_.T.astype(np.float32)
        g_comb = 0.5 * g_ctrl + 0.5 * g_res
        norms = np.linalg.norm(g_comb, axis=1, keepdims=True)
        self.gene_coexpr_emb = np.where(norms > 1e-8, g_comb / np.maximum(norms, 1e-8), 0.0).astype(np.float32)

        # 4. Select active 2,048-gene graph universe (top-var residuals + all 15 CAR hallmarks + all train/known perturbed genes)
        res_var = R_tr.var(axis=0)
        must_have: set[int] = set()
        for gl in HALLMARK_MODULES_15.values():
            for g in gl:
                if g in g2i:
                    must_have.add(g2i[g])
        for r in train_recs:
            for sym in _extract_pert_gene_symbols(str(r.get("perturbation_name", ""))):
                if sym in g2i:
                    must_have.add(g2i[sym])
        ranked = [int(i) for i in np.argsort(res_var)[::-1]]
        selected = list(sorted(must_have))
        seen = set(selected)
        cap = min(int(graph_genes), self.n_genes)
        for idx in ranked:
            if len(selected) >= cap:
                break
            if idx not in seen:
                selected.append(idx)
                seen.add(idx)
        self.graph_gene_idx = np.asarray(sorted(selected[:cap]), dtype=np.int64)
        self.global_to_graph = {int(g): pos for pos, g in enumerate(self.graph_gene_idx)}

        # 5. Build symmetric normalized Co-Expression Graph A_coexpr & GO/Hallmark Perturbation Graph A_pert (strictly train-only!)
        G_sub = self.gene_coexpr_emb[self.graph_gene_idx]  # unit-norm (K, svd_dim)
        self._graph_coexpr_emb = G_sub.astype(np.float32)
        sim = np.clip(G_sub @ G_sub.T, 0.0, 1.0)
        np.fill_diagonal(sim, 0.0)
        k_co = min(15, max(1, len(self.graph_gene_idx) - 1))
        A_co = np.zeros_like(sim, dtype=np.float32)
        top_co = np.argpartition(-sim, kth=k_co, axis=1)[:, :k_co]
        rows_ar = np.arange(len(self.graph_gene_idx))[:, None]
        A_co[rows_ar, top_co] = sim[rows_ar, top_co]
        self.A_coexpr = _normalize_adj(A_co)

        # Perturbation GO/Pathway + Co-Expression Graph (Roohani GEARS architecture)
        A_pt = np.zeros_like(sim, dtype=np.float32)
        k_pt = min(10, max(1, len(self.graph_gene_idx) - 1))
        top_pt = np.argpartition(-sim, kth=k_pt, axis=1)[:, :k_pt]
        A_pt[rows_ar, top_pt] = 0.5 * sim[rows_ar, top_pt]
        # Connect co-annotated functional pathway / CAR hallmark genes with strong GO edge weight 1.0
        for gl in HALLMARK_MODULES_15.values():
            g_pos = [self.global_to_graph[g2i[g]] for g in gl if g in g2i and g2i[g] in self.global_to_graph]
            for a_i in g_pos:
                for b_i in g_pos:
                    if a_i != b_i:
                        A_pt[a_i, b_i] = max(A_pt[a_i, b_i], 1.0)
        self.A_pert = _normalize_adj(A_pt)

        # Core 6 hallmark tensors for exact V3-Dense loss parity
        self.hallmark_tensors: list[torch.Tensor] = []
        for m in CORE_6_HALLMARKS:
            idxs = [g2i[g] for g in HALLMARK_MODULES_15[m] if g in g2i]
            if len(idxs) >= 2:
                self.hallmark_tensors.append(torch.tensor(idxs, dtype=torch.long))

        print(
            f"[CoexprBank] Built train-only SVD(d={self.svd_dim}) + {len(self.graph_gene_idx)}-gene "
            f"Coexpr/GO graphs from {len(train_recs)} train rows in {time.perf_counter() - t0:.1f}s"
        )

    def encode_meta(self, recs: list[dict[str, Any]]) -> np.ndarray:
        return self.ohe.transform([_meta_fields(r) for r in recs]).astype(np.float32)

    def encode_ctrl_svd(self, C: np.ndarray, M: np.ndarray) -> np.ndarray:
        z = self.ctrl_svd.transform((C * M.astype(np.float32)) - self.ctrl_mean)
        return self.ctrl_sc.transform(z).astype(np.float32)

    def encode_pert_coexpr(self, recs: list[dict[str, Any]]) -> np.ndarray:
        out = np.zeros((len(recs), self.svd_dim), dtype=np.float32)
        for i, r in enumerate(recs):
            syms = _extract_pert_gene_symbols(str(r.get("perturbation_name", "")))
            idxs = [self.g2i[s] for s in syms if s in self.g2i]
            if idxs:
                out[i] = self.gene_coexpr_emb[idxs].mean(axis=0)
        return out

    def encode_pert_graph_indicator(self, recs: list[dict[str, Any]]) -> np.ndarray:
        """Multi-hot indicator over graph_gene_idx with train-only top-5 coexpr projection for out-of-graph HGNC targets."""
        k = len(self.graph_gene_idx)
        out = np.zeros((len(recs), k), dtype=np.float32)
        top_nb = min(5, k)
        for i, r in enumerate(recs):
            syms = _extract_pert_gene_symbols(str(r.get("perturbation_name", "")))
            row = np.zeros((k,), dtype=np.float32)
            for s in syms:
                gid = self.g2i.get(s)
                if gid is None:
                    continue
                if gid in self.global_to_graph:
                    row[self.global_to_graph[gid]] += 1.0
                else:
                    # Strictly train-only co-expression projection onto top-5 positive-cosine neighbors inside graph_gene_idx
                    emb = self.gene_coexpr_emb[gid]
                    if float(np.linalg.norm(emb)) > 1e-8:
                        sims = self._graph_coexpr_emb @ emb
                        cand = np.argpartition(-sims, kth=top_nb - 1)[:top_nb]
                        cand_s = sims[cand]
                        pos_m = cand_s > 1e-6
                        if pos_m.any():
                            w_nb = cand_s[pos_m] / float(cand_s[pos_m].sum())
                            row[cand[pos_m]] += w_nb.astype(np.float32)
            rsum = float(row.sum())
            if rsum > 1e-8:
                out[i] = row / rsum
        return out

    def decode_svd_residual(self, Z_res: np.ndarray, B: np.ndarray) -> np.ndarray:
        pred = (Z_res.astype(np.float32) @ self.V_res) + self.res_mean[None, :]
        return np.maximum(pred, -B).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Exact V3-Dense 6-Term Differentiable Biological Loss (CPU-Fast)
# ---------------------------------------------------------------------------

def compute_v3_dense_bio_loss(
    pred_res: torch.Tensor,
    true_res: torch.Tensor,
    ctrl: torch.Tensor,
    base: torch.Tensor,
    tgt: torch.Tensor,
    eval_mask: torch.Tensor,
    hallmark_tensors: list[torch.Tensor],
) -> torch.Tensor:
    """Matches 01_train_v3_dense_dual_head.py 6-term biological loss verbatim."""
    bsz = int(pred_res.shape[0])
    tot_huber = pred_res.new_zeros(())
    tot_top = pred_res.new_zeros(())
    tot_pear = pred_res.new_zeros(())
    tot_rank = pred_res.new_zeros(())
    tot_sign = pred_res.new_zeros(())
    tot_hm = pred_res.new_zeros(())

    pred_lfc = torch.clamp(base + pred_res, min=0.0) - ctrl
    true_lfc = tgt - ctrl

    for i in range(bsz):
        m = eval_mask[i]
        if int(m.sum().item()) < 5:
            continue
        pr, tr = pred_res[i, m], true_res[i, m]
        tot_huber = tot_huber + F.smooth_l1_loss(pr, tr, beta=0.25)

        k512 = min(512, int(tr.numel()))
        top_idx = torch.topk(tr.abs(), k=k512, largest=True, sorted=True).indices
        pr_t, tr_t = pr[top_idx], tr[top_idx]
        tot_top = tot_top + F.smooth_l1_loss(pr_t, tr_t, beta=0.25)

        # Eps-safe Pearson loss
        pr_c = pr_t - pr_t.mean()
        tr_c = tr_t - tr_t.mean()
        pear = (pr_c * tr_c).sum() / (torch.sqrt((pr_c * pr_c).sum() + 1e-6) * torch.sqrt((tr_c * tr_c).sum() + 1e-6))
        tot_pear = tot_pear + (1.0 - pear)

        # Pairwise ranking surrogate for Spearman
        n_pairs = min(192, k512)
        p_a = torch.randint(0, k512, (n_pairs,), device=pr.device)
        p_b = torch.randint(0, k512, (n_pairs,), device=pr.device)
        diff_t = tr_t[p_a] - tr_t[p_b]
        valid_p = diff_t.abs() > 0.02
        if valid_p.any():
            sgn = torch.sign(diff_t[valid_p])
            tot_rank = tot_rank + F.softplus(-4.0 * sgn * (pr_t[p_a[valid_p]] - pr_t[p_b[valid_p]])).mean()

        # Top-50 sign margin (exact 01_train_v3_dense_dual_head.py parity: slope -5.0)
        k50 = min(50, k512)
        tr50, pr50 = tr_t[:k50], pr_t[:k50]
        nz50 = tr50.abs() > 0.02
        if nz50.any():
            tot_sign = tot_sign + F.softplus(-5.0 * torch.sign(tr50[nz50]) * pr50[nz50]).mean()

        # 6 CAR-T hallmark modules (exact 01_train_v3_dense_dual_head.py parity: 0.5*(1-cos) + 0.5*huber(beta=0.10))
        if len(hallmark_tensors) >= 2:
            pm_v = torch.stack([pred_lfc[i, ht].mean() for ht in hallmark_tensors])
            tm_v = torch.stack([true_lfc[i, ht].mean() for ht in hallmark_tensors])
            hm_denom = torch.sqrt((pm_v * pm_v).sum() + 1e-6) * torch.sqrt((tm_v * tm_v).sum() + 1e-6)
            hm_cos = (pm_v * tm_v).sum() / hm_denom
            tot_hm = tot_hm + 0.5 * (1.0 - hm_cos) + 0.5 * F.smooth_l1_loss(pm_v, tm_v, beta=0.10)

    inv_b = 1.0 / float(max(1, bsz))
    return inv_b * (1.0 * tot_huber + 1.5 * tot_top + 0.50 * tot_pear + 0.35 * tot_rank + 0.20 * tot_sign + 0.25 * tot_hm)


# ---------------------------------------------------------------------------
# 3. Published Non-Neural / Classical Perturbation Baselines
# ---------------------------------------------------------------------------

def run_coexpr_svd_linear(
    bank: TrainOnlyCoexprBank,
    tr_recs: list[dict[str, Any]],
    va_recs: list[dict[str, Any]], C_va: np.ndarray, B_va: np.ndarray, T_va: np.ndarray, M_va: np.ndarray,
    te_recs: list[dict[str, Any]], C_te: np.ndarray, B_te: np.ndarray, M_te: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Ahlmann-Eltze (Nature Methods 2025): Train-only gene coexpression SVD + perturbation bilinear Ridge."""
    X_tr = np.concatenate([bank.Z_ctrl_tr_s, bank.encode_pert_coexpr(tr_recs), bank.X_meta_tr], axis=1)
    X_va = np.concatenate([bank.encode_ctrl_svd(C_va, M_va), bank.encode_pert_coexpr(va_recs), bank.encode_meta(va_recs)], axis=1)
    X_te = np.concatenate([bank.encode_ctrl_svd(C_te, M_te), bank.encode_pert_coexpr(te_recs), bank.encode_meta(te_recs)], axis=1)

    R_va_true = (T_va - B_va) * M_va.astype(np.float32)
    best_a, best_mse = 100.0, float("inf")
    for alpha in (10.0, 100.0, 500.0, 2000.0):
        rg = Ridge(alpha=alpha, random_state=seed).fit(X_tr, bank.Z_res_tr)
        pred_va = bank.decode_svd_residual(rg.predict(X_va), B_va)
        mse = float(np.mean(((pred_va - R_va_true) * M_va.astype(np.float32)) ** 2))
        if mse < best_mse:
            best_mse, best_a = mse, alpha
    final_rg = Ridge(alpha=best_a, random_state=seed).fit(X_tr, bank.Z_res_tr)
    return bank.decode_svd_residual(final_rg.predict(X_te), B_te)


def run_knn_cosine_perturb(
    bank: TrainOnlyCoexprBank,
    tr_recs: list[dict[str, Any]],
    te_recs: list[dict[str, Any]], C_te: np.ndarray, B_te: np.ndarray, M_te: np.ndarray,
    k: int = 15,
) -> np.ndarray:
    """Cosine-similarity kNN retrieval in train-only [Ctrl-SVD, Pert-Coexpr, Meta] space."""
    X_tr = np.concatenate([bank.Z_ctrl_tr_s, 1.5 * bank.encode_pert_coexpr(tr_recs), 2.0 * bank.X_meta_tr], axis=1)
    X_te = np.concatenate([bank.encode_ctrl_svd(C_te, M_te), 1.5 * bank.encode_pert_coexpr(te_recs), 2.0 * bank.encode_meta(te_recs)], axis=1)
    X_tr_n = X_tr / np.maximum(np.linalg.norm(X_tr, axis=1, keepdims=True), 1e-8)
    X_te_n = X_te / np.maximum(np.linalg.norm(X_te, axis=1, keepdims=True), 1e-8)
    sim = X_te_n @ X_tr_n.T  # (n_te, n_tr)
    kk = min(int(k), len(tr_recs))
    top_idx = np.argpartition(-sim, kth=kk - 1, axis=1)[:, :kk]
    Z_pred = np.zeros((len(te_recs), bank.svd_dim), dtype=np.float32)
    for i in range(len(te_recs)):
        idxs = top_idx[i]
        s = sim[i, idxs]
        w = np.exp((s - np.max(s)) * 10.0)
        w = w / np.maximum(w.sum(), 1e-8)
        Z_pred[i] = (w[:, None] * bank.Z_res_tr[idxs]).sum(axis=0)
    return bank.decode_svd_residual(Z_pred, B_te)


def run_histgbdt_pca(
    bank: TrainOnlyCoexprBank,
    tr_recs: list[dict[str, Any]],
    te_recs: list[dict[str, Any]], C_te: np.ndarray, B_te: np.ndarray, M_te: np.ndarray,
    n_modes: int = 48,
    max_train: int = 5000,
    seed: int = 42,
) -> np.ndarray:
    """Nonlinear HistGradientBoostingRegressor ensemble over top-48 SVD residual modes."""
    rng = np.random.default_rng(seed)
    n_tr = len(tr_recs)
    sub_idx = rng.choice(n_tr, size=min(n_tr, max_train), replace=False) if n_tr > max_train else np.arange(n_tr)
    p_dim = min(32, bank.svd_dim)
    c_dim = min(64, bank.svd_dim)
    X_tr = np.concatenate([bank.Z_ctrl_tr_s[sub_idx, :c_dim], bank.encode_pert_coexpr([tr_recs[i] for i in sub_idx])[:, :p_dim], bank.X_meta_tr[sub_idx]], axis=1)
    X_te = np.concatenate([bank.encode_ctrl_svd(C_te, M_te)[:, :c_dim], bank.encode_pert_coexpr(te_recs)[:, :p_dim], bank.encode_meta(te_recs)], axis=1)
    k_modes = min(int(n_modes), bank.svd_dim)
    Z_pred = np.zeros((len(te_recs), bank.svd_dim), dtype=np.float32)
    for m in range(k_modes):
        gb = HistGradientBoostingRegressor(max_depth=4, max_iter=60, learning_rate=0.06, l2_regularization=2.0, random_state=seed + m)
        gb.fit(X_tr, bank.Z_res_tr[sub_idx, m])
        Z_pred[:, m] = gb.predict(X_te).astype(np.float32)
    return bank.decode_svd_residual(Z_pred, B_te)


# ---------------------------------------------------------------------------
# 4. PyTorch Neural Perturbation Baselines (GEARS, CPA, scGen, Matched No-LLM, SCFM)
# ---------------------------------------------------------------------------

def _stratified_val_indices(n_val: int, cap: int, seed: int) -> np.ndarray:
    if n_val <= cap:
        return np.arange(n_val, dtype=np.int64)
    rng = np.random.default_rng(seed + 777)
    return np.sort(rng.choice(n_val, size=cap, replace=False).astype(np.int64))


def _balanced_sample_indices(recs: list[dict[str, Any]], n_samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = np.asarray([max(0.05, float(r.get("domain_weight_v3", 1.0))) for r in recs], dtype=np.float64)
    w = w / w.sum()
    return rng.choice(len(recs), size=n_samples, replace=True, p=w)


class _GearsGoGnnNet(nn.Module):
    """Roohani (Nat Biotechnol 2024) GEARS architecture: 2-layer GO pert GCN + 2-layer gene co-expression GCN."""

    def __init__(
        self,
        n_graph: int,
        n_genes: int,
        meta_dim: int,
        gene_init_emb: np.ndarray,
        A_pert: torch.Tensor,
        A_coexpr: torch.Tensor,
        hid: int = 64,
    ) -> None:
        super().__init__()
        self.register_buffer("A_pert", A_pert)
        self.register_buffer("A_coexpr", A_coexpr)
        self.register_buffer("gene_init", torch.from_numpy(gene_init_emb.astype(np.float32)))
        g_in = int(gene_init_emb.shape[1])

        # Perturbation GO/Hallmark GNN (propagates seen perturbations to unseen Axis 1 gene targets!)
        self.pert_gcn1 = nn.Linear(g_in, hid)
        self.pert_gcn2 = nn.Linear(hid, hid)
        self.meta_enc = nn.Sequential(nn.Linear(meta_dim, hid), nn.LayerNorm(hid), nn.SiLU(), nn.Linear(hid, hid))

        # Per-gene basal + perturbation fusion -> 2-layer Gene Co-Expression GNN
        self.gene_in_proj = nn.Linear(2 + hid, hid)
        self.co_gcn1 = nn.Linear(hid, hid)
        self.co_gcn2 = nn.Linear(hid, 1)
        # Global low-rank readout from pooled graph state to remaining non-graph genes
        self.global_readout = nn.Sequential(
            nn.LayerNorm(hid * 2), nn.Linear(hid * 2, 256), nn.SiLU(), nn.Linear(256, n_genes)
        )
        nn.init.zeros_(self.global_readout[-1].weight)
        nn.init.zeros_(self.global_readout[-1].bias)

    def forward(
        self,
        ctrl_g: torch.Tensor,
        prior_g: torch.Tensor,
        pert_ind: torch.Tensor,
        meta_x: torch.Tensor,
        graph_idx: torch.Tensor,
        base_full: torch.Tensor,
    ) -> torch.Tensor:
        # 1. Perturbation GO GNN over all graph genes -> (K, hid)
        h_p = F.silu(self.pert_gcn1(self.A_pert @ self.gene_init))
        h_p = self.pert_gcn2(self.A_pert @ h_p)  # (K, hid)
        # Pool target gene perturbation node embedding + structured context -> (B, hid)
        p_ctx = (pert_ind @ h_p) + self.meta_enc(meta_x)  # (B, hid)

        # 2. Gene-level Co-Expression GNN over (B, K, 2 + hid) using fused BLAS mm (10x faster than einsum on CPU)
        bsz, k = ctrl_g.shape
        x_g = torch.cat([ctrl_g.unsqueeze(-1), prior_g.unsqueeze(-1), p_ctx.unsqueeze(1).expand(bsz, k, -1)], dim=-1)
        hg = F.silu(self.gene_in_proj(x_g))
        d_h = hg.shape[-1]
        hg_agg1 = (self.A_coexpr @ hg.transpose(0, 1).reshape(k, bsz * d_h)).reshape(k, bsz, d_h).transpose(0, 1)
        hg = F.silu(self.co_gcn1(hg_agg1))
        hg_agg2 = (self.A_coexpr @ hg.transpose(0, 1).reshape(k, bsz * d_h)).reshape(k, bsz, d_h).transpose(0, 1)
        delta_g = self.co_gcn2(hg_agg2).squeeze(-1)  # (B, K)

        # 3. Scatter graph-gene predictions + global low-rank residual
        h_pool = torch.cat([hg.mean(dim=1), p_ctx], dim=-1)
        pred_full = self.global_readout(h_pool)
        pred_full = pred_full.clone()
        pred_full[:, graph_idx] = pred_full[:, graph_idx] + delta_g
        return torch.maximum(pred_full, -base_full)


def run_gears_go_gnn(
    bank: TrainOnlyCoexprBank,
    tr_recs: list[dict[str, Any]], C_tr: np.ndarray, B_tr: np.ndarray, T_tr: np.ndarray, M_tr: np.ndarray,
    va_recs: list[dict[str, Any]], C_va: np.ndarray, B_va: np.ndarray, T_va: np.ndarray, M_va: np.ndarray,
    te_recs: list[dict[str, Any]], C_te: np.ndarray, B_te: np.ndarray,
    steps: int = 160,
    batch_size: int = 32,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    g_idx_np = bank.graph_gene_idx
    g_idx_t = torch.from_numpy(g_idx_np)
    P_tr = bank.encode_pert_graph_indicator(tr_recs)
    P_va = bank.encode_pert_graph_indicator(va_recs)
    P_te = bank.encode_pert_graph_indicator(te_recs)
    X_meta_va = bank.encode_meta(va_recs)
    X_meta_te = bank.encode_meta(te_recs)

    net = _GearsGoGnnNet(
        n_graph=len(g_idx_np), n_genes=bank.n_genes, meta_dim=bank.X_meta_tr.shape[1],
        gene_init_emb=bank.gene_coexpr_emb[g_idx_np], A_pert=bank.A_pert, A_coexpr=bank.A_coexpr, hid=64,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    R_tr = (T_tr - B_tr).astype(np.float32)
    R_va = (T_va - B_va).astype(np.float32)

    val_sub = _stratified_val_indices(len(va_recs), 256, seed)
    best_val = float("inf")
    best_sd = copy.deepcopy(net.state_dict())

    for st in range(1, steps + 1):
        net.train()
        idx = _balanced_sample_indices(tr_recs, batch_size, seed + st)
        cg = torch.from_numpy(C_tr[idx][:, g_idx_np])
        pg = torch.from_numpy((B_tr[idx] - C_tr[idx])[:, g_idx_np])
        pi = torch.from_numpy(P_tr[idx])
        mx = torch.from_numpy(bank.X_meta_tr[idx])
        bf = torch.from_numpy(B_tr[idx])
        rt = torch.from_numpy(R_tr[idx])
        mt = torch.from_numpy(M_tr[idx])

        opt.zero_grad()
        pred = net(cg, pg, pi, mx, g_idx_t, bf)
        loss = F.smooth_l1_loss(pred[mt], rt[mt], beta=0.25) + 0.5 * F.smooth_l1_loss(pred[:, g_idx_t][mt[:, g_idx_t]], rt[:, g_idx_t][mt[:, g_idx_t]], beta=0.25)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()

        if st % 40 == 0 or st == steps:
            net.eval()
            with torch.no_grad():
                pv = net(
                    torch.from_numpy(C_va[val_sub][:, g_idx_np]),
                    torch.from_numpy((B_va[val_sub] - C_va[val_sub])[:, g_idx_np]),
                    torch.from_numpy(P_va[val_sub]),
                    torch.from_numpy(X_meta_va[val_sub]),
                    g_idx_t,
                    torch.from_numpy(B_va[val_sub]),
                )
                mv = torch.from_numpy(M_va[val_sub])
                vl = float(F.smooth_l1_loss(pv[mv], torch.from_numpy(R_va[val_sub])[mv], beta=0.25).item())
                if vl < best_val:
                    best_val = vl
                    best_sd = copy.deepcopy(net.state_dict())

    net.load_state_dict(best_sd)
    net.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(te_recs), 64):
            e = min(len(te_recs), s + 64)
            p = net(
                torch.from_numpy(C_te[s:e][:, g_idx_np]),
                torch.from_numpy((B_te[s:e] - C_te[s:e])[:, g_idx_np]),
                torch.from_numpy(P_te[s:e]),
                torch.from_numpy(X_meta_te[s:e]),
                g_idx_t,
                torch.from_numpy(B_te[s:e]),
            )
            preds.append(p.numpy().astype(np.float32))
    return np.concatenate(preds, axis=0)


class _CpaCompositionalAENet(nn.Module):
    """Lotfollahi (Mol Syst Biol 2023) CPA: basal AE + compositional additive pert & covariate embeddings."""

    def __init__(self, n_genes: int, pert_dim: int, meta_dim: int, latent: int = 256) -> None:
        super().__init__()
        self.basal_enc = nn.Sequential(
            nn.Linear(n_genes, 512), nn.LayerNorm(512), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(512, latent), nn.LayerNorm(latent),
        )
        self.prior_enc = nn.Sequential(nn.Linear(n_genes, latent), nn.LayerNorm(latent), nn.SiLU())
        self.pert_emb = nn.Sequential(nn.Linear(pert_dim, latent), nn.SiLU(), nn.Linear(latent, latent))
        self.cov_emb = nn.Sequential(nn.Linear(meta_dim, latent), nn.SiLU(), nn.Linear(latent, latent))
        self.decoder = nn.Sequential(
            nn.LayerNorm(latent), nn.Linear(latent, 512), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(512, n_genes),
        )

    def forward(self, x_ctrl: torch.Tensor, x_base: torch.Tensor, pert_x: torch.Tensor, meta_x: torch.Tensor) -> torch.Tensor:
        z_basal = self.basal_enc(x_ctrl) + 0.3 * self.prior_enc(x_base - x_ctrl)
        z_post = z_basal + self.pert_emb(pert_x) + self.cov_emb(meta_x)
        # Residual relative to x_base
        pred_res = self.decoder(z_post) - self.decoder(z_basal)
        return torch.maximum(pred_res, -x_base)


def run_cpa_compositional_ae(
    bank: TrainOnlyCoexprBank,
    tr_recs: list[dict[str, Any]], C_tr: np.ndarray, B_tr: np.ndarray, T_tr: np.ndarray, M_tr: np.ndarray,
    va_recs: list[dict[str, Any]], C_va: np.ndarray, B_va: np.ndarray, T_va: np.ndarray, M_va: np.ndarray,
    te_recs: list[dict[str, Any]], C_te: np.ndarray, B_te: np.ndarray,
    steps: int = 220,
    batch_size: int = 64,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    P_tr = bank.encode_pert_coexpr(tr_recs)
    P_va = bank.encode_pert_coexpr(va_recs)
    P_te = bank.encode_pert_coexpr(te_recs)
    X_meta_va = bank.encode_meta(va_recs)
    X_meta_te = bank.encode_meta(te_recs)

    net = _CpaCompositionalAENet(bank.n_genes, P_tr.shape[1], bank.X_meta_tr.shape[1], latent=256)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    R_tr = (T_tr - B_tr).astype(np.float32)
    R_va = (T_va - B_va).astype(np.float32)

    val_sub = _stratified_val_indices(len(va_recs), 384, seed)
    best_val = float("inf")
    best_sd = copy.deepcopy(net.state_dict())

    for st in range(1, steps + 1):
        net.train()
        idx = _balanced_sample_indices(tr_recs, batch_size, seed + st)
        xc, xb, rt, mt = torch.from_numpy(C_tr[idx]), torch.from_numpy(B_tr[idx]), torch.from_numpy(R_tr[idx]), torch.from_numpy(M_tr[idx])
        opt.zero_grad()
        pred = net(xc, xb, torch.from_numpy(P_tr[idx]), torch.from_numpy(bank.X_meta_tr[idx]))
        loss = F.smooth_l1_loss(pred[mt], rt[mt], beta=0.25)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()
        if st % 40 == 0 or st == steps:
            net.eval()
            with torch.no_grad():
                pv = net(torch.from_numpy(C_va[val_sub]), torch.from_numpy(B_va[val_sub]), torch.from_numpy(P_va[val_sub]), torch.from_numpy(X_meta_va[val_sub]))
                mv = torch.from_numpy(M_va[val_sub])
                vl = float(F.smooth_l1_loss(pv[mv], torch.from_numpy(R_va[val_sub])[mv], beta=0.25).item())
                if vl < best_val:
                    best_val, best_sd = vl, copy.deepcopy(net.state_dict())

    net.load_state_dict(best_sd)
    net.eval()
    with torch.no_grad():
        return net(torch.from_numpy(C_te), torch.from_numpy(B_te), torch.from_numpy(P_te), torch.from_numpy(X_meta_te)).numpy().astype(np.float32)


class _ScGenVAENet(nn.Module):
    """Lotfollahi (Nat Methods 2019) scGen VAE + latent vector arithmetic."""

    def __init__(self, n_genes: int, latent: int = 128) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_genes, 512), nn.LayerNorm(512), nn.SiLU(), nn.Linear(512, 256), nn.LayerNorm(256), nn.SiLU())
        self.mu = nn.Linear(256, latent)
        self.logvar = nn.Linear(256, latent)
        self.dec = nn.Sequential(nn.Linear(latent, 256), nn.SiLU(), nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, n_genes))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        return self.mu(h), self.logvar(h).clamp(-8.0, 4.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, lv = self.encode(x)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu) if self.training else mu
        return F.relu(self.dec(z)), mu, lv


def run_scgen_condvae(
    bank: TrainOnlyCoexprBank,
    tr_recs: list[dict[str, Any]], C_tr: np.ndarray, B_tr: np.ndarray, T_tr: np.ndarray, M_tr: np.ndarray,
    va_recs: list[dict[str, Any]], C_va: np.ndarray, T_va: np.ndarray, M_va: np.ndarray,
    te_recs: list[dict[str, Any]], C_te: np.ndarray, B_te: np.ndarray,
    steps: int = 200,
    batch_size: int = 64,
    seed: int = 42,
) -> np.ndarray:
    """Lotfollahi (Nat Methods 2019) scGen VAE + latent vector arithmetic (val early-stopped, differential delta).

    Uses exact differential VAE readout `x_hat = max(0, x_ctrl + (dec(z_ctrl + dz) - dec(z_ctrl)))` so
    scGen outputs genuine perturbation shifts without unconverged decoder-collapse (`-x_base`) artifacts;
    identical to `dec(z_ctrl + dz)` whenever `dec(z_ctrl) == x_ctrl`.
    """
    torch.manual_seed(seed)
    net = _ScGenVAENet(bank.n_genes, latent=128)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))

    val_sub = _stratified_val_indices(len(va_recs), 256, seed)
    best_val = float("inf")
    best_sd = copy.deepcopy(net.state_dict())

    for st in range(1, steps + 1):
        net.train()
        idx = _balanced_sample_indices(tr_recs, batch_size, seed + st)
        x_in = torch.from_numpy(np.concatenate([C_tr[idx], T_tr[idx]], axis=0))
        m_in = torch.from_numpy(np.concatenate([M_tr[idx], M_tr[idx]], axis=0))
        opt.zero_grad()
        recon, mu, lv = net(x_in)
        rec_l = F.mse_loss(recon[m_in], x_in[m_in])
        kl = -0.5 * torch.mean(1.0 + lv - mu.pow(2) - lv.exp())
        (rec_l + 5e-4 * kl).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()

        if st % 40 == 0 or st == steps:
            net.eval()
            with torch.no_grad():
                xv = torch.from_numpy(np.concatenate([C_va[val_sub], T_va[val_sub]], axis=0))
                mv = torch.from_numpy(np.concatenate([M_va[val_sub], M_va[val_sub]], axis=0))
                rv, _, _ = net(xv)
                vl = float(F.mse_loss(rv[mv], xv[mv]).item())
                if vl < best_val:
                    best_val, best_sd = vl, copy.deepcopy(net.state_dict())

    net.load_state_dict(best_sd)
    net.eval()
    dz_list = []
    with torch.no_grad():
        for s in range(0, len(tr_recs), 256):
            e = min(len(tr_recs), s + 256)
            mc, _ = net.encode(torch.from_numpy(C_tr[s:e]))
            mt, _ = net.encode(torch.from_numpy(T_tr[s:e]))
            dz_list.append((mt - mc).numpy().astype(np.float32))
    DZ_tr = np.concatenate(dz_list, axis=0)

    # Group latent shifts + coexpression transfer for unseen Axis 1 targets
    by_grp: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(tr_recs):
        by_grp.setdefault((str(r.get("task_type", "")), str(r.get("perturbation_type", ""))), []).append(i)
    grp_dz = {k: DZ_tr[v].mean(axis=0) for k, v in by_grp.items()}
    global_dz = DZ_tr.mean(axis=0)

    P_tr = bank.encode_pert_coexpr(tr_recs)
    P_te = bank.encode_pert_coexpr(te_recs)
    P_tr_n = P_tr / np.maximum(np.linalg.norm(P_tr, axis=1, keepdims=True), 1e-8)
    P_te_n = P_te / np.maximum(np.linalg.norm(P_te, axis=1, keepdims=True), 1e-8)

    with torch.no_grad():
        mu_te, _ = net.encode(torch.from_numpy(C_te))
        mu_te_np = mu_te.numpy()
        z_pred = np.zeros_like(mu_te_np)
        for i, r in enumerate(te_recs):
            key = (str(r.get("task_type", "")), str(r.get("perturbation_type", "")))
            dz = grp_dz.get(key, global_dz).copy()
            if float(np.linalg.norm(P_te[i])) > 1e-6:
                sim = P_tr_n @ P_te_n[i]
                top_k = np.argsort(-sim)[:15]
                s_v = sim[top_k]
                if float(np.max(s_v)) > 0.1:
                    w = np.exp((s_v - np.max(s_v)) * 8.0)
                    w = w / np.maximum(w.sum(), 1e-8)
                    dz = 0.4 * dz + 0.6 * (w[:, None] * DZ_tr[top_k]).sum(axis=0)
            z_pred[i] = mu_te_np[i] + dz
        x_dec_ctrl = F.relu(net.dec(mu_te)).numpy().astype(np.float32)
        x_dec_post = F.relu(net.dec(torch.from_numpy(z_pred))).numpy().astype(np.float32)
        x_hat = np.maximum(0.0, C_te + (x_dec_post - x_dec_ctrl)).astype(np.float32)
    return np.maximum(x_hat - B_te, -B_te).astype(np.float32)


class _MatchedDenseFiLMHead(nn.Module):
    """Exact same FiLM + Low-Rank Gene Decoder as CAR-CellGemma V3DenseResidualHead (for No-LLM & SCFM comparisons!)."""

    def __init__(self, ctx_in_dim: int, n_genes: int, latent_dim: int = 512, expr_dim: int = 384, dropout: float = 0.15) -> None:
        super().__init__()
        self.ctx_proj = nn.Sequential(
            nn.LayerNorm(ctx_in_dim), nn.Linear(ctx_in_dim, latent_dim), nn.SiLU(),
            nn.Dropout(dropout), nn.LayerNorm(latent_dim),
        )
        self.ctrl_enc = nn.Sequential(nn.Linear(n_genes, expr_dim), nn.LayerNorm(expr_dim), nn.SiLU(), nn.Dropout(dropout))
        self.prior_enc = nn.Sequential(nn.Linear(n_genes, latent_dim - expr_dim), nn.LayerNorm(latent_dim - expr_dim), nn.SiLU(), nn.Dropout(dropout))
        self.film_gamma = nn.Linear(latent_dim, latent_dim)
        self.film_beta = nn.Linear(latent_dim, latent_dim)
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(latent_dim * 3), nn.Linear(latent_dim * 3, latent_dim), nn.SiLU(),
            nn.Dropout(dropout), nn.LayerNorm(latent_dim), nn.Linear(latent_dim, latent_dim), nn.SiLU(),
        )
        self.gene_decoder = nn.Linear(latent_dim, n_genes)
        self.ctrl_diag_proj = nn.Linear(latent_dim, n_genes)
        nn.init.normal_(self.gene_decoder.weight, std=0.005)
        nn.init.zeros_(self.gene_decoder.bias)
        nn.init.zeros_(self.ctrl_diag_proj.weight)
        nn.init.zeros_(self.ctrl_diag_proj.bias)

    def forward(self, ctx_x: torch.Tensor, x_ctrl: torch.Tensor, x_base: torch.Tensor) -> torch.Tensor:
        h_ctx = self.ctx_proj(ctx_x)
        h_expr = torch.cat([self.ctrl_enc(x_ctrl), self.prior_enc(x_base - x_ctrl)], dim=-1)
        gamma = 1.0 + 0.25 * torch.tanh(self.film_gamma(h_ctx))
        beta = self.film_beta(h_ctx)
        h_mod = gamma * h_expr + beta
        h_fused = self.fusion_mlp(torch.cat([h_ctx, h_mod, h_ctx * h_mod], dim=-1))
        diag_c = 0.25 * torch.tanh(self.ctrl_diag_proj(h_fused))
        pred_res = self.gene_decoder(h_fused) + diag_c * x_ctrl
        return torch.maximum(pred_res, -x_base)


def train_matched_film_head(
    ctx_tr: np.ndarray, tr_recs: list[dict[str, Any]], C_tr: np.ndarray, B_tr: np.ndarray, T_tr: np.ndarray, M_tr: np.ndarray,
    ctx_va: np.ndarray, C_va: np.ndarray, B_va: np.ndarray, T_va: np.ndarray, M_va: np.ndarray,
    ctx_te: np.ndarray, C_te: np.ndarray, B_te: np.ndarray,
    hallmark_tensors: list[torch.Tensor],
    steps: int = 240,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
) -> np.ndarray:
    """Trains the exact V3DenseResidualHead architecture + 6-term bio loss on arbitrary context features (No-LLM or SCFM)."""
    torch.manual_seed(seed)
    sc = StandardScaler()
    ct_tr = np.clip(sc.fit_transform(np.nan_to_num(ctx_tr, 0.0)), -8.0, 8.0).astype(np.float32)
    ct_va = np.clip(sc.transform(np.nan_to_num(ctx_va, 0.0)), -8.0, 8.0).astype(np.float32)
    ct_te = np.clip(sc.transform(np.nan_to_num(ctx_te, 0.0)), -8.0, 8.0).astype(np.float32)

    net = _MatchedDenseFiLMHead(ctx_in_dim=ct_tr.shape[1], n_genes=C_tr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    R_tr = (T_tr - B_tr).astype(np.float32)
    R_va = (T_va - B_va).astype(np.float32)

    val_sub = _stratified_val_indices(len(C_va), 256, seed)
    best_val = float("inf")
    best_sd = copy.deepcopy(net.state_dict())

    for st in range(1, steps + 1):
        net.train()
        idx = _balanced_sample_indices(tr_recs, batch_size, seed + st)
        opt.zero_grad()
        pred = net(torch.from_numpy(ct_tr[idx]), torch.from_numpy(C_tr[idx]), torch.from_numpy(B_tr[idx]))
        loss = compute_v3_dense_bio_loss(
            pred, torch.from_numpy(R_tr[idx]), torch.from_numpy(C_tr[idx]),
            torch.from_numpy(B_tr[idx]), torch.from_numpy(T_tr[idx]), torch.from_numpy(M_tr[idx]), hallmark_tensors,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        opt.step()
        sched.step()

        if st % 40 == 0 or st == steps:
            net.eval()
            with torch.no_grad():
                pv = net(torch.from_numpy(ct_va[val_sub]), torch.from_numpy(C_va[val_sub]), torch.from_numpy(B_va[val_sub]))
                vl = float(compute_v3_dense_bio_loss(
                    pv, torch.from_numpy(R_va[val_sub]), torch.from_numpy(C_va[val_sub]),
                    torch.from_numpy(B_va[val_sub]), torch.from_numpy(T_va[val_sub]), torch.from_numpy(M_va[val_sub]), hallmark_tensors,
                ).item())
                if vl < best_val:
                    best_val, best_sd = vl, copy.deepcopy(net.state_dict())

    net.load_state_dict(best_sd)
    net.eval()
    with torch.no_grad():
        return net(torch.from_numpy(ct_te), torch.from_numpy(C_te), torch.from_numpy(B_te)).numpy().astype(np.float32)


def run_scfm_perturbation_arms(
    scfm_name: str,
    emb_tr: np.ndarray, pert_tr: np.ndarray, tr_recs: list[dict[str, Any]], C_tr: np.ndarray, B_tr: np.ndarray, T_tr: np.ndarray, M_tr: np.ndarray,
    emb_va: np.ndarray, pert_va: np.ndarray, va_recs: list[dict[str, Any]], C_va: np.ndarray, B_va: np.ndarray, T_va: np.ndarray, M_va: np.ndarray,
    emb_te: np.ndarray, pert_te: np.ndarray, te_recs: list[dict[str, Any]], C_te: np.ndarray, B_te: np.ndarray,
    bank: TrainOnlyCoexprBank,
    EM_tr: np.ndarray | None = None,
    EM_va: np.ndarray | None = None,
    steps: int = 240,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Runs BOTH a LinearProbe (Ridge -> SVD) AND a Matched FiLM DenseHead on official pretrained SCFM embeddings."""
    meta_tr = bank.encode_meta(tr_recs)
    meta_va = bank.encode_meta(va_recs)
    meta_te = bank.encode_meta(te_recs)
    ctx_tr = np.concatenate([emb_tr, pert_tr, meta_tr], axis=1)
    ctx_va = np.concatenate([emb_va, pert_va, meta_va], axis=1)
    ctx_te = np.concatenate([emb_te, pert_te, meta_te], axis=1)

    # 1. LinearProbe (strictly train-only Ridge into residual SVD space, alpha tuned on val)
    sc = StandardScaler()
    Xtr_s = np.clip(sc.fit_transform(np.nan_to_num(ctx_tr, 0.0)), -8.0, 8.0)
    Xva_s = np.clip(sc.transform(np.nan_to_num(ctx_va, 0.0)), -8.0, 8.0)
    Xte_s = np.clip(sc.transform(np.nan_to_num(ctx_te, 0.0)), -8.0, 8.0)
    Z_res_sub = bank.res_svd.transform(((T_tr - B_tr) * M_tr.astype(np.float32)) - bank.res_mean).astype(np.float32)
    R_va_true = (T_va - B_va) * M_va.astype(np.float32)

    best_a, best_mse = 100.0, float("inf")
    for alpha in (10.0, 100.0, 500.0, 2000.0):
        rg = Ridge(alpha=alpha, random_state=seed).fit(Xtr_s, Z_res_sub)
        pv = bank.decode_svd_residual(rg.predict(Xva_s), B_va)
        mse = float(np.mean(((pv - R_va_true) * M_va.astype(np.float32)) ** 2))
        if mse < best_mse:
            best_mse, best_a = mse, alpha
    pred_linear = bank.decode_svd_residual(Ridge(alpha=best_a, random_state=seed).fit(Xtr_s, Z_res_sub).predict(Xte_s), B_te)

    # 2. Matched FiLM DenseHead (exact same head + clean-bio clinical eval_mask + 6-term bio loss as V3_Dense_PureNeural!)
    pred_film = train_matched_film_head(
        ctx_tr, tr_recs, C_tr, B_tr, T_tr, EM_tr if EM_tr is not None else M_tr,
        ctx_va, C_va, B_va, T_va, EM_va if EM_va is not None else M_va,
        ctx_te, C_te, B_te,
        bank.hallmark_tensors, steps=steps, batch_size=32, lr=1e-3, seed=seed,
    )
    return {
        f"{scfm_name}_LinearProbe": pred_linear,
        f"{scfm_name}_FiLM_DenseHead": pred_film,
    }
