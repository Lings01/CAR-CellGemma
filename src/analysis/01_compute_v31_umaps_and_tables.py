#!/usr/bin/env python3
"""Compute 100% native CAR-CellGemma v3.1 (102-cohort, 10.36M-cell, 632-patient)
Pan-CAR atlas UMAP, baseline metacell UMAP, Stream-2 virtual biomarkers, and
per-cohort clinical & perturbation tables (CPU-only, zero GPU touch).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse, stats
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

OUT_DIR = Path(".")
DATA_DIR = OUT_DIR / "data_v31"
DATA_DIR.mkdir(parents=True, exist_ok=True)

V31_ROOT = Path("./workspace/v3_1")
V31_PROC = V31_ROOT / "data" / "processed"
V31_EVAL = V31_ROOT / "eval" / "v3_1_benchmark"
P2_DIR = V31_ROOT / "checkpoints" / "p2_tristream_survival_v3_1"
MIL_DIR = V31_ROOT / "corpus" / "mil_v3"
VOCAB_PATH = Path("./workspace/v2/data/processed/gene_vocab.json")
ED1_V31 = Path("./manuscript_artifacts/final_v3_1/source_data/ED_Fig1_Cohort_QC_and_Coverage_source_data.csv")


def map_lineage(val: str) -> str:
    s = str(val).strip()
    if s in ("CAR_T", "CAR_T_CD8", "CAR_T_CD4"):
        return "CAR-T"
    if s in ("T_CD8", "CD8_T"):
        return "CD8+ T"
    if s in ("T_CD4", "CD4_T"):
        return "CD4+ T"
    if s in ("T_Other", "T_cell", "T_Reg", "Treg"):
        return "Other T"
    if s in ("NK", "NKT", "NK_CAR_NK"):
        return "NK / NKT"
    if s in ("Myeloid", "Monocyte", "Macrophage", "DC", "Myeloid_Macrophage"):
        return "Myeloid / CAR-M"
    if s in ("B_cell", "B_Plasma"):
        return "B / Plasma"
    if s in ("Malignant_Tumor", "Tumor_Plasma", "Tumor_B", "Tumor_Solid", "Tumor"):
        return "Malignant Tumor"
    if s in ("Stromal_MSC", "Stromal", "Fibroblast"):
        return "Stromal / MSC"
    return "Other"


def read_obs_col_h5(grp, col_name: str, n_obs: int) -> np.ndarray:
    if col_name not in grp:
        return np.array(["Other"] * n_obs, dtype=object)
    node = grp[col_name]
    if isinstance(node, h5py.Group) and "categories" in node and "codes" in node:
        cats = [c.decode("utf-8") if isinstance(c, (bytes, bytearray)) else str(c) for c in node["categories"][:]]
        codes = node["codes"][:]
        return np.array([cats[c] if 0 <= c < len(cats) else "Other" for c in codes], dtype=object)
    raw = node[:]
    return np.array([x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x) for x in raw], dtype=object)


def sample_h5ad_fast(path: Path, n_take_max: int, rng_obj) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, int]:
    with h5py.File(path, "r") as f:
        var_grp = f["var"]
        vidx_key = var_grp.attrs.get("_index", "_index")
        if vidx_key not in var_grp:
            vidx_key = next(k for k in var_grp.keys() if "index" in k or "gene" in k)
        vnames = np.array([x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x) for x in var_grp[vidx_key][:]])
        n_vars = len(vnames)

        obs_grp = f["obs"]
        oidx_key = obs_grp.attrs.get("_index", "_index")
        n_obs = len(obs_grp[oidx_key])
        n_take = min(n_take_max, n_obs)
        idx = np.sort(rng_obj.choice(n_obs, size=n_take, replace=False))
        ct_all = read_obs_col_h5(obs_grp, "cell_type_coarse", n_obs)
        ct_sub = ct_all[idx]

        X_node = f["X"]
        if isinstance(X_node, h5py.Group):
            indptr = X_node["indptr"][:]
            indices_ds = X_node["indices"]
            data_ds = X_node["data"]
            rows_data, rows_idx, new_ptr = [], [], [0]
            for r in idx:
                s, e = int(indptr[r]), int(indptr[r + 1])
                if e > s:
                    rows_idx.append(indices_ds[s:e])
                    rows_data.append(data_ds[s:e].astype(np.float32))
                new_ptr.append(new_ptr[-1] + (e - s))
            all_idx = np.concatenate(rows_idx) if rows_idx else np.array([], dtype=np.int32)
            all_data = np.concatenate(rows_data) if rows_data else np.array([], dtype=np.float32)
            X_sub = sparse.csr_matrix((all_data, all_idx, np.array(new_ptr, dtype=np.int64)), shape=(n_take, n_vars))
        else:
            mat = np.vstack([X_node[int(r), :] for r in idx]).astype(np.float32)
            X_sub = sparse.csr_matrix(mat)
    return X_sub, vnames, ct_sub, n_obs


def build_atlas_umap_102() -> None:
    print("[1/3] Building 102-cohort Pan-CAR single-cell atlas UMAP...", flush=True)
    rng = np.random.default_rng(42)
    ed1_df = pd.read_csv(ED1_V31)
    assert len(ed1_df) == 102, f"Expected 102 cohorts in ED1, got {len(ed1_df)}"
    role_map = dict(zip(ed1_df["cohort_id"], ed1_df["split_role"]))
    valid_cids = set(ed1_df["cohort_id"].astype(str))

    h5ads = sorted(p for p in V31_PROC.glob("*.h5ad") if p.stem in valid_cids)
    print(f"  Matched {len(h5ads)}/102 harmonized .h5ad files", flush=True)

    vocab = json.loads(VOCAB_PATH.read_text())["genes"]
    v2i = {str(g).upper(): i for i, g in enumerate(vocab)}
    n_vocab = len(vocab)

    X_blocks = []
    obs_frames = []
    cohort_rows = []
    for ci, p in enumerate(h5ads, 1):
        cid = p.stem
        try:
            X_sub, vnames, raw_ct, n_cells = sample_h5ad_fast(p, 250, rng)
            n_take = X_sub.shape[0]
            v_upper = [str(g).upper() for g in vnames]
            if len(v_upper) == n_vocab and v_upper[0] == vocab[0] and v_upper[-1] == vocab[-1]:
                X_aligned = X_sub
            else:
                col_map = np.array([v2i.get(g, -1) for g in v_upper], dtype=np.int32)
                coo = X_sub.tocoo()
                mapped = col_map[coo.col]
                keep = mapped >= 0
                X_aligned = sparse.csr_matrix((coo.data[keep], (coo.row[keep], mapped[keep])), shape=(n_take, n_vocab))
            lineages = np.array([map_lineage(x) for x in raw_ct])
            X_blocks.append(X_aligned)
            obs_frames.append(pd.DataFrame({
                "cohort_id": cid,
                "cell_type_coarse": raw_ct,
                "lineage": lineages,
                "split_role": role_map.get(cid, "unknown"),
            }, index=[f"{cid}_{i}" for i in range(n_take)]))
            cohort_rows.append({
                "cohort_id": cid,
                "n_cells_total": int(n_cells),
                "n_sampled": int(n_take),
                "split_role": role_map.get(cid, "unknown"),
                "top_lineage": pd.Series(lineages).value_counts().index[0],
            })
            if ci % 20 == 0 or ci == len(h5ads):
                print(f"  Sampled {ci}/{len(h5ads)} cohorts ({sum(len(df) for df in obs_frames)} cells)...", flush=True)
        except Exception as e:
            print(f"  WARN skipping {cid}: {e}", flush=True)

    X_all = sparse.vstack(X_blocks, format="csr")
    obs_all = pd.concat(obs_frames, axis=0)
    comb = ad.AnnData(X=X_all, obs=obs_all, var=pd.DataFrame(index=vocab))
    print(f"  Concatenated 102-cohort stratified atlas: {comb.shape}", flush=True)

    var_names = np.array(comb.var_names.astype(str))
    keep_g = np.array([not (g.startswith("MT-") or g in {"HBA1","HBA2","HBB","HBD","HBG1","HBG2","HBM","HBQ1","HBZ","ALAS2"}) for g in var_names])
    comb_bio = comb[:, keep_g].copy()
    sc.pp.highly_variable_genes(comb_bio, n_top_genes=2000, flavor="seurat")
    comb_hvg = comb_bio[:, comb_bio.var["highly_variable"]].copy()
    sc.pp.pca(comb_hvg, n_comps=40, svd_solver="arpack", random_state=42)
    sc.pp.neighbors(comb_hvg, n_neighbors=20, n_pcs=40, random_state=42)
    sc.tl.umap(comb_hvg, min_dist=0.35, random_state=42)

    umap_df = pd.DataFrame({
        "cell_id": comb_hvg.obs_names,
        "cohort_id": comb_hvg.obs["cohort_id"].values,
        "cell_type_coarse": comb_hvg.obs["cell_type_coarse"].values,
        "lineage": comb_hvg.obs["lineage"].values,
        "split_role": comb_hvg.obs["split_role"].values,
        "umap1": comb_hvg.obsm["X_umap"][:, 0],
        "umap2": comb_hvg.obsm["X_umap"][:, 1],
    })
    umap_df.to_csv(DATA_DIR / "fig1_atlas_umap_v31.csv", index=False)
    pd.DataFrame(cohort_rows).to_csv(DATA_DIR / "fig1_cohort_sample_summary_v31.csv", index=False)
    print(f"  Saved fig1_atlas_umap_v31.csv ({len(umap_df)} cells, lineages={umap_df['lineage'].value_counts().to_dict()})", flush=True)


def build_v31_eval_and_clinical_tables() -> None:
    print("[2/3] Exporting v3.1 benchmark, clinical OOF, survival, and Stream-2 biomarkers...", flush=True)
    for src, dst in [
        (V31_EVAL / "benchmark_hallmark_breakdown.csv", DATA_DIR / "fig3_hallmark_breakdown_v31.csv"),
        (V31_EVAL / "benchmark_per_cohort_summary.csv", DATA_DIR / "fig3_per_cohort_summary_v31.csv"),
        (V31_EVAL / "benchmark_scaling_law_subset_summary.csv", DATA_DIR / "fig2_scaling_law_v31.csv"),
        (P2_DIR / "baseline_loco_per_cohort.csv", DATA_DIR / "fig5_per_cohort_loco_v31.csv"),
    ]:
        pd.read_csv(src).to_csv(dst, index=False)

    oof_base = pd.read_csv(P2_DIR / "oof_predictions_baseline.csv")
    oof_lm = pd.read_csv(P2_DIR / "oof_predictions_landmark.csv")

    key_clin = [
        "ThreeStream_Dual_Attention_MIL",
        "Stream1_2_Comp_VirtualDelta_GBDT",
        "Stream1_2_Comp_VirtualDelta_LinearCox",
        "Stream1_2_3_Full_LinearCox",
        "Stream1_Composition_LinearCox",
        "Stream2_VirtualDelta_Only",
    ]
    oof_resp = oof_base[(oof_base["endpoint"] == "responder_binary") & (oof_base["model"].isin(key_clin))].copy()
    oof_resp.to_csv(DATA_DIR / "fig5_patient_oof_responder_v31.csv", index=False)

    oof_surv = oof_base[(oof_base["endpoint"] == "primary_survival") & (oof_base["model"].isin(key_clin))].copy()
    oof_surv.to_csv(DATA_DIR / "fig5_patient_oof_survival_v31.csv", index=False)

    lm_d28 = oof_lm[
        (oof_lm["endpoint"] == "landmark_d28_survival")
        & (oof_lm["model"].isin(["Landmark_Baseline_Only_GBDT", "Landmark_Baseline_Plus_ObsDelta_GBDT", "Landmark_Full_Base_Virtual_ObsDelta_GBDT"]))
    ].copy()
    lm_d28.to_csv(DATA_DIR / "fig5_landmark_d35_survival_oof_v31.csv", index=False)

    lm_d21 = oof_lm[
        (oof_lm["endpoint"] == "landmark_early_post_survival")
        & (oof_lm["model"].isin(["Landmark_Baseline_Only_GBDT", "Landmark_Baseline_Plus_ObsDelta_GBDT", "Landmark_Full_Base_Virtual_ObsDelta_GBDT"]))
    ].copy()
    lm_d21.to_csv(DATA_DIR / "fig5_landmark_d21_survival_oof_v31.csv", index=False)

    # Stream-2 Virtual Delta biomarker associations across n=439 responders
    s2 = np.load(P2_DIR / "stream2_virtual_deltas.npz", allow_pickle=True)
    s2_bags = s2["bag_ids"].astype(str)
    s2_names = s2["feature_names"].astype(str)
    s2_X = s2["features"].astype(np.float64)
    s2_df = pd.DataFrame(s2_X, columns=s2_names)
    s2_df["bag_id"] = s2_bags

    bag_rows = [json.loads(line) for line in open(MIL_DIR / "baseline_bags_index_v3.jsonl")]
    bag_meta = pd.DataFrame([{
        "bag_id": r["bag_id"],
        "patient_id": r["patient_id"],
        "cohort_id": r["cohort_id"],
        "disease": r.get("disease", ""),
        "primary_branch": r.get("primary_branch", ""),
        "responder_binary": r.get("responder_binary", np.nan),
    } for r in bag_rows])

    m_s2 = bag_meta.merge(s2_df, on="bag_id", how="inner")
    m_s2_resp = m_s2.dropna(subset=["responder_binary"]).groupby("patient_id", as_index=False).first()
    bio_rows = []
    y = m_s2_resp["responder_binary"].values.astype(float)
    for col in s2_names:
        x = m_s2_resp[col].values.astype(float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 20 or np.std(x[ok]) < 1e-12:
            continue
        rho, p_sp = stats.spearmanr(x[ok], y[ok])
        x1, x0 = x[ok & (y == 1)], x[ok & (y == 0)]
        _, p_mw = stats.mannwhitneyu(x1, x0, alternative="two-sided") if (len(x1) > 2 and len(x0) > 2) else (0, 1.0)
        bio_rows.append({
            "feature": col,
            "n_patients": int(ok.sum()),
            "spearman_rho": float(rho),
            "spearman_p": float(p_sp),
            "mw_p": float(p_mw),
            "mean_R": float(np.mean(x1)),
            "mean_NR": float(np.mean(x0)),
            "cohen_d": float((np.mean(x1) - np.mean(x0)) / (np.sqrt(0.5 * (np.var(x1) + np.var(x0))) + 1e-9)),
        })
    bio_df = pd.DataFrame(bio_rows).sort_values("spearman_rho", key=np.abs, ascending=False)
    bio_df.to_csv(DATA_DIR / "fig5_stream2_virtual_biomarkers_v31.csv", index=False)
    print(f"  Top 10 v3.1 Stream-2 Δ_virtual biomarkers (n={int(bio_df['n_patients'].max())}):", flush=True)
    print(bio_df.head(10)[["feature", "n_patients", "spearman_rho", "mw_p", "cohen_d"]].to_string(index=False), flush=True)

    # [3/3] v3.1 CellGemma T/CAR-T Metacell Embedding UMAP
    print("[3/3] Computing v3.1 CellGemma T/CAR-T metacell embedding UMAP...", flush=True)
    s3 = np.load(P2_DIR / "stream3_cellgemma_embeddings.npz", allow_pickle=True)
    s3_bags = s3["bag_ids"].astype(str)
    t_emb = s3["t_emb_flat"].astype(np.float32)
    t_indptr = s3["t_indptr"].astype(int)

    mil_oof_map = oof_resp[oof_resp["model"] == "ThreeStream_Dual_Attention_MIL"].set_index("patient_id")["pred"].to_dict()
    bm_idx = bag_meta.set_index("bag_id").to_dict(orient="index")

    mc_meta = []
    for bi, bid in enumerate(s3_bags):
        a, b = t_indptr[bi], t_indptr[bi + 1]
        info = bm_idx.get(bid, {})
        pid = info.get("patient_id", bid)
        for _ in range(b - a):
            mc_meta.append({
                "bag_id": bid,
                "patient_id": pid,
                "cohort_id": info.get("cohort_id", ""),
                "disease": info.get("disease", ""),
                "primary_branch": info.get("primary_branch", ""),
                "responder_binary": info.get("responder_binary", np.nan),
                "mil_oof_pred": mil_oof_map.get(pid, np.nan),
            })
    mc_df = pd.DataFrame(mc_meta)
    assert len(mc_df) == len(t_emb), f"Mismatch {len(mc_df)} vs {len(t_emb)}"

    adata_mc = ad.AnnData(X=t_emb, obs=mc_df)
    sc.pp.pca(adata_mc, n_comps=30, svd_solver="arpack", random_state=42)
    sc.pp.neighbors(adata_mc, n_neighbors=25, n_pcs=30, random_state=42)
    sc.tl.umap(adata_mc, min_dist=0.30, random_state=42)

    X_pca = adata_mc.obsm["X_pca"]
    nbrs = NearestNeighbors(n_neighbors=100, metric="cosine", n_jobs=16).fit(X_pca)
    _, indices = nbrs.kneighbors(X_pca)
    y_resp = mc_df["responder_binary"].values.astype(float)
    p_mil = mc_df["mil_oof_pred"].values.astype(float)
    global_resp_rate = np.nanmean(y_resp)
    local_resp = np.array([np.nanmean(y_resp[row]) for row in indices])
    local_mil = np.array([np.nanmean(p_mil[row]) for row in indices])
    mc_df["umap1"] = adata_mc.obsm["X_umap"][:, 0]
    mc_df["umap2"] = adata_mc.obsm["X_umap"][:, 1]
    mc_df["local_resp_enrichment"] = local_resp - global_resp_rate
    mc_df["local_mil_score"] = local_mil
    mc_df.to_csv(DATA_DIR / "fig5_metacell_umap_v31.csv", index=False)
    print(f"  Saved fig5_metacell_umap_v31.csv ({len(mc_df)} T/CAR-T metacells across {mc_df['patient_id'].nunique()} pts, diseases={mc_df['disease'].value_counts().to_dict()})", flush=True)


if __name__ == "__main__":
    build_atlas_umap_102()
    build_v31_eval_and_clinical_tables()
    print("ALL v3.1 UMAPS & CLINICAL TABLES DONE!", flush=True)
