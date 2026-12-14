#!/usr/bin/env python3
"""Generate publication-grade Bioinformatics / Nature-aesthetic figures for CAR-CellGemma v3.1.

100% native CAR-CellGemma v3.1 data (102 human WTA cohorts, 10,357,342 QC cells, 894 patients/donors,
28,676 paired transitions, 25-arm external SOTA perturbation head-to-head on n=288 held-out transitions,
11/11 blind external hospitals, 36-perturbation v3.1 zero-shot screen, and 632-patient 4-disease
clinical stratification + immortal-time-guarded landmark survival).

Produces editable TrueType vector PDFs (fonttype=42) + 350-DPI PNGs at exact 180 mm double-column width.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib import ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

MM = 1.0 / 25.4
W_FULL = 180.0 * MM  # Exact 180 mm double-column width

import os
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "main"
VAL_DIR = BASE_DIR / "data" / "validation"
V31_SD = DATA_DIR
FIG_DIR = Path(os.environ.get("CAR_CELLGEMMA_FIG_OUT", str(BASE_DIR / "figures_out")))
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Harmonious, muted colorblind-safe scientific palette
C = {
    "crimson": "#B8332A",     # CAR-CellGemma v3.1 (primary highlight)
    "teal": "#0E7490",        # Clinical pillar / secondary CAR-CellGemma
    "slate": "#475569",       # Matched No-LLM FiLM / charcoal text
    "amber": "#D97706",       # Coexpr-SVD / Preclinical pillar
    "indigo": "#4F46E5",      # Geneformer-V2
    "violet": "#7C3AED",      # scGPT
    "orange": "#C2410C",      # Classical Ridge
    "sky": "#0284C7",         # GEARS / Baseline Day-0
    "emerald": "#059669",     # Positive / GOF / Enhancer
    "rose": "#E11D48",        # Negative / Exhaustion
    "gray": "#94A3B8",        # Secondary baselines
    "light_gray": "#CBD5E1",
    "grid": "#E2E8F0",
    "ink": "#0F172A",
    "sub_ink": "#334155",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.0,
        "axes.titlesize": 8.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.9,
        "ytick.labelsize": 6.9,
        "legend.fontsize": 6.6,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#334155",
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "axes.unicode_minus": True,
        "text.color": C["ink"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 350,
    })


def despine(ax, grid: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=C["grid"], linestyle="--", linewidth=0.5, alpha=0.8)
        ax.set_axisbelow(True)


def panel_label(ax, letter: str, dx: float = -0.10, dy: float = 1.07) -> None:
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            va="top", ha="left", color=C["ink"])


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=350, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"  Saved {stem}.pdf / .png", flush=True)


def draw_umap_corner_axes(ax, x_label="UMAP 1", y_label="UMAP 2") -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    x0, y0 = 0.03, 0.04
    ax.annotate("", xy=(x0 + 0.16, y0), xytext=(x0, y0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="#334155", lw=0.9, mutation_scale=7))
    ax.annotate("", xy=(x0, y0 + 0.16), xytext=(x0, y0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="#334155", lw=0.9, mutation_scale=7))
    ax.text(x0 + 0.08, y0 - 0.032, x_label, transform=ax.transAxes, fontsize=6.5, ha="center", va="top", color="#334155")
    ax.text(x0 - 0.025, y0 + 0.08, y_label, transform=ax.transAxes, fontsize=6.5, ha="right", va="center", rotation=90, color="#334155")


def format_p(p: float) -> str:
    if p is None or not np.isfinite(p):
        return ""
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return f"P = {mant:.1f}×10$^{{{exp}}}$"
    if p < 0.1:
        return f"P = {p:.3f}"
    return f"P = {p:.2f}"


def fmt_signed(v: float, nd: int = 3) -> str:
    return f"{v:+.{nd}f}".replace("-", "−")


def fmt_pert_lbl(target: str, mode: str, bold_gene: bool = False, include_car: bool = False) -> str:
    cmd = r"\mathbfit" if bold_gene else r"\mathit"
    if mode == "GOF":
        return rf"${cmd}{{{target}}}$ (OE)"
    if mode == "LOF":
        return rf"${cmd}{{{target}}}$ (KO)"
    return f"{target} (CAR)" if include_car else target


# ==============================================================================
# FIGURE 1: 102-Cohort Pan-CAR Single-Cell Atlas & CAR-CellGemma Architecture
# ==============================================================================
def make_fig1() -> None:
    print("[Fig 1] 102-cohort Pan-CAR atlas UMAP & v3.1 architecture...", flush=True)
    fig = plt.figure(figsize=(W_FULL, 160.0 * MM))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.90, 1.42], hspace=0.28)

    # --- Panel a: Clean vector schematic ---
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(0, 116)
    ax_a.set_ylim(0, 35)
    ax_a.axis("off")
    ax_a.text(-0.015, 1.03, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold", va="top", ha="left")
    ax_a.text(2.4, 34.1, "CAR-CellGemma: language-conditioned continuous perturbation and clinical modeling framework",
              fontsize=8.3, fontweight="bold", va="top", color=C["ink"])

    def card(x, y, w, h, title, lines, fc, ec, title_c=C["ink"]):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.32,rounding_size=1.1",
                             facecolor=fc, edgecolor=ec, linewidth=0.85)
        ax_a.add_patch(box)
        ax_a.text(x + w / 2, y + h - 1.35, title, ha="center", va="top", fontsize=6.3, fontweight="bold", color=title_c)
        step_y = 3.15 if len(lines) <= 3 else 2.85
        start_y = 4.65 if len(lines) <= 3 else 4.55
        for idx, ln in enumerate(lines):
            ax_a.text(x + w / 2, y + h - start_y - idx * step_y, ln, ha="center", va="top", fontsize=5.35, color=C["sub_ink"])

    def arrow(x1, y1, x2, y2, color="#475569"):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8.5,
                              linewidth=1.0, color=color, shrinkA=1, shrinkB=1)
        ax_a.add_patch(arr)

    card(0.6, 17.4, 24.8, 13.0, "Biological Context",
         ["• Gene KG (LOF / GOF / KI)", "• CAR co-stim. & compartment", "• Baseline & prior sentences"],
         "#EFF6FF", "#93C5FD", "#1D4ED8")
    card(0.6, 1.4, 24.8, 13.0, "Baseline Expression",
         [r"• Control state $x_{\mathrm{ctrl}}$", r"• Domain prior $x_{\mathrm{base}}$", "• 20,273 HGNC genes"],
         "#F0FDFA", "#5EEAD4", "#0F766E")
    card(29.2, 17.4, 27.0, 13.0, "CellGemma-E4B LoRA",
         ["• 42-layer shared-KV", "• 258 targets (0.446%, 21.75 GiB)", r"• Masked last + attn. pool $\rightarrow h_{\mathrm{ctx}}$"],
         "#F8FAFC", "#94A3B8", C["ink"])
    card(29.2, 1.4, 27.0, 13.0, "FiLM Modulation",
         [r"• Expression encoder $h_{\mathrm{expr}}$", r"• $\gamma(h_{\mathrm{ctx}})\odot h_{\mathrm{expr}} + \beta(h_{\mathrm{ctx}})$", "• Multi-modal fusion (1,536-d)"],
         "#FEF3C7", "#FCD34D", "#B45309")
    card(60.0, 5.4, 25.8, 20.6, "Continuous Residual",
         ["• All 20,273 genes (≈0.71 s)", "• End-to-end neural decoder", "• Non-negative residual clamp", "• 6-term biological loss"],
         "#FEF2F2", "#FCA5A5", C["crimson"])
    card(89.6, 17.4, 25.6, 13.0, "Preclinical Screen",
         ["• 31 unseen perturb. cohorts", "• Synthetic CAR domains", r"• $\mathit{In\ silico}$ target screen"],
         "#ECFDF5", "#6EE7B7", "#047857")
    card(89.6, 1.4, 25.6, 13.0, "Clinical Translation",
         ["• 11 blind hospitals; 632 pts", r"• Virtual shifts $\Delta_{\mathrm{virtual}}$ + MIL", "• 4-disease & landmark PFS"],
         "#F5F3FF", "#C4B5FD", "#6D28D9")

    arrow(25.8, 23.9, 28.8, 23.9, "#2563EB")
    arrow(25.8, 7.9, 28.8, 7.9, "#0D9488")
    arrow(42.7, 17.0, 42.7, 14.8, "#475569")
    arrow(56.6, 22.0, 59.6, 18.6, "#475569")
    arrow(56.6, 9.0, 59.6, 12.6, "#B45309")
    arrow(86.2, 18.8, 89.2, 22.8, "#059669")
    arrow(86.2, 12.6, 89.2, 8.4, "#7C3AED")

    # --- Bottom row ---
    gs_bot = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.08, 1.02], wspace=0.64)

    # --- Panel b: Real 25,421-cell 102-Cohort Pan-CAR Atlas UMAP ---
    ax_b = fig.add_subplot(gs_bot[0])
    umap_df = pd.read_csv(DATA_DIR / "fig1_atlas_umap_v31.csv")
    lin_order = ["CAR-T", "CD8+ T", "CD4+ T", "NK / NKT", "Myeloid / CAR-M", "Malignant Tumor", "Other T", "Other"]
    lin_colors = {
        "CAR-T": "#0E7490",
        "CD8+ T": "#2563EB",
        "CD4+ T": "#60A5FA",
        "NK / NKT": "#10B981",
        "Myeloid / CAR-M": "#D97706",
        "Malignant Tumor": "#DC2626",
        "Other T": "#7C3AED",
        "Other": "#CBD5E1",
    }
    umap_df["lin_plot"] = umap_df["lineage"].where(umap_df["lineage"].isin(lin_order), "Other")
    for lin in ["Other", "Other T", "CD4+ T", "Myeloid / CAR-M", "CD8+ T", "NK / NKT", "Malignant Tumor", "CAR-T"]:
        sub = umap_df[umap_df["lin_plot"] == lin]
        if len(sub) == 0:
            continue
        lin_disp = lin.replace("+", "⁺")
        ax_b.scatter(sub["umap1"], sub["umap2"], s=1.4, alpha=0.52 if lin != "Other" else 0.30,
                     color=lin_colors[lin], linewidths=0, rasterized=True, label=f"{lin_disp} ({len(sub):,})")
    draw_umap_corner_axes(ax_b)
    ax_b.set_title("102-cohort human pan-CAR atlas\n(10.36M QC cells; 25,421 stratified)", pad=6, fontsize=7.8)
    leg = ax_b.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93,
                      edgecolor=C["grid"], markerscale=3.8, fontsize=6.0, handletextpad=0.3,
                      borderpad=0.30, labelspacing=0.18)
    for lh in leg.legend_handles:
        lh.set_alpha(1.0)
    panel_label(ax_b, "b", dx=-0.13, dy=1.13)

    # --- Panel c & d ---
    gs_r = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[1], height_ratios=[1.38, 1.0], hspace=0.76)

    # Panel c: Verified 102-cohort 7-domain breakdown (SCP1064 properly in Tumor sensitization / drug!)
    ax_c = fig.add_subplot(gs_r[0])
    s1_df = pd.read_csv(DATA_DIR / "Table_S1_102_Cohorts_Catalog_v31.csv")
    c_df = s1_df.groupby(["Domain", "Is_Clinical"], as_index=False).agg(
        n_cohorts=("Cohort_ID", "count"),
        value=("QC_Cells", "sum"),
    )
    c_df["val_m"] = c_df["value"].astype(float) / 1e6
    c_df = c_df.sort_values("val_m", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(c_df))
    bar_cols = [C["teal"] if cl else C["amber"] for cl in c_df["Is_Clinical"]]
    ax_c.barh(y_pos, c_df["val_m"], height=0.62, color=bar_cols, alpha=0.88, edgecolor="none")
    for yp, (_, row) in zip(y_pos, c_df.iterrows()):
        nc = int(row["n_cohorts"])
        ax_c.text(row["val_m"] + 0.09, yp, f"{row['val_m']:.2f}M ({nc}c)", va="center", ha="left", fontsize=6.2, color=C["ink"])
    dom_pretty = {
        "Exhaustion / FOXO1 / cyto.": r"Exhaustion / $\mathit{FOXO1}$ / cytokine",
    }
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([dom_pretty.get(d, d) for d in c_df["Domain"]], fontsize=6.3)
    ax_c.set_xlim(0, 6.25)
    ax_c.set_xlabel("QC-passed human single cells (millions)", fontsize=7.1, labelpad=3)
    ax_c.set_title("Atlas scale across 7 biological domains (102 cohorts)", pad=14, fontsize=7.8)
    despine(ax_c, grid="x")
    handles_c = [mpatches.Patch(color=C["teal"], label="Clinical cohorts (52c, 7.49M)"),
                 mpatches.Patch(color=C["amber"], label="Preclinical / drug (50c, 2.87M)")]
    ax_c.legend(handles=handles_c, loc="lower center", bbox_to_anchor=(0.48, 1.005),
                frameon=False, fontsize=5.9, ncol=2, columnspacing=0.65, handlelength=1.0)
    panel_label(ax_c, "c", dx=-0.46, dy=1.20)

    # Panel d: v3.1 Zero-leakage splits (28,676 paired transitions + 632 baseline pts)
    ax_d = fig.add_subplot(gs_r[1])
    split_lbls = ["Train\n(5-bucket)", "Val.\n(disjoint)", "Axis 1\nPerturb.", "Axis 2\nPatients", "Axis 3\n11 Hosp."]
    split_vals = [18911, 2052, 4012, 449, 3252]
    x_pos = np.arange(len(split_lbls))
    d_cols = [C["slate"], C["gray"], C["emerald"], C["amber"], C["crimson"]]
    ax_d.bar(x_pos, [v / 1000.0 for v in split_vals], width=0.56, color=d_cols, alpha=0.90)
    for xp, val in zip(x_pos, split_vals):
        ax_d.text(xp, val / 1000.0 + 0.50, f"{val:,}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C["ink"])
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(split_lbls, fontsize=6.4)
    ax_d.set_ylim(0, 23.8)
    ax_d.set_ylabel("Transitions (×10³)", fontsize=7.1, labelpad=3)
    ax_d.set_title("Zero-leakage splits (28,676 pairs + 632 baseline pts)", pad=8, fontsize=7.6)
    despine(ax_d, grid="y")
    panel_label(ax_d, "d", dx=-0.46, dy=1.20)

    save_fig(fig, "Fig1_PanCAR_Atlas_and_Architecture")


# ==============================================================================
# FIGURE 2: v3.1 Multi-Axis Perturbation Benchmark, Scaling Law & Whole-Genome LFC
# ==============================================================================
def make_fig2() -> None:
    print("[Fig 2] v3.1 25-arm perturbation benchmark, scaling law & whole-genome LFC...", flush=True)
    sum_df = pd.read_csv(DATA_DIR / "external_perturbation_head2head_summary.csv")
    ex_df = pd.read_csv(DATA_DIR / "external_perturbation_per_example.csv")

    fig = plt.figure(figsize=(W_FULL, 200.0 * MM))
    gs = GridSpec(3, 1, figure=fig, height_ratios=[1.38, 1.12, 1.06], hspace=0.62)

    # --- Panel a: 3-axis horizontal forest plot (n = 96/axis, 288 total!) ---
    gs_a = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0], wspace=0.25)
    rep_arms = [
        ("V3_1_Dense_PureNeural", "CAR-CellGemma", C["crimson"], "D"),
        ("Matched_Dense_ResNet_NoLLM", "Matched No-LLM FiLM", C["slate"], "X"),
        ("scGPT_Official_FiLM_DenseHead", "scGPT (FiLM)", C["violet"], "^"),
        ("Geneformer_Official_FiLM_DenseHead", "Geneformer-V2 (FiLM)", C["indigo"], "s"),
        ("Coexpr_SVD_Linear", "Coexpr-SVD", C["amber"], "h"),
        ("Classical_Ridge_Residual", "Classical Ridge (512 HVG)", C["orange"], "d"),
        ("GEARS_GO_GNN", "GEARS (GO-GNN)", C["sky"], "p"),
        ("CPA_Compositional_AE", "CPA (Comp. AE)", C["gray"], "v"),
        ("V3_1_Discrete_StageC_Shrunk", "Discrete DPO", "#64748B", "o"),
        ("ZeroShot_CellGemma_BaseDec", "Base CellGemma (Zero-shot)", C["light_gray"], "o"),
    ]
    axes_spec = [
        ("Axis1_UnseenPerturbations", "Axis 1: Unseen pert. (n = 96)", (-0.03, 0.49)),
        ("Axis2_UnseenPatients_Internal", "Axis 2: Unseen pts (n = 96)", (0.04, 0.78)),
        ("Axis3_UnseenExternal_LOCO", "Axis 3: 11 blind hosp. (n = 96)", (0.06, 0.72)),
    ]
    y_idx = np.arange(len(rep_arms))[::-1]

    for ai, (ax_key, ax_title, xlim) in enumerate(axes_spec):
        ax = fig.add_subplot(gs_a[ai])
        sub = sum_df[sum_df["axis"] == ax_key].set_index("arm")
        ref_lin = float(sub.loc["Coexpr_SVD_Linear", "deg512_bio_spearman_mean"])
        ax.axvline(ref_lin, color=C["amber"], linestyle=":", linewidth=0.95, alpha=0.85, zorder=1)
        ax.axvline(0.0, color="#CBD5E1", linestyle="-", linewidth=0.6, zorder=0)

        for row_i, (arm_k, lbl, col, mk) in enumerate(rep_arms):
            yp = y_idx[row_i]
            r = sub.loc[arm_k]
            m = float(r["deg512_bio_spearman_mean"])
            lo = float(r["deg512_bio_spearman_ci95_low"])
            hi = float(r["deg512_bio_spearman_ci95_high"])
            is_ours = (arm_k == "V3_1_Dense_PureNeural")
            if is_ours:
                ax.axhspan(yp - 0.42, yp + 0.42, color=col, alpha=0.08, zorder=0)
            ax.plot([lo, hi], [yp, yp], color=col, linewidth=1.65 if is_ours else 1.05, zorder=3)
            ax.scatter([m], [yp], color=col, marker=mk, s=36 if is_ours else 22,
                       edgecolor="white", linewidth=0.5, zorder=4)
            ax.text(hi + 0.012, yp, f"{m:.3f}", va="center", ha="left",
                    fontsize=6.2, fontweight="bold" if is_ours else "normal",
                    color=col if is_ours else C["sub_ink"])

        ax.set_xlim(xlim)
        ax.set_ylim(-0.6, len(rep_arms) - 0.4)
        ax.set_yticks(y_idx)
        if ai == 0:
            ax.set_yticklabels([x[1] for x in rep_arms], fontsize=6.7)
            ax.get_yticklabels()[0].set_fontweight("bold")
            ax.get_yticklabels()[0].set_color(C["crimson"])
            panel_label(ax, "a", dx=-0.74, dy=1.14)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Top-512 DEG Spearman ρ (95% CI)")

        p_svd = float(sub.loc["Coexpr_SVD_Linear", "wilcoxon_p_V3_PureNeural_vs_arm"])
        p_gf = float(sub.loc["Geneformer_Official_FiLM_DenseHead", "wilcoxon_p_V3_PureNeural_vs_arm"])
        ax.set_title(ax_title, pad=14, fontsize=7.5)
        ax.text(0.5, 1.015, f"vs Coexpr-SVD {format_p(p_svd)} | GF-V2 {format_p(p_gf)}",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=4.95, color=C["sub_ink"])
        despine(ax, grid="x")

    # --- Panel b: Pairwise Diagonal Win-Rate Scatters on Axis 1 (n = 96) ---
    gs_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.30)
    ax1_ex = ex_df[ex_df["axis"] == "Axis1_UnseenPerturbations"].copy()
    piv1 = ax1_ex.pivot(index="example_id", columns="arm", values="deg512_bio_spearman")
    bkt_map = ax1_ex.drop_duplicates("example_id").set_index("example_id")["task_bucket_v3"]
    bkt_colors = {"crispr_lof": C["sky"], "crispr_gof": C["emerald"], "car_construct": C["crimson"], "cytokine_drug": C["amber"]}
    bkt_labels = {"crispr_lof": "CRISPR LOF", "crispr_gof": "CRISPR GOF", "car_construct": "CAR construct", "cytokine_drug": "Cytokine/drug"}

    pairs = [
        ("Coexpr_SVD_Linear", "V3_1_Dense_PureNeural", "Coexpr-SVD ρ", "CAR-CellGemma ρ",
         "Axis 1: CAR-CellGemma vs Coexpr-SVD (n = 96)"),
        ("Geneformer_Official_FiLM_DenseHead", "V3_1_Dense_PureNeural", "Geneformer-V2 (FiLM) ρ", "CAR-CellGemma ρ",
         "Axis 1: CAR-CellGemma vs Geneformer-V2 (FiLM) (n = 96)"),
    ]
    b_axes = []
    for pi, (x_arm, y_arm, xl, yl, ttl) in enumerate(pairs):
        ax = fig.add_subplot(gs_b[pi])
        b_axes.append(ax)
        xv = piv1[x_arm].values
        yv = piv1[y_arm].values
        lim_lo, lim_hi = -0.40, 0.88
        ax.fill_between([lim_lo, lim_hi], [lim_lo, lim_hi], [lim_hi, lim_hi], color="#ECFDF5", alpha=0.45, zorder=0)
        ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color="#64748B", linestyle="--", linewidth=0.9, zorder=1)
        for bk in ["crispr_lof", "crispr_gof", "car_construct", "cytokine_drug"]:
            m = (bkt_map.loc[piv1.index].values == bk)
            if m.sum() == 0:
                continue
            ax.scatter(xv[m], yv[m], s=20, alpha=0.84, color=bkt_colors[bk], edgecolor="white", linewidth=0.35,
                       label=f"{bkt_labels[bk]} ({int(m.sum())})", zorder=3)
        wins = int(np.sum(yv > xv))
        n_tot = len(yv)
        _, pval = stats.wilcoxon(yv, xv)
        ax.text(0.035, 0.96, f"CAR-CellGemma wins: {wins}/{n_tot} ({100*wins/n_tot:.1f}%)\n{format_p(pval)}",
                transform=ax.transAxes, ha="left", va="top", fontsize=6.2, fontweight="bold", color="#065F46",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#A7F3D0", alpha=0.94))
        ax.set_xlim(lim_lo, lim_hi)
        ax.set_ylim(lim_lo, lim_hi)
        ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
        ax.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(ttl, pad=18, fontsize=7.3)
        despine(ax, grid="both")
        if pi == 0:
            panel_label(ax, "b", dx=-0.19, dy=1.22)
    # Place modality legend centered above both Panel b subplots (zero marker occlusion)
    handles_b, labels_b = b_axes[0].get_legend_handles_labels()
    b_axes[0].legend(handles_b, labels_b, loc="lower center", bbox_to_anchor=(1.15, 1.005),
                     frameon=False, fontsize=6.2, ncol=4, columnspacing=0.95, handletextpad=0.25)

    # --- Panel c: Empirical 49 -> 102 Cohort Scaling Law across Shared & Full-Corpus Endpoints ---
    gs_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2], wspace=0.60, width_ratios=[1.08, 1.0])

    ax_c = fig.add_subplot(gs_c[0])
    scale_lbls = [
        "Day-35 Blind PFS\n(top GBDT, n = 21)",
        "Pooled Clin. Resp.\n(14 → 22c, best head)",
        "Shared 8-Hosp. Blind\nResp. (MIL, n = 163)",
        "Shared 6-Hosp. Blind\nShifts (ρ, n = 48)",
        "Disjoint Val. Split\n(49c vs 102c, ρ)",
    ]
    v30_vals = [0.778, 0.603, 0.638, 0.494, 0.393]
    v31_vals = [0.812, 0.688, 0.658, 0.544, 0.449]
    yc = np.arange(len(scale_lbls))
    for i in range(len(scale_lbls)):
        ax_c.plot([v30_vals[i], v31_vals[i]], [yc[i], yc[i]], color="#FCA5A5", lw=2.5, zorder=1)
        diff = v31_vals[i] - v30_vals[i]
        ax_c.text(v31_vals[i] + 0.022, yc[i], f"{v31_vals[i]:.3f} (+{diff:.3f})", va="center", ha="left",
                  fontsize=6.1, fontweight="bold", color=C["crimson"])
    ax_c.scatter(v30_vals, yc, color=C["slate"], marker="o", s=30, label="49-cohort subset", zorder=3)
    ax_c.scatter(v31_vals, yc, color=C["crimson"], marker="D", s=34, label="102-cohort atlas", zorder=4)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(scale_lbls, fontsize=6.1)
    ax_c.set_xlim(0.34, 1.08)
    ax_c.set_ylim(-0.55, 4.55)
    ax_c.set_xlabel("Evaluation score (ρ / AUROC / C-index)")
    ax_c.set_title("Corpus-size scaling (49 → 102 cohorts)", pad=22, fontsize=7.7)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), frameon=False, fontsize=6.0, ncol=2,
                columnspacing=0.8, handletextpad=0.25)
    despine(ax_c, grid="x")
    panel_label(ax_c, "c", dx=-0.46, dy=1.28)

    # --- Panel d: Whole-Transcriptome (20,273-gene) Δ log(1+x) Spearman rho across all 3 Axes ---
    ax_d = fig.add_subplot(gs_c[1])
    lfc_arms = [
        ("V3_1_Dense_PureNeural", "CAR-CellGemma", C["crimson"]),
        ("Matched_Dense_ResNet_NoLLM", "No-LLM FiLM", C["slate"]),
        ("scGPT_Official_FiLM_DenseHead", "scGPT (FiLM)", C["violet"]),
        ("Geneformer_Official_FiLM_DenseHead", "GF-V2 (FiLM)", C["indigo"]),
        ("Coexpr_SVD_Linear", "Coexpr-SVD", C["amber"]),
        ("Classical_Ridge_Residual", "Ridge", C["orange"]),
    ]
    ax_keys_3 = ["Axis1_UnseenPerturbations", "Axis2_UnseenPatients_Internal", "Axis3_UnseenExternal_LOCO"]
    ax_short_3 = ["Axis 1\nPerturb.", "Axis 2\nPatients", "Axis 3\n11 Hosp."]
    x3 = np.arange(3)
    bw = 0.125
    for idx_a, (ak, lbl, col) in enumerate(lfc_arms):
        vals_3 = [float(sum_df[(sum_df["axis"] == axk) & (sum_df["arm"] == ak)]["genome_lfc_bio_spearman_mean"].iloc[0])
                  for axk in ax_keys_3]
        offs = (idx_a - 2.5) * bw
        bars = ax_d.bar(x3 + offs, vals_3, width=bw * 0.92, color=col, alpha=0.92 if idx_a == 0 else 0.78, label=lbl)
        if idx_a == 0:
            for rect, v in zip(bars, vals_3):
                ax_d.text(rect.get_x() + rect.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom",
                          fontsize=5.6, fontweight="bold", color=C["crimson"])
    ax_d.text(0.92, 0.365, "vs No-LLM\nP = 9.4×10⁻⁷", ha="center", va="bottom", fontsize=5.3, color=C["crimson"], fontweight="bold")
    ax_d.text(2.04, 0.338, "vs No-LLM\nP = 1.4×10⁻⁴", ha="center", va="bottom", fontsize=5.3, color=C["crimson"], fontweight="bold")
    ax_d.set_xticks(x3)
    ax_d.set_xticklabels(ax_short_3, fontsize=6.6)
    ax_d.set_ylim(0, 0.46)
    ax_d.set_ylabel("Transcriptome Δ log(1+x) ρ")
    ax_d.set_title("LLM lifts transcriptome Δ log(1+x) fidelity", pad=22, fontsize=7.3)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.48, 1.005), frameon=False, fontsize=5.5, ncol=3,
                columnspacing=0.45, handlelength=0.9, handletextpad=0.22)
    despine(ax_d, grid="y")
    panel_label(ax_d, "d", dx=-0.34, dy=1.28)

    save_fig(fig, "Fig2_MultiAxis_Perturbation_Benchmark")


# ==============================================================================
# FIGURE 3: v3.1 Gene-Level Fidelity, Top-20 DEGs & 11/11 Blind External Hospitals
# ==============================================================================
def make_fig3() -> None:
    print("[Fig 3] v3.1 gene-level showcase & 11/11 blind hospitals...", flush=True)
    npz = np.load(DATA_DIR / "fig3_gene_level_cases_v31.npz", allow_pickle=True)
    genes = npz["genes"].astype(str)
    top20_df = pd.read_csv(DATA_DIR / "fig3_top20_degs_v31.csv")
    coh_df = pd.read_csv(DATA_DIR / "fig3_per_cohort_summary_v31.csv")
    hm_df = pd.read_csv(DATA_DIR / "fig3_hallmark_breakdown_v31.csv")

    fig = plt.figure(figsize=(W_FULL, 202.0 * MM))
    gs = GridSpec(3, 1, figure=fig, height_ratios=[1.05, 0.98, 1.28], hspace=0.62)

    gs_top = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0], wspace=0.28)
    explicit_labels = {
        "Axis1_CARMac_CD247": {
            "xlim": (-2.35, 1.88), "ylim": (-2.25, 1.18),
            "genes": {
                "KRT81": (-1.35, -2.02),
                "G0S2": (-0.98, -1.66),
                "FOLH1": (-1.92, -0.78),
                "CXCL6": (-1.52, -0.30),
                "MMP7": (1.42, 0.94),
                "SPP1": (1.28, -0.10),
                "CCL4": (0.88, -0.48),
            },
        },
        "Axis1_KI_ATF1": {
            "xlim": (-1.85, 2.28), "ylim": (-1.50, 0.96),
            "genes": {
                "CCL4": (1.82, 0.72),
                "CCL1": (1.25, 0.78),
                "GNLY": (1.76, -0.18),
                "CSF2": (0.88, -0.28),
                "CTSW": (1.35, 0.08),
                "BNIP3": (-1.22, -0.22),
                "LDHA": (-0.68, -0.72),
            },
        },
        "Axis3_BlindAML_CLEAR5": {
            "xlim": (-2.45, 3.72), "ylim": (-2.15, 2.52),
            "genes": {
                "TXNIP": (2.58, 2.36),
                "CCL5": (3.28, 1.86),
                "GZMH": (2.14, 1.98),
                "NKG7": (3.26, 1.26),
                "PRF1": (3.18, 0.66),
                "KLRD1": (0.36, 0.72),
                "CD8A": (1.98, 0.14),
                "RRM2": (-0.98, -1.86),
                "MKI67": (-1.72, -0.66),
            },
        },
    }
    cases = [
        ("Axis1_CARMac_CD247", "a", "Unseen CAR construct:\n" + r"$\mathbfit{CD247}$ (GSE289201)", C["crimson"]),
        ("Axis1_KI_ATF1", "b", "Unseen CAR-T knock-in:\n" + r"$\mathbfit{ATF1}$ (GSE232822)", C["emerald"]),
        ("Axis3_BlindAML_CLEAR5", "c", "Blind CD371 AML trial:\nPatient CLEAR5 (GSE294601)", C["teal"]),
    ]
    for ci, (tag, let, ttl, col) in enumerate(cases):
        ax = fig.add_subplot(gs_top[ci])
        idx512 = npz[f"{tag}__top512_idx"]
        g512 = genes[idx512]
        xt = npz[f"{tag}__lfc_true_512"]
        yp = npz[f"{tag}__lfc_pred_512"]
        rt = npz[f"{tag}__r_true_512"]
        rp = npz[f"{tag}__r_pred_512"]
        r_lfc = float(stats.pearsonr(xt, yp).statistic)
        rho_res = float(stats.spearmanr(rt, rp).statistic)
        t20_dir = float(np.mean(np.sign(rt[:20]) == np.sign(rp[:20])))

        ax.axhline(0, color="#CBD5E1", lw=0.6, zorder=0)
        ax.axvline(0, color="#CBD5E1", lw=0.6, zorder=0)
        ax.scatter(xt[20:], yp[20:], s=8, alpha=0.38, color="#94A3B8", linewidths=0, zorder=2)
        ax.scatter(xt[:20], yp[:20], s=18, alpha=0.90, color=col, edgecolor="white", linewidth=0.35, zorder=4)

        m_fit, b_fit = np.polyfit(xt, yp, 1)
        xline = np.linspace(np.percentile(xt, 1), np.percentile(xt, 99), 50)
        ax.plot(xline, m_fit * xline + b_fit, color=col, lw=1.1, linestyle="--", alpha=0.85, zorder=3)

        spec = explicit_labels[tag]
        ax.set_xlim(*spec["xlim"])
        ax.set_ylim(*spec["ylim"])
        gmap = {g: i for i, g in enumerate(g512)}
        for gname, (tx, ty) in spec["genes"].items():
            if gname not in gmap:
                continue
            gi = gmap[gname]
            ax.annotate(gname, xy=(float(xt[gi]), float(yp[gi])), xytext=(tx, ty),
                        fontsize=5.6, fontstyle="italic", fontweight="bold", color=C["ink"],
                        ha="center", va="center",
                        arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.45, shrinkA=1, shrinkB=2))

        ax.text(0.04, 0.96, f"Residual ρ = {rho_res:.3f}\nΔ log(1+x) r = {r_lfc:.3f}\nTop-20 dir = {100*t20_dir:.0f}%",
                transform=ax.transAxes, ha="left", va="top", fontsize=5.8, fontweight="bold", color=C["ink"],
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C["grid"], alpha=0.93))
        ax.set_xlabel("Observed Δ log(1+x) (top-512 DEGs)")
        ax.set_ylabel("Predicted Δ log(1+x)" if ci == 0 else "")
        ax.set_title(ttl, pad=5, fontsize=7.4)
        despine(ax, grid="both")
        panel_label(ax, let, dx=-0.20 if ci == 0 else -0.15, dy=1.14)

    # --- Middle row (d): Top-20 DEGs Predicted vs Observed vs Ridge (Blind AML CLEAR5) ---
    ax_d = fig.add_subplot(gs[1])
    sub20 = top20_df[top20_df["tag"] == "Axis3_BlindAML_CLEAR5"].copy().sort_values("r_true", ascending=False).reset_index(drop=True)
    xg = np.arange(len(sub20))
    w = 0.26
    ax_d.axhline(0, color="#334155", lw=0.75)
    ax_d.bar(xg - w, sub20["r_true"], width=w, color="#1E293B", alpha=0.90, label="Observed ground truth")
    ax_d.bar(xg, sub20["r_pred"], width=w, color=C["crimson"], alpha=0.90, label="CAR-CellGemma (top-20 dir: 100%, ρ = 0.869)")
    ax_d.bar(xg + w, sub20["r_ridge"], width=w, color="#94A3B8", alpha=0.80, label="Classical Ridge (top-20 dir: 85%, ρ = 0.629)")
    ax_d.set_xticks(xg)
    ax_d.set_xticklabels(sub20["gene"], rotation=40, ha="right", fontsize=6.6, fontstyle="italic")
    ax_d.set_ylim(-2.25, 3.15)
    ax_d.set_ylabel("Residual expression shift")
    ax_d.set_title("Top-20 DEGs in blind CD371 AML CAR-T (GSE294601): whole-transcriptome recovery",
                   pad=18, fontsize=7.4)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), frameon=False, fontsize=6.0, ncol=3,
                columnspacing=0.95, handletextpad=0.35)
    despine(ax_d, grid="y")
    panel_label(ax_d, "d", dx=-0.06, dy=1.28)

    # --- Bottom row (e, f): 11/11 Blind Hospitals Dumbbell + 6-Module Heatmap ---
    gs_bot = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2], wspace=0.46, width_ratios=[1.20, 1.02])

    ax_e = fig.add_subplot(gs_bot[0])
    c3 = coh_df[coh_df["axis"] == "Axis3_UnseenExternal_LOCO"].copy()
    hosp_labels = {
        "GSE253352": "GPC3 HCC (GSE253352)",
        "GSE246490": "CD19 DLBCL (GSE246490)",
        "GSE235760": "CD19 B-ALL (GSE235760)",
        "GSE197268": "CD19 DLBCL (GSE197268)",
        "GSE304878": "BCMA/CD19 SLE (GSE304878)",
        "GSE223071": "GD2 NB (GSE223071)",
        "GSE261235": "IL-13Rα2 CNS (GSE261235)",
        "GSE294601": "CD371 AML (GSE294601)",
        "GSE324824": "CD19 MS (GSE324824)",
        "GSE290722": "CD19 ZUMA-1 (GSE290722)",
        "GSE210079": "BCMA MM (GSE210079)",
    }
    piv_c = c3.pivot(index="cohort_id", columns="arm", values="deg512_bio_spearman")
    order_c = piv_c["V3_1_Dense_PureNeural"].sort_values(ascending=True).index.tolist()
    yc = np.arange(len(order_c))
    for i, cid in enumerate(order_c):
        zs = float(piv_c.loc[cid, "ZeroShot_CellGemma_BaseDec"])
        rg = float(piv_c.loc[cid, "Classical_Ridge_Residual"])
        v31 = float(piv_c.loc[cid, "V3_1_Dense_PureNeural"])
        ax_e.plot([min(zs, rg), v31], [i, i], color="#CBD5E1", lw=1.6, zorder=1)
        ax_e.plot([rg, v31], [i, i], color="#FCA5A5", lw=2.2, zorder=2)
        ax_e.text(v31 + 0.016, i, f"{v31:.3f}", va="center", ha="left", fontsize=6.0, fontweight="bold", color=C["crimson"])
    ax_e.scatter([piv_c.loc[c, "ZeroShot_CellGemma_BaseDec"] for c in order_c], yc, color=C["gray"], s=20, label="Base CellGemma", zorder=3)
    ax_e.scatter([piv_c.loc[c, "Classical_Ridge_Residual"] for c in order_c], yc, color=C["orange"], marker="d", s=24, label="Ridge", zorder=4)
    ax_e.scatter([piv_c.loc[c, "V3_1_Dense_PureNeural"] for c in order_c], yc, color=C["crimson"], marker="D", s=28, label="CAR-CellGemma (11/11 > Ridge)", zorder=5)
    ax_e.set_yticks(yc)
    ax_e.set_yticklabels([hosp_labels.get(c, c) for c in order_c], fontsize=6.1)
    ax_e.set_xlim(0.05, 0.90)
    ax_e.set_xlabel("Top-512 DEG Spearman ρ (0% training exposure)")
    ax_e.set_title("Transfer across 11 blind clinical centers", pad=18, fontsize=7.6)
    ax_e.legend(loc="lower center", bbox_to_anchor=(0.45, 1.01), frameon=False, fontsize=5.35, ncol=3,
                columnspacing=0.45, handletextpad=0.20)
    despine(ax_e, grid="x")
    panel_label(ax_e, "e", dx=-0.46, dy=1.20)

    ax_f = fig.add_subplot(gs_bot[1])
    mods = ["cytotoxicity", "exhaustion", "stem_memory", "proliferation", "car_targets", "myeloma_bcma_axis"]
    mod_lbl = ["Cytotoxicity", "Exhaustion", "Stem/Memory", "Proliferation", "CAR Targets", "BCMA Axis"]
    col_specs = [
        ("Axis1_UnseenPerturbations", "ZeroShot_CellGemma_BaseDec", "Base CellGemma"),
        ("Axis1_UnseenPerturbations", "V3_1_Dense_PureNeural", "CAR-CellGemma"),
        ("Axis2_UnseenPatients_Internal", "ZeroShot_CellGemma_BaseDec", "Base CellGemma"),
        ("Axis2_UnseenPatients_Internal", "V3_1_Dense_PureNeural", "CAR-CellGemma"),
        ("Axis3_UnseenExternal_LOCO", "ZeroShot_CellGemma_BaseDec", "Base CellGemma"),
        ("Axis3_UnseenExternal_LOCO", "V3_1_Dense_PureNeural", "CAR-CellGemma"),
    ]
    mat = np.zeros((len(mods), len(col_specs)))
    for j, (axk, armk, _) in enumerate(col_specs):
        s = hm_df[(hm_df["axis"] == axk) & (hm_df["arm"] == armk)].set_index("module")
        for i, m in enumerate(mods):
            mat[i, j] = float(s.loc[m, "sign_match"]) if m in s.index else np.nan
    im = ax_f.imshow(mat, cmap="YlGnBu", vmin=0.42, vmax=0.88, aspect="auto")
    for i in range(len(mods)):
        for j in range(len(col_specs)):
            v = mat[i, j]
            ax_f.text(j, i, f"{100*v:.0f}%", ha="center", va="center", fontsize=6.1,
                      fontweight="bold" if j % 2 == 1 else "normal",
                      color="white" if v > 0.70 else C["ink"])
    for sep in [1.5, 3.5]:
        ax_f.axvline(sep, color="white", lw=1.8)
    for gx, gtxt in [(0.5, "Axis 1"), (2.5, "Axis 2"), (4.5, "Axis 3")]:
        ax_f.text(gx, -0.68, gtxt, ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C["ink"])
    ax_f.set_xticks(np.arange(len(col_specs)))
    ax_f.set_xticklabels([x[2] for x in col_specs], rotation=35, ha="right", fontsize=5.7)
    ax_f.set_yticks(np.arange(len(mods)))
    ax_f.set_yticklabels(mod_lbl, fontsize=6.7)
    ax_f.set_title("6-module CAR hallmark sign match", pad=18, fontsize=7.6)
    cb = fig.colorbar(im, ax=ax_f, fraction=0.045, pad=0.03)
    cb.set_ticks([0.50, 0.60, 0.70, 0.80])
    cb.set_ticklabels(["50%", "60%", "70%", "80%"])
    cb.set_label("Sign match", fontsize=6.5)
    cb.ax.tick_params(labelsize=6.1)
    panel_label(ax_f, "f", dx=-0.34, dy=1.20)

    save_fig(fig, "Fig3_Gene_and_Pathway_Fidelity")


# ==============================================================================
# FIGURE 4: Native v3.1 In Silico CAR-T Genetic & Co-Stimulatory Screen (n = 36)
# ==============================================================================
def make_fig4() -> None:
    p = DATA_DIR / "fig4_insilico_screen_v31.csv"
    print("[Fig 4] v3.1 in silico CAR-T genetic & co-stimulatory engineering screen (n=36)...", flush=True)
    sdf = pd.read_csv(p)
    sdf["metab_prolif_raw"] = sdf["prog_raw_proliferation"] + sdf["prog_raw_oxphos_mito"] + sdf["prog_raw_glycolysis"]
    n_total = len(sdf)

    fig = plt.figure(figsize=(W_FULL, 198.0 * MM))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.44, 0.94], width_ratios=[1.14, 1.02],
                  hspace=0.46, wspace=0.46)

    cls_style = {
        "CAR-T Enhancer (GOF)": (C["emerald"], "^", 44),
        "CAR-T Enhancer (KO)": (C["crimson"], "o", 36),
        "TCR/Effector Control (KO)": (C["slate"], "s", 30),
        "CAR Co-Stimulation": (C["indigo"], "D", 42),
    }

    # --- Panel a: Stem/Memory − Exhaustion vs Cytotoxicity − Exhaustion Trade-Off Landscape (v3.1 native) ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axhline(0.0, color="#CBD5E1", lw=0.75, ls="--", zorder=0)
    ax_a.axvline(0.0, color="#CBD5E1", lw=0.75, ls="--", zorder=0)
    for cls, (col, mk, sz) in cls_style.items():
        sub = sdf[sdf["bio_class"] == cls]
        ax_a.scatter(sub["stem_minus_exh_raw"], sub["cyto_minus_exh_raw"], color=col, marker=mk, s=sz,
                     alpha=0.88, edgecolor="white", linewidth=0.5, label=f"{cls} (n={len(sub)})", zorder=3)

    ax_a.set_xlim(-0.075, 0.146)
    ax_a.set_ylim(-0.155, 0.218)
    ax_a.set_xticks([-0.05, 0.00, 0.05, 0.10])

    # Verified non-overlapping label positions with upper-right freed by moving legend above panel
    lbl_xy = {
        "DNMT3A": (0.026, 0.194),
        "PTPN2": (0.044, 0.148),
        "CD40-41BB-z": (-0.036, 0.172),
        "ZAP70": (-0.047, 0.088),
        "4-1BBz": (0.036, 0.106),
        "FOXO1": (-0.040, 0.026),
        "CD3D": (0.102, 0.114),
        "IL15": (0.064, 0.074),
        "SUV39H1": (0.014, -0.046),
        "NR4A1": (0.020, -0.092),
        "TOX": (0.116, 0.010),
        "TIGIT": (0.118, -0.034),
        "PDCD1": (0.046, -0.126),
        "CD3E": (0.114, -0.136),
    }
    bold_targets = {"DNMT3A", "PTPN2", "PDCD1", "TIGIT", "TOX", "NR4A1", "FOXO1", "CD40-41BB-z"}
    for _, row in sdf.iterrows():
        t = str(row["target"])
        if t not in lbl_xy:
            continue
        gx, gy = float(row["stem_minus_exh_raw"]), float(row["cyto_minus_exh_raw"])
        tx, ty = lbl_xy[t]
        is_bold = t in bold_targets
        tag = fmt_pert_lbl(t, str(row["mode"]), bold_gene=is_bold, include_car=False)
        ax_a.annotate(tag, xy=(gx, gy), xytext=(tx, ty), fontsize=5.6,
                      fontweight="bold" if (is_bold and row["mode"] == "CONSTRUCT") else "normal",
                      color=C["ink"], ha="center", va="center",
                      arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.45, shrinkA=1, shrinkB=2))
    ax_a.set_xlabel("Predicted Stem/Memory − Exhaustion shift")
    ax_a.set_ylabel("Predicted Cytotoxicity − Exhaustion shift")
    ax_a.set_title(r"Zero-shot $\mathbfit{in\ silico}$ CAR-T engineering landscape" + f"\n(blind clinical baseline, n = {n_total})",
                   pad=24, fontsize=7.6)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.005), frameon=False, fontsize=5.4,
                ncol=2, columnspacing=0.60, handletextpad=0.22, labelspacing=0.20)
    despine(ax_a, grid="both")
    panel_label(ax_a, "a", dx=-0.22, dy=1.18)

    # --- Panel b: Ranked Metabolic-Proliferative Fitness (Prolif + OXPHOS + Glycolysis) across 32 single-gene edits ---
    ax_b = fig.add_subplot(gs[0, 1])
    sg = sdf[sdf["mode"].isin(["LOF", "GOF"])].copy().sort_values("metab_prolif_raw", ascending=True).reset_index(drop=True)
    yb = np.arange(len(sg))
    ax_b.axvline(0.0, color="#334155", lw=0.75)
    for idx_r, (_, r) in enumerate(sg.iterrows()):
        col = cls_style[r["bio_class"]][0]
        v = float(r["metab_prolif_raw"])
        ax_b.hlines(idx_r, 0, v, color=col, lw=1.25, alpha=0.85)
        ax_b.scatter([v], [idx_r], color=col, marker=cls_style[r["bio_class"]][1], s=18, edgecolor="white", lw=0.3, zorder=4)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([fmt_pert_lbl(str(r["target"]), str(r["mode"]), bold_gene=False) for _, r in sg.iterrows()],
                         fontsize=6.3)
    ax_b.set_xlim(-0.27, 0.135)
    enh_all = sdf[sdf["bio_class"].isin(["CAR-T Enhancer (KO)", "CAR-T Enhancer (GOF)"])]["metab_prolif_raw"]
    ctl_s = sdf[sdf["bio_class"] == "TCR/Effector Control (KO)"]["metab_prolif_raw"]
    _, p_mp = stats.mannwhitneyu(enh_all, ctl_s, alternative="two-sided")
    ax_b.text(0.04, 0.96,
              f"All Enhancers (n={len(enh_all)}) vs\nTCR/Eff. Ctrls (n={len(ctl_s)}):\n{format_p(p_mp)}\n(med {fmt_signed(enh_all.median(), 3)} vs {fmt_signed(ctl_s.median(), 3)})",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=5.8, fontweight="bold", color=C["ink"],
              bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C["grid"], alpha=0.94))
    ax_b.set_xlabel("Metabolic–proliferative fitness\n(Proliferation + OXPHOS + Glycolysis)")
    ax_b.set_title(f"Bioenergetic fitness across {len(sg)} single-gene edits", pad=12, fontsize=7.6)
    despine(ax_b, grid="x")
    panel_label(ax_b, "b", dx=-0.30, dy=1.10)

    # --- Panel c: Full 8-Program Remodeling Heatmap across all 36 v3.1 perturbations ---
    ax_c = fig.add_subplot(gs[1, :])
    progs = ["stem_memory", "cytotoxicity", "exhaustion", "nk_like_dysfunction", "proliferation", "glycolysis", "oxphos_mito", "ifn_response"]
    prog_lbl = ["Stem/Memory", "Cytotoxicity", "Exhaustion", "NK-like Dysf.", "Proliferation", "Glycolysis", "OXPHOS/Mito", "IFN Response"]
    cls_rank = {"CAR-T Enhancer (GOF)": 0, "CAR-T Enhancer (KO)": 1, "TCR/Effector Control (KO)": 2, "CAR Co-Stimulation": 3}
    short_hdr = {
        "CAR-T Enhancer (GOF)": "GOF (n=6)",
        "CAR-T Enhancer (KO)": "CAR-T Enhancer KO (n=18)",
        "TCR/Effector Control (KO)": "TCR/Eff. Ctrl (n=8)",
        "CAR Co-Stimulation": "CAR (n=4)",
    }
    sdf_ord = sdf.assign(_cr=sdf["bio_class"].map(cls_rank)).sort_values(["_cr", "metab_prolif_raw"], ascending=[True, False]).reset_index(drop=True)
    raw_mat = np.vstack([sdf_ord[f"prog_raw_{pr}"].values for pr in progs])
    z_mat = (raw_mat - raw_mat.mean(axis=1, keepdims=True)) / (raw_mat.std(axis=1, keepdims=True) + 1e-9)
    vmax = min(2.4, float(np.percentile(np.abs(z_mat), 97)))
    im = ax_c.imshow(z_mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    boundaries = []
    cur = sdf_ord["bio_class"].iloc[0]
    start_i = 0
    for idx_r in range(1, len(sdf_ord) + 1):
        nxt = sdf_ord["bio_class"].iloc[idx_r] if idx_r < len(sdf_ord) else None
        if nxt != cur:
            boundaries.append((start_i, idx_r - 1, cur))
            if idx_r < len(sdf_ord):
                ax_c.axvline(idx_r - 0.5, color="white", lw=1.8)
            start_i = idx_r
            cur = nxt
    for s_i, e_i, cname in boundaries:
        ax_c.text(0.5 * (s_i + e_i), -0.78, short_hdr[cname], ha="center", va="bottom", fontsize=6.4,
                  fontweight="bold", color=cls_style[cname][0])

    x_lbls = [fmt_pert_lbl(str(r["target"]), str(r["mode"]), bold_gene=False, include_car=True) for _, r in sdf_ord.iterrows()]
    ax_c.set_xticks(np.arange(len(sdf_ord)))
    ax_c.set_xticklabels(x_lbls, rotation=48, ha="right", fontsize=5.8)
    ax_c.set_yticks(np.arange(len(progs)))
    ax_c.set_yticklabels(prog_lbl, fontsize=6.8)
    ax_c.set_title(f"Functional program remodeling across {n_total} " + r"$\mathbfit{in\ silico}$" + " perturbations (row Z-score)",
                   pad=16, fontsize=7.6)
    cb = fig.colorbar(im, ax=ax_c, fraction=0.020, pad=0.015)
    cb.set_label("Program Z-score", fontsize=6.6)
    cb.ax.tick_params(labelsize=6.2)
    panel_label(ax_c, "c", dx=-0.125, dy=1.20)

    save_fig(fig, "Fig4_InSilico_CART_Engineering_Screen")


# ==============================================================================
# FIGURE 5: v3.1 Clinical Stratification (632 pts, 4 diseases), Landmark & Interp.
# ==============================================================================
def make_fig5() -> None:
    print("[Fig 5] v3.1 clinical stratification, Landmark KM & cellular interpretability...", flush=True)
    clin_df = pd.read_csv(DATA_DIR / "external_clinical_head2head_summary.csv")
    oof_resp = pd.read_csv(DATA_DIR / "fig5_patient_oof_responder_v31.csv")
    lm_sum = pd.read_csv(DATA_DIR / "external_clinical_landmark_head2head.csv")
    lm_oof = pd.read_csv(DATA_DIR / "fig5_landmark_d35_survival_oof_v31.csv")
    mc_df = pd.read_csv(DATA_DIR / "fig5_metacell_umap_v31.csv")
    bio_df = pd.read_csv(VAL_DIR / "biomarkers/fig5_stream2_virtual_biomarkers_v31.csv")

    fig = plt.figure(figsize=(W_FULL, 210.0 * MM))
    gs = GridSpec(3, 1, figure=fig, height_ratios=[1.26, 1.02, 1.18], hspace=0.52)

    # --- Top row (a, b): Shared y-axis across 12-Hospital Blind Responder (n=262) & Blind CR (n=126) ---
    gs_r0 = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], width_ratios=[1.28, 1.0], wspace=0.32)
    gs_a = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r0[0], wspace=0.14)

    shared_models = [
        ("ThreeStream_Dual_Attention_MIL", "CAR-CellGemma 3-Stream MIL", C["crimson"], "D"),
        ("Stream1_2_Comp_VirtualDelta_LinearCox", "CAR-CellGemma S1+Δ Linear", C["crimson"], "s"),
        ("Stream1_2_3_Full_LinearCox", "CAR-CellGemma Full Linear", C["teal"], "^"),
        ("Stream1_2_Comp_VirtualDelta_GBDT", "CAR-CellGemma S1+Δ GBDT", C["teal"], "o"),
        ("ExtraTrees_Clinical87", "ExtraTrees", C["slate"], "p"),
        ("RandomForest_Clinical87", "RandomForest", C["slate"], "P"),
        ("Geneformer_Official_EmbOnly_Clinical_LOCO", "Geneformer-V2 (Emb.)", C["indigo"], "s"),
        ("scGPT_Official_EmbOnly_Clinical_LOCO", "scGPT (Bag Emb.)", C["violet"], "^"),
        ("Stream1_Composition_LinearCox", "Stream 1 Comp. Cox", C["sky"], "o"),
        ("Combined_Published_CAR_Signatures", "Published CAR Sigs.", C["amber"], "h"),
        ("Deng_Haradhvala_Exhaustion", "Exhaustion Sig.", C["gray"], "v"),
        ("Fraietta_Deng_StemMemory", "Stem-Memory Sig.", C["gray"], "o"),
        ("Jain_Locke_Myeloid_Inflam", "Myeloid Inflam. Sig.", C["light_gray"], "s"),
    ]
    car_cg_arms = {
        "ThreeStream_Dual_Attention_MIL",
        "Stream1_2_Comp_VirtualDelta_LinearCox",
        "Stream1_2_3_Full_LinearCox",
        "Stream1_2_Comp_VirtualDelta_GBDT",
    }
    ep_specs = [
        ("responder_binary", "BLIND_EXTERNAL_LOCO_OOF", "Blind Responder\n(n = 262, 12 hosp.)"),
        ("cr_binary_granular", "BLIND_EXTERNAL_LOCO_OOF", "Blind Complete Resp.\n(n = 126, 8 hosp.)"),
    ]
    yy = np.arange(len(shared_models))[::-1]
    a_axes = []
    for ei, (ep, scope, ttl) in enumerate(ep_specs):
        ax = fig.add_subplot(gs_a[ei])
        a_axes.append(ax)
        sub = clin_df[(clin_df["endpoint"] == ep) & (clin_df["scope"] == scope)].set_index("model")
        # Identify exact #1 overall among plotted arms
        avail = [mk_id for mk_id, _, _, _ in shared_models if mk_id in sub.index]
        best_overall = max(avail, key=lambda k: float(sub.loc[k, "auroc"]))
        ax.axvline(0.50, color="#94A3B8", ls=":", lw=0.85, zorder=0)
        # Uniform subtle shading for the 4 CAR-CellGemma family arms
        ax.axhspan(yy[3] - 0.44, yy[0] + 0.44, color=C["crimson"], alpha=0.06, zorder=0)
        for ri, (mk_id, lbl, col, mk) in enumerate(shared_models):
            yp = yy[ri]
            if mk_id not in sub.index:
                continue
            r = sub.loc[mk_id]
            m, lo, hi = float(r["auroc"]), float(r["auroc_ci95_low"]), float(r["auroc_ci95_high"])
            is_top = (mk_id == best_overall)
            is_cg = (mk_id in car_cg_arms)
            ax.plot([lo, hi], [yp, yp], color=col, lw=1.45 if (is_top or is_cg) else 0.95, zorder=3)
            ax.scatter([m], [yp], color=col, marker=mk, s=26 if is_top else (22 if is_cg else 17),
                       edgecolor="white", lw=0.4, zorder=4)
            txt = f"{m:.3f}★" if is_top else f"{m:.3f}"
            ax.text(hi + 0.012, yp, txt, va="center", ha="left", fontsize=5.25,
                    fontweight="bold" if is_top else "normal",
                    color=C["crimson"] if (is_top and is_cg) else (C["ink"] if is_top else C["sub_ink"]))
        ax.set_yticks(yy)
        if ei == 0:
            ax.set_yticklabels([x[1] for x in shared_models], fontsize=5.8)
            for idx_t in (0, 1, 2, 3):
                ax.get_yticklabels()[idx_t].set_fontweight("bold")
                ax.get_yticklabels()[idx_t].set_color(C["crimson"])
            panel_label(ax, "a", dx=-0.95, dy=1.18)
        else:
            ax.set_yticklabels([])
        ax.set_xlim(0.24, 0.98)
        ax.set_ylim(-0.6, len(shared_models) - 0.4)
        ax.set_xlabel("Blind LOCO AUROC", fontsize=6.8)
        ax.set_title(ttl, pad=13, fontsize=7.1)
        despine(ax, grid="x")
    a_axes[0].text(1.07, 1.015, "Shaded = CAR-CellGemma family   |   ★ = #1 overall",
                   transform=a_axes[0].transAxes, ha="center", va="bottom", fontsize=5.35, color=C["sub_ink"])

    # --- Panel b (top-right): Per-Cohort R vs NR across 4 diseases (DLBCL, B-ALL, GD2 NB, BCMA/GPRC5D MM) ---
    ax_b = fig.add_subplot(gs_r0[1])
    cohorts_show = [
        ("GSE267097", "DLBCL\n(blind, 57)"),
        ("GSE262072", "B-ALL\n(internal, 82)"),
        ("GSE223071", "GD2 NB\n(blind, 11)"),
        ("GSE217245", "MM, TCE\n(internal, 9)"),
    ]
    sub_m = oof_resp[oof_resp["model"] == "ThreeStream_Dual_Attention_MIL"].copy()
    rng = np.random.default_rng(7)
    positions = []
    for ci, (cid, clbl) in enumerate(cohorts_show):
        g = sub_m[sub_m["cohort_id"] == cid]
        nr = g[g["y_true"] == 0]["pred"].values
        rp = g[g["y_true"] == 1]["pred"].values
        auc = roc_auc_score(g["y_true"], g["pred"])
        mu, sd = float(g["pred"].mean()), float(g["pred"].std()) + 1e-9
        nr_z, rp_z = (nr - mu) / sd, (rp - mu) / sd
        p_nr, p_r = ci * 2.5, ci * 2.5 + 0.85
        positions.append((p_nr + 0.425, clbl))
        for pos, vals, col, tag_l in [(p_nr, nr_z, C["slate"], "Non-responder" if ci == 0 else None),
                                      (p_r, rp_z, C["crimson"], "Responder" if ci == 0 else None)]:
            bp = ax_b.boxplot([vals], positions=[pos], widths=0.55, patch_artist=True, showfliers=False,
                              medianprops=dict(color=C["ink"], lw=1.2),
                              whiskerprops=dict(color=col, lw=0.8), capprops=dict(color=col, lw=0.8))
            bp["boxes"][0].set_facecolor(col)
            bp["boxes"][0].set_alpha(0.22)
            bp["boxes"][0].set_edgecolor(col)
            jit = rng.normal(0, 0.08, size=len(vals))
            ax_b.scatter(np.full(len(vals), pos) + jit, vals, color=col, s=13, alpha=0.82,
                         edgecolor="white", lw=0.3, label=tag_l, zorder=4)
        ax_b.text(p_nr + 0.425, 2.56, f"AUROC\n{auc:.2f}", ha="center", va="bottom",
                  fontsize=5.6, fontweight="bold", color=C["crimson"], linespacing=1.05)
    ax_b.axhline(0, color="#CBD5E1", ls="--", lw=0.65)
    ax_b.set_xticks([p[0] for p in positions])
    ax_b.set_xticklabels([p[1] for p in positions], fontsize=6.0)
    ax_b.set_ylim(-2.5, 3.38)
    ax_b.set_ylabel("Predicted score (within-cohort Z)")
    ax_b.set_title("Multi-disease stratification (3-Stream MIL)", pad=18, fontsize=7.3)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), frameon=False, fontsize=6.0, ncol=2,
                columnspacing=0.9, handletextpad=0.25)
    despine(ax_b, grid="y")
    panel_label(ax_b, "b", dx=-0.24, dy=1.18)

    # --- Middle row (c, d): Landmark Dynamic Survival Gains (all unified Harrell C-index) + Blind Day-35 KM ---
    gs_r1 = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.08, 1.0], wspace=0.34)

    ax_c = fig.add_subplot(gs_r1[0])
    lm_cats = ["Day-21 Surv.\n(blind, n=34)", "Day-35 Surv.\n(pooled, n=69)", "Day-35 Surv.\n(blind, n=21)"]

    def _lookup(ep, sc, md, col):
        s = lm_sum[(lm_sum["endpoint"] == ep) & (lm_sum["scope"] == sc) & (lm_sum["model"] == md)]
        if s.empty:
            return np.nan
        return float(s[col].iloc[0])

    specs_lm = [
        ("landmark_early_post_survival", "BLIND_EXTERNAL_LOCO_OOF", "harrell_c_index"),
        ("landmark_d28_survival", "POOLED_ALL_LOCO_OOF", "harrell_c_index"),
        ("landmark_d28_survival", "BLIND_EXTERNAL_LOCO_OOF", "harrell_c_index"),
    ]
    pub_v = [_lookup(ep, sc, "Combined_Published_CAR_Signatures_Landmark_BasePlusObs", col) for ep, sc, col in specs_lm]
    base_v = [_lookup(ep, sc, "Landmark_Baseline_Only_GBDT", col) for ep, sc, col in specs_lm]
    obs_v = [_lookup(ep, sc, "Landmark_Baseline_Plus_ObsDelta_GBDT", col) for ep, sc, col in specs_lm]
    full_v = [_lookup(ep, sc, "Landmark_Full_Base_Virtual_ObsDelta_GBDT", col) for ep, sc, col in specs_lm]

    xl = np.arange(len(lm_cats))
    bw = 0.20
    ax_c.axhline(0.50, color="#94A3B8", ls=":", lw=0.8)
    ax_c.bar(xl - 1.5 * bw, pub_v, width=bw, color=C["gray"], alpha=0.82, label="Pub. CAR Sigs.")
    ax_c.bar(xl - 0.5 * bw, base_v, width=bw, color=C["sky"], alpha=0.85, label="Day-0 Base only")
    b3 = ax_c.bar(xl + 0.5 * bw, obs_v, width=bw, color=C["amber"], alpha=0.88, label=r"Base + $\Delta_{\mathrm{obs}}$")
    b4 = ax_c.bar(xl + 1.5 * bw, full_v, width=bw, color=C["crimson"], alpha=0.92, label=r"Full (Base+$\Delta_{\mathrm{virtual}}$+$\Delta_{\mathrm{obs}}$)")
    for bi_idx, (r3, r4) in enumerate(zip(b3, b4)):
        h3, h4 = r3.get_height(), r4.get_height()
        if np.isfinite(h3):
            ax_c.text(r3.get_x() + r3.get_width() / 2 - 0.05, h3 + 0.012, f"{h3:.3f}", ha="center", va="bottom",
                      fontsize=5.2, fontweight="bold", color=C["amber"])
        if np.isfinite(h4):
            y_off = 0.036 if abs(h4 - h3) < 0.03 else 0.012
            ax_c.text(r4.get_x() + r4.get_width() / 2 + 0.06, h4 + y_off, f"{h4:.3f}", ha="center", va="bottom",
                      fontsize=5.2, fontweight="bold", color=C["crimson"])
    ax_c.set_xticks(xl)
    ax_c.set_xticklabels(lm_cats, fontsize=6.4)
    ax_c.set_ylim(0.30, 0.96)
    ax_c.set_ylabel("Post-landmark Harrell C-index")
    ax_c.set_title("Immortal-time-guarded landmark survival", pad=22, fontsize=7.6)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.48, 1.005), frameon=False, fontsize=5.35, ncol=2,
                columnspacing=0.55, handletextpad=0.25, labelspacing=0.20)
    despine(ax_c, grid="y")
    panel_label(ax_c, "c", dx=-0.22, dy=1.24)

    # --- Panel d: Blind Day-35 Post-Landmark Kaplan–Meier (n = 21, 9 events, Harrell C = 0.812, Dis-Strat C = 0.722) ---
    ax_d = fig.add_subplot(gs_r1[1])
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
    km_sub = lm_oof[(lm_oof["model"] == "Landmark_Full_Base_Virtual_ObsDelta_GBDT") & (lm_oof["blind_external_loco"] == True)].dropna(subset=["surv_time", "surv_event", "pred"]).copy()
    km_sub["high_risk"] = km_sub.groupby("disease")["pred"].transform(lambda s: s >= s.median()).astype(int)
    low_g = km_sub[km_sub["high_risk"] == 0]
    high_g = km_sub[km_sub["high_risk"] == 1]
    lr = logrank_test(low_g["surv_time"], high_g["surv_time"], low_g["surv_event"], high_g["surv_event"])
    kmf = KaplanMeierFitter()
    kmf.fit(low_g["surv_time"], low_g["surv_event"], label=f"Low risk (n={len(low_g)}, {int(low_g['surv_event'].sum())} events)")
    kmf.plot_survival_function(ax=ax_d, color=C["teal"], lw=1.8, ci_show=True, ci_alpha=0.14,
                               show_censors=True, censor_styles={"ms": 4.2, "marker": "|", "mew": 1.15})
    kmf.fit(high_g["surv_time"], high_g["surv_event"], label=f"High risk (n={len(high_g)}, {int(high_g['surv_event'].sum())} events)")
    kmf.plot_survival_function(ax=ax_d, color=C["crimson"], lw=1.8, ci_show=True, ci_alpha=0.14,
                               show_censors=True, censor_styles={"ms": 4.2, "marker": "|", "mew": 1.15})
    ax_d.text(0.97, 0.04,
              f"Blind Day-35 Full (n = {len(km_sub)}, 9 events)\nHarrell C = 0.812 (Disease-stratified 0.722)\nLog-rank {format_p(float(lr.p_value))}",
              transform=ax_d.transAxes, ha="right", va="bottom", fontsize=5.4,
              bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C["grid"], alpha=0.95))
    ax_d.set_xlim(0, min(36, float(km_sub["surv_time"].max()) + 1))
    ax_d.set_ylim(0, 1.05)
    ax_d.set_xlabel("Post-landmark progression-free survival (months)")
    ax_d.set_ylabel("Survival probability")
    ax_d.set_title("Blind Day-35 dynamic landmark survival", pad=18, fontsize=7.6)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), frameon=False, fontsize=5.5, ncol=2,
                columnspacing=0.65, handletextpad=0.30)
    despine(ax_d, grid="y")
    panel_label(ax_d, "d", dx=-0.20, dy=1.24)

    # --- Bottom row (e, f): 20,904 Baseline T/CAR-T Metacell UMAP + 12 Stream-2 Δ_virtual Biomarkers (n = 439) ---
    gs_r2 = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2], width_ratios=[0.88, 1.08], wspace=1.08)

    ax_e = fig.add_subplot(gs_r2[0])
    mc_unlab = mc_df[mc_df["local_resp_enrichment"].isna()].copy()
    mc_plot = mc_df.dropna(subset=["local_resp_enrichment"]).copy()
    if len(mc_unlab) > 0:
        ax_e.scatter(mc_unlab["umap1"], mc_unlab["umap2"], color="#D8E0E8", s=1.8, alpha=0.52,
                     linewidths=0, rasterized=True, zorder=1, label=f"Unlabeled (n = {len(mc_unlab):,})")
    vlim = float(np.percentile(np.abs(mc_plot["local_resp_enrichment"]), 96))
    sc = ax_e.scatter(mc_plot["umap1"], mc_plot["umap2"], c=mc_plot["local_resp_enrichment"],
                      cmap="RdBu_r", vmin=-vlim, vmax=vlim, s=2.4, alpha=0.78, linewidths=0, rasterized=True, zorder=2)
    draw_umap_corner_axes(ax_e)
    if len(mc_unlab) > 0:
        leg_e = ax_e.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92,
                            edgecolor=C["grid"], fontsize=5.5, markerscale=2.6, handletextpad=0.25, borderpad=0.25)
        for lh in leg_e.legend_handles:
            lh.set_alpha(1.0)
    ax_e.set_title("T/CAR-T metacell manifold\n(20,904 metacells; 629 pts)", pad=5, fontsize=7.3)
    cb = fig.colorbar(sc, ax=ax_e, fraction=0.044, pad=0.025)
    cb.set_label("Δ Resp. rate", fontsize=6.3)
    cb.ax.tick_params(labelsize=5.9)
    panel_label(ax_e, "e", dx=-0.24, dy=1.16)

    ax_f = fig.add_subplot(gs_r2[1])
    clean_names = {
        "vdelta_tum_hm_myeloma_bcma_axis": "Δ Annotated BCMA/MM (n = 119)",
        "vdelta_t_hm_glycolysis": "Δ T glycolysis",
        "vdelta_t_hm_ifng_jak_stat": "Δ T IFN-γ / JAK–STAT",
        "vdelta_t_hm_oxphos_mitochondrial": "Δ T OXPHOS/mito",
        "vdelta_t_ifng": r"Δ T $\mathit{IFNG}$",
        "vdelta_t_gzmb": r"Δ T $\mathit{GZMB}$",
        "vdelta_t_hm_proliferation": "Δ T proliferation",
        "vdelta_t_hm_il1b_myeloid_stroma_axis": r"Δ T $\mathit{IL1B}$/myeloid axis",
        "vdelta_t_hm_stem_memory": "Δ T stem/memory",
        "vdelta_t_hm_tissue_homing_chemokine": "Δ T homing/chemokine",
        "vdelta_t_tox": r"Δ T $\mathit{TOX}$",
        "vdelta_t_tcf7": r"Δ T $\mathit{TCF7}$",
    }
    bf = bio_df[bio_df["feature"].isin(clean_names.keys())].copy()
    bf["label"] = bf["feature"].map(clean_names)
    bf = bf.sort_values("spearman_rho", ascending=True).reset_index(drop=True)
    yf = np.arange(len(bf))
    bcols = [C["emerald"] if v > 0 else C["crimson"] for v in bf["spearman_rho"]]
    ax_f.axvline(0, color="#334155", lw=0.75)
    ax_f.hlines(yf, 0, bf["spearman_rho"], color=bcols, lw=1.8, alpha=0.85)
    ax_f.scatter(bf["spearman_rho"], yf, color=bcols, s=24, edgecolor="white", lw=0.4, zorder=4)
    for yp, (_, r) in zip(yf, bf.iterrows()):
        v = float(r["spearman_rho"])
        off = 0.018 if v > 0 else -0.018
        ax_f.text(v + off, yp, fmt_signed(v, 2), va="center", ha="left" if v > 0 else "right",
                  fontsize=5.8, fontweight="bold", color=C["emerald"] if v > 0 else C["crimson"])
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels(bf["label"], fontsize=6.0)
    ax_f.set_xlim(-0.54, 0.54)
    ax_f.set_xlabel("Spearman ρ with clinical response (n = 439 / 119 tumor; P < 10⁻⁴)")
    ax_f.set_title(r"Simulated $\Delta_{\mathrm{virtual}}$ clinical response biomarkers", pad=5, fontsize=7.5)
    despine(ax_f, grid="x")
    panel_label(ax_f, "f", dx=-0.56, dy=1.16)

    save_fig(fig, "Fig5_Clinical_Stratification_and_Interpretability")


# ==============================================================================
# SUPPLEMENTARY FIGURES S1–S6 (100% Native v3.1)
# ==============================================================================
def make_supp_s1_s3() -> None:
    print("[Supp S1–S3] Generating Figs. S1, S2, S3 (v3.1)...", flush=True)

    # --- Fig S1: 102-Cohort Atlas QC Yield, Gene Coverage & Shared-KV VRAM ---
    s1_df = pd.read_csv(DATA_DIR / "Table_S1_102_Cohorts_Catalog_v31.csv")
    axis4_baseline_blind = {"GSE241783", "GSE267097", "GSE297676", "GSE274187"}
    fig = plt.figure(figsize=(W_FULL, 174.0 * MM))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.68, 0.84], hspace=0.42)
    gs_top = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], wspace=0.16)

    ax1 = fig.add_subplot(gs_top[0])
    ed1_s = s1_df.sort_values("QC_Cells", ascending=True).reset_index(drop=True)
    short_cid = lambda s: "SCP1064" if "SCP1064" in str(s) else str(s)
    y1 = np.arange(len(ed1_s))

    def _s1_role_color(row):
        raw = str(row["Raw_Split_Role"]).lower()
        cid = str(row["Cohort_ID"])
        is_clin = bool(row["Is_Clinical"])
        if "loco" in raw:
            return C["crimson"] if is_clin else C["indigo"]
        if cid in axis4_baseline_blind:
            return C["amber"]
        return C["teal"]

    rcols = [_s1_role_color(row) for _, row in ed1_s.iterrows()]
    n_clin_hold = sum(("loco" in str(r["Raw_Split_Role"]).lower()) and bool(r["Is_Clinical"]) for _, r in ed1_s.iterrows())
    n_prec_hold = sum(("loco" in str(r["Raw_Split_Role"]).lower()) and (not bool(r["Is_Clinical"])) for _, r in ed1_s.iterrows())
    n_a4_base = sum(str(r["Cohort_ID"]) in axis4_baseline_blind for _, r in ed1_s.iterrows())
    n_tr = len(ed1_s) - n_clin_hold - n_prec_hold - n_a4_base

    ax1.barh(y1, np.log10(ed1_s["QC_Cells"].clip(lower=1)), height=0.78, color=rcols, alpha=0.88)
    ax1.set_yticks(y1[::4])
    ax1.set_yticklabels([short_cid(c) for c in ed1_s["Cohort_ID"].iloc[::4]], fontsize=5.6)
    ax1.set_xlabel("log₁₀(QC-passed human cells)")
    ax1.set_title("102 cohorts: QC yield (10.36M cells)", pad=32, fontsize=7.8)
    despine(ax1, grid="x")
    panel_label(ax1, "a", dx=-0.28, dy=1.18)

    ax2 = fig.add_subplot(gs_top[1])
    ax2.barh(y1, ed1_s["Gene_Coverage_Pct"], height=0.78, color=rcols, alpha=0.82)
    med_cov = float(ed1_s["Gene_Coverage_Pct"].median())
    ax2.axvline(med_cov, color=C["ink"], ls="--", lw=0.85)
    ax2.set_yticks(y1[::4])
    ax2.set_yticklabels([])
    ax2.set_xlim(0, 105)
    ax2.set_xlabel("Measured coverage of 20,273 HGNC genes (%)")
    ax2.set_title(f"Gene coverage (median {med_cov:.1f}%)", pad=32, fontsize=7.8)
    despine(ax2, grid="x")
    panel_label(ax2, "b", dx=-0.08, dy=1.18)

    # Legend centered cleanly below titles and well clear of panel letter 'b'
    handles_s1 = [
        mpatches.Patch(color=C["teal"], label=f"Train / internal ({n_tr} cohorts)"),
        mpatches.Patch(color=C["amber"], label=f"Baseline-only Axis 4 blind ({n_a4_base} cohorts)"),
        mpatches.Patch(color=C["indigo"], label=f"Preclinical Axis 1 holdout ({n_prec_hold} cohorts)"),
        mpatches.Patch(color=C["crimson"], label=f"Clinical Axis 3/4 blind LOCO ({n_clin_hold} cohorts)"),
    ]
    ax1.legend(handles=handles_s1, loc="lower center", bbox_to_anchor=(1.08, 1.008),
               frameon=False, fontsize=5.8, ncol=2, columnspacing=1.1, handlelength=1.1, labelspacing=0.22)

    ax3 = fig.add_subplot(gs[1])
    stages = [
        "Shared-KV Preflight\n(cos = 0.999999)",
        "LoRA-SFT\n(discrete, ≤3,584 tok)",
        "Constrained DPO\n(discrete)",
        "49-Cohort FiLM\n(subset)",
        "CAR-CellGemma\nFiLM (102 cohorts)",
    ]
    vram = [18.80, 19.80, 19.82, 19.49, 21.75]
    xs = np.arange(len(stages))
    ax3.axhline(48.0, color=C["crimson"], ls="--", lw=0.95, label="Single RTX A6000 capacity (48.0 GiB)")
    ax3.bar(xs, vram, width=0.48, color=[C["sky"], C["teal"], C["indigo"], C["slate"], C["crimson"]], alpha=0.88)
    for xp, v in zip(xs, vram):
        ax3.text(xp, v + 1.0, f"{v:.2f} GiB", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax3.set_xticks(xs)
    ax3.set_xticklabels(stages, fontsize=6.2)
    ax3.set_ylim(0, 54)
    ax3.set_ylabel("Peak GPU VRAM (GiB)")
    ax3.set_title("Bit-exact Gemma 4 E4B shared-KV LoRA training (258 targets = 0.446% params; 40/42 layers grad. ckpt.)", pad=6, fontsize=7.4)
    ax3.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C["grid"], fontsize=6.2)
    despine(ax3, grid="y")
    panel_label(ax3, "c", dx=-0.09, dy=1.18)

    save_fig(fig, "FigS1_Atlas_QC_and_SharedKV_Training")

    # --- Fig S2: Complete 21-Arm Three-Axis External SOTA Head-to-Head ---
    sum_df = pd.read_csv(DATA_DIR / "external_perturbation_head2head_summary.csv")
    # Keep arms evaluated on all 3 axes (21 complete 3-axis arms; excludes 2-axis v2/v3.0 refs with NaN on Axis 2)
    counts_3 = sum_df.groupby("arm")["axis"].nunique()
    arms_3ax = counts_3[counts_3 == 3].index.tolist()
    s3 = sum_df[sum_df["arm"].isin(arms_3ax)].copy()
    macro = s3.groupby("arm")["deg512_bio_spearman_mean"].mean().sort_values(ascending=False)
    arm_ord = macro.index.tolist()
    y_all = np.arange(len(arm_ord))[::-1]

    fig = plt.figure(figsize=(W_FULL, 198.0 * MM))
    gs = GridSpec(1, 3, figure=fig, wspace=0.22)
    arm_pretty_map = {
        "V3_1_Dense_PureNeural": "CAR-CellGemma",
        "Matched_Dense_ResNet_NoLLM": "Matched No-LLM FiLM",
        "scGPT_Official_FiLM_DenseHead": "scGPT (FiLM)",
        "Geneformer_Official_FiLM_DenseHead": "Geneformer-V2 (FiLM)",
        "Coexpr_SVD_Linear": "Coexpr-SVD (Linear)",
        "scGPT_Official_LinearProbe": "scGPT (Linear Probe)",
        "Geneformer_Official_LinearProbe": "Geneformer-V2 (Linear Probe)",
        "HistGBDT_PCA128": "HistGBDT (PCA-128)",
        "kNN_Cosine_Perturb": "kNN Cosine Retrieval",
        "Classical_Ridge_Residual": "Classical Ridge (512 HVG)",
        "GEARS_GO_GNN": "GEARS (GO-GNN)",
        "CPA_Compositional_AE": "CPA (Compositional AE)",
        "V3_1_Discrete_StageC_Shrunk": "Discrete DPO (Shrunk)",
        "V3_1_Discrete_StageC_Raw": "Discrete DPO (Raw)",
        "StageA_ZeroShot_CAR_Decoder": "Zero-Shot CAR-Calibrated Dec.",
        "ZeroShot_CellGemma_BaseDec": "Base CellGemma (Zero-shot)",
        "V3_1_Discrete_StageB_Shrunk": "Discrete SFT (Shrunk)",
        "V3_1_Discrete_StageB_Raw": "Discrete SFT (Raw)",
        "No_Change_Ctrl_Baseline": "Identity (No Change)",
        "scGen_CondVAE": "scGen (Cond. VAE)",
        "Mean_Shift_Baseline": "Domain Mean Shift",
    }

    s2_axes = []
    for ai, (ax_k, ttl) in enumerate([
        ("Axis1_UnseenPerturbations", "Axis 1: Unseen pert. (n = 96)"),
        ("Axis2_UnseenPatients_Internal", "Axis 2: Unseen pts (n = 96)"),
        ("Axis3_UnseenExternal_LOCO", "Axis 3: 11 blind hosp. (n = 96)"),
    ]):
        ax = fig.add_subplot(gs[ai])
        s2_axes.append(ax)
        sub = s3[s3["axis"] == ax_k].set_index("arm")
        ax.axvline(0.0, color="#CBD5E1", lw=0.7)
        for ri, ak in enumerate(arm_ord):
            yp = y_all[ri]
            if ak not in sub.index:
                continue
            r = sub.loc[ak]
            m, lo, hi = float(r["deg512_bio_spearman_mean"]), float(r["deg512_bio_spearman_ci95_low"]), float(r["deg512_bio_spearman_ci95_high"])
            is_ours = (ak == "V3_1_Dense_PureNeural")
            col = C["crimson"] if is_ours else (C["amber"] if "Coexpr" in ak else (C["indigo"] if "Geneformer" in ak else (C["violet"] if "scGPT" in ak else (C["slate"] if "NoLLM" in ak else C["gray"]))))
            ax.plot([lo, hi], [yp, yp], color=col, lw=1.4 if is_ours else 0.9)
            ax.scatter([m], [yp], color=col, s=24 if is_ours else 14, zorder=4)
        ax.set_yticks(y_all)
        if ai == 0:
            ax.set_yticklabels([arm_pretty_map.get(a, a) for a in arm_ord], fontsize=6.0)
            ax.get_yticklabels()[0].set_fontweight("bold")
            ax.get_yticklabels()[0].set_color(C["crimson"])
            panel_label(ax, "a", dx=-0.98, dy=1.042)
        else:
            ax.set_yticklabels([])
            panel_label(ax, ["a", "b", "c"][ai], dx=-0.14, dy=1.042)
        ax.set_xlabel("Top-512 DEG Spearman ρ")
        ax.set_title(ttl, pad=8, fontsize=7.0)
        despine(ax, grid="x")

    s2_leg_handles = [
        Line2D([0], [0], marker="o", ls="-", color=C["crimson"], ms=4.5, lw=1.3, label="CAR-CellGemma"),
        Line2D([0], [0], marker="o", ls="-", color=C["slate"], ms=4.0, lw=1.0, label="Matched No-LLM FiLM"),
        Line2D([0], [0], marker="o", ls="-", color=C["violet"], ms=4.0, lw=1.0, label="scGPT"),
        Line2D([0], [0], marker="o", ls="-", color=C["indigo"], ms=4.0, lw=1.0, label="Geneformer-V2"),
        Line2D([0], [0], marker="o", ls="-", color=C["amber"], ms=4.0, lw=1.0, label="Coexpr-SVD"),
        Line2D([0], [0], marker="o", ls="-", color=C["gray"], ms=4.0, lw=1.0, label="Other baselines"),
    ]
    s2_axes[1].legend(handles=s2_leg_handles, loc="lower center", bbox_to_anchor=(0.35, 1.058),
                      frameon=False, fontsize=5.8, ncol=6, columnspacing=0.85, handletextpad=0.30, handlelength=1.1)

    save_fig(fig, "FigS2_Full_21Arm_Head2Head_Benchmark")

    # --- Fig S3: Training Dynamics (1,000 steps), 5-Bucket Val Gains, DPO & Latency Pareto ---
    ed2 = pd.read_csv(V31_SD / "ED_Fig2_V3_Dense_Training_Dynamics_source_data.csv")
    v31_tr = ed2[ed2["arch"] == "v3_1_pristine_pure"].copy()
    v30_tr = ed2[ed2["arch"] == "v3_0_pure"].copy()

    fig = plt.figure(figsize=(W_FULL, 140.0 * MM))
    gs = GridSpec(2, 2, figure=fig, hspace=0.50, wspace=0.54)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(v30_tr["step"], v30_tr["val_deg512_bio_spearman"], "--o", ms=3.5, color=C["slate"], lw=1.3, label="49-cohort subset (0.393)")
    ax1.plot(v31_tr["step"], v31_tr["val_deg512_bio_spearman"], "-D", ms=4.0, color=C["crimson"], lw=1.7, label="102-cohort atlas (0.449)")
    ax1.set_xlabel("Optimizer steps (disjoint validation)")
    ax1.set_ylabel("Validation Top-512 DEG ρ")
    ax1.set_title("Validation convergence (49 vs 102 cohorts)", pad=6, fontsize=7.5)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=C["grid"], fontsize=6.0)
    despine(ax1, grid="both")
    panel_label(ax1, "a", dx=-0.24, dy=1.14)

    # Panel b: 5-Bucket Validation Breakdown at Step 1000 (v3.1 n=1,500)
    ax2 = fig.add_subplot(gs[0, 1])
    bkts_5 = ["Clinical CAR-T", "CAR Construct", "CRISPR GOF", "Cytokine/Drug", "CRISPR LOF"]
    vals_5 = [0.5822, 0.5419, 0.5124, 0.3882, 0.3217]
    yb5 = np.arange(len(bkts_5))[::-1]
    b5_cols = [C["crimson"], C["teal"], C["emerald"], C["amber"], C["sky"]]
    ax2.barh(yb5, vals_5, height=0.58, color=b5_cols, alpha=0.88)
    for yp, v in zip(yb5, vals_5):
        ax2.text(v + 0.012, yp, f"{v:.3f}", va="center", ha="left", fontsize=6.4, fontweight="bold", color=C["ink"])
    ax2.set_yticks(yb5)
    ax2.set_yticklabels(bkts_5, fontsize=6.6)
    ax2.set_xlim(0, 0.70)
    ax2.set_xlabel("Validation Top-512 DEG Spearman ρ (n = 1,500)")
    ax2.set_title("Modality validation fidelity (overall 0.449)", pad=6, fontsize=7.5)
    despine(ax2, grid="x")
    panel_label(ax2, "b", dx=-0.30, dy=1.14)

    # Panel c: v3.1 Discrete Stage B vs Constrained DPO Stage C across 3 Axes
    ax3 = fig.add_subplot(gs[1, 0])
    axes_3 = ["Axis 1\nPerturb.", "Axis 2\nPatients", "Axis 3\n11 Hosp."]
    zs_v = [0.0216, 0.1376, 0.2145]
    sb_v = [0.0541, 0.1080, 0.1516]
    sc_v = [0.0721, 0.1576, 0.1981]
    xa = np.arange(3)
    w = 0.24
    ax3.bar(xa - w, zs_v, width=w, color=C["gray"], alpha=0.80, label="Base CellGemma")
    ax3.bar(xa, sb_v, width=w, color=C["sky"], alpha=0.85, label="Discrete LoRA-SFT")
    b_dpo = ax3.bar(xa + w, sc_v, width=w, color=C["indigo"], alpha=0.90, label="Constrained DPO")
    for rect, v in zip(b_dpo, sc_v):
        ax3.text(rect.get_x() + rect.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom",
                 fontsize=5.8, fontweight="bold", color=C["indigo"])
    ax3.set_xticks(xa)
    ax3.set_xticklabels(axes_3, fontsize=6.7)
    ax3.set_ylim(0, 0.285)
    ax3.set_ylabel("Discrete autoregressive DEG ρ")
    ax3.set_title("Constrained DPO improves over LoRA-SFT (3/3 axes)", pad=6, fontsize=6.8)
    ax3.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C["grid"], fontsize=5.8)
    despine(ax3, grid="y")
    panel_label(ax3, "c", dx=-0.28, dy=1.16)

    # Panel d: v3.1 Accuracy-Latency Pareto from native v3.1 external head-to-head
    ax4 = fig.add_subplot(gs[1, 1])
    pareto_arms = [
        ("V3_1_Dense_PureNeural", "CAR-CellGemma", C["crimson"], "D", (120, 0.522), "right"),
        ("Matched_Dense_ResNet_NoLLM", "No-LLM FiLM", C["slate"], "X", (22, 0.486), "right"),
        ("scGPT_Official_FiLM_DenseHead", "scGPT (FiLM)", C["violet"], "^", (3.6, 0.456), "right"),
        ("Geneformer_Official_FiLM_DenseHead", "Geneformer-V2 (FiLM)", C["indigo"], "s", (240, 0.422), "left"),
        ("Coexpr_SVD_Linear", "Coexpr-SVD", C["amber"], "h", (1.2, 0.376), "left"),
        ("Classical_Ridge_Residual", "Ridge", C["orange"], "d", (1.8, 0.315), "left"),
        ("GEARS_GO_GNN", "GEARS", C["sky"], "p", (320, 0.240), "left"),
        ("V3_1_Discrete_StageC_Shrunk", "Discrete DPO", "#64748B", "s", (3600, 0.175), "right"),
        ("ZeroShot_CellGemma_BaseDec", "Base CellGemma", C["gray"], "o", (2200, 0.095), "right"),
    ]
    for ak, lbl, col, mk, (tx, ty), ha in pareto_arms:
        sub = s3[s3["arm"] == ak]
        lat = float(sub["latency_ms_mean"].mean())
        rho = float(sub["deg512_bio_spearman_mean"].mean())
        is_ours = (ak == "V3_1_Dense_PureNeural")
        ax4.scatter(lat, rho, s=50 if is_ours else 26, color=col, marker=mk,
                    edgecolor="white", lw=0.5, zorder=5 if is_ours else 3)
        ax4.annotate(lbl, xy=(lat, rho), xytext=(tx, ty),
                     fontsize=5.6, fontweight="bold" if is_ours else "normal",
                     ha=ha, va="center", color=C["crimson"] if is_ours else C["ink"],
                     arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.45, shrinkA=1, shrinkB=2))
    ax4.set_xscale("log")
    ax4.set_xlim(0.25, 65000)
    ax4.set_ylim(0.06, 0.56)
    ax4.set_xlabel("Inference latency per perturbation (ms, log scale)")
    ax4.set_ylabel("3-axis macro Spearman ρ (n = 288)")
    ax4.set_title("Accuracy–latency Pareto (19–27× faster than discrete)", pad=6, fontsize=6.7)
    despine(ax4, grid="both")
    panel_label(ax4, "d", dx=-0.30, dy=1.16)

    save_fig(fig, "FigS3_Discrete_FSM_Shrinkage_and_Dynamics")


def make_supp_s4_polished() -> None:
    """Regenerate Fig S4 directly from frozen data_v31 CSV with DejaVu Sans & italicized gene symbols."""
    print("[Supp S4] Polishing Fig. S4 (transition diagnostics, italic gene symbols)...", flush=True)
    src_file = DATA_DIR / "external_perturbation_per_example.csv"
    assert hashlib.sha256(src_file.read_bytes()).hexdigest() == "cc3f7af94047c90a46337720275e0ffad07b8e4340a673e1cf65f83e5c3fa50a"
    models = {"CAR-CellGemma": "V3_1_Dense_PureNeural", "Without language": "Matched_Dense_ResNet_NoLLM", "Coexpr-SVD": "Coexpr_SVD_Linear"}
    arms = list(models)
    keys_map = {v: k for k, v in models.items()}
    metrics = {"Top-512 residual correlation": "deg512_bio_spearman", "Transcriptome-wide correlation": "genome_lfc_bio_spearman", "Top-20 sign agreement": "top20_bio_dir"}
    m_cols = list(metrics.values())
    seed, nboot = 20261214, 10_000
    A, N, B, C_grp, P = "Held-out perturbations", "Globally unseen subset", "Held-out patients", "External cohorts", "All transitions"
    axis_map = {"Axis1_UnseenPerturbations": A, "Axis2_UnseenPatients_Internal": B, "Axis3_UnseenExternal_LOCO": C_grp}
    groups = [A, N, B, C_grp]
    with src_file.open(encoding="utf-8-sig", newline="") as stream:
        obs = {m: {} for m in models}
        for row in csv.DictReader(stream):
            if row["arm"] in keys_map:
                m = keys_map[row["arm"]]
                obs[m][(row["axis"], row["cohort_id"], row["example_id"])] = row
    F = arms[0]
    master = obs[F]

    def score(k, m=F, met=m_cols[0]):
        return float(obs[m][k][met])

    def unseen(k):
        return master[k]["novel_perturbation_globally"] == "True"

    def panel(g):
        sel = [k for k in master if g == P or axis_map[k[0]] == g or (g == N and axis_map[k[0]] == A and unseen(k))]
        return sorted(sel, key=lambda k: (score(k), k))

    def by_cohort(ks):
        d = defaultdict(list)
        for k in ks:
            d[k[1]].append(k)
        return {k: d[k] for k in sorted(d)}

    def rank_cases(ks):
        return [(lab, i + 1, ks[i]) for lab, i in [("Lowest", 0), ("Lower central", (len(ks) - 1) // 2), ("Highest", len(ks) - 1)]]

    stats_d = {}
    for g in [P] + groups:
        ks = panel(g)
        d = by_cohort(ks)
        for met in m_cols:
            cg = {m: np.array([np.mean([score(k, m, met) for k in cks]) for cks in d.values()]) for m in arms}
            for cmp_m in arms[1:]:
                dif = cg[F] - cg[cmp_m]
                boot = np.random.default_rng(seed).choice(dif, (nboot, len(dif)), replace=True).mean(axis=1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                stats_d[g, met, cmp_m] = [dif.mean(), lo, hi, int((dif > 0).sum()), len(dif)]

    INK, MUTED, GRID, RUST, TEAL, SLATE, LIGHT = "#19283E", "#40516A", "#DCE4EC", "#B63428", "#007794", "#3F5068", "#F2F7F9"
    with plt.rc_context({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 7.5,
        "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": MUTED,
        "xtick.color": MUTED, "ytick.color": INK, "xtick.labelsize": 7.0, "ytick.labelsize": 7.4,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.left": False, "axes.spines.right": False,
        "xtick.major.size": 2.6, "xtick.major.width": 0.5, "ytick.major.size": 0,
        "axes.unicode_minus": True, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    }):
        W, H = 180.0, 174.0
        fig = plt.figure(figsize=(W / 25.4, H / 25.4), facecolor="white")

        def at(x, y, w, h):
            return fig.add_axes((x / W, 1 - (y + h) / H, w / W, h / H))

        def txt(x, y, s, fs=7.5, w="normal", c=INK, ha="left", **kw):
            return fig.text(x / W, 1 - y / H, s, ha=ha, va="center", fontsize=fs, color=c, fontweight=w, **kw)

        def ttl_hdr(y, let, head):
            txt(1.5, y, let, 11, "bold")
            txt(9, y, head, 8.8, "bold")

        def frame(ax, xlim, xticks, show_labels=True):
            ax.set_xlim(*xlim)
            ax.set_ylim(-0.5, 3.5)
            ax.set_yticks([3, 2, 1, 0])
            ax.set_yticklabels(groups if show_labels else [""] * 4)
            ax.tick_params(axis="y", pad=5)
            ax.set_xticks(xticks)
            ax.axvspan(xlim[0], xlim[1], ymin=0.50, ymax=0.75, color=LIGHT, zorder=-5, linewidth=0)
            for yv in [0.5, 1.5, 2.5]:
                ax.axhline(yv, color=GRID, lw=0.42, zorder=-3)
            for xv in xticks:
                if abs(xv) > 1e-8:
                    ax.axvline(xv, color=GRID, lw=0.38, ls=(0, (2, 2)), zorder=-3)
            ax.axvline(0, color="#8695A8", lw=0.73, zorder=-2)
            if show_labels:
                ax.get_yticklabels()[1].set_color(TEAL)

        def leg_row(y, labels, cols, shapes, filled):
            hs = [Line2D([0], [0], marker=mk, ls="none", ms=4, markerfacecolor=c if f else "white", mew=0.85, mec=c)
                  for mk, c, f in zip(shapes, cols, filled)]
            fig.legend(hs, labels, loc="center right", bbox_to_anchor=(0.992, 1 - y / H), frameon=False,
                       fontsize=7.0, ncol=len(labels), columnspacing=1, handletextpad=0.35, handlelength=0.95, borderpad=0)

        def swarm(x, ax, d):
            width, height = (fig.get_size_inches() * 72) * [ax.get_position().width, ax.get_position().height]
            xmm = (x - min(x)) * width / np.ptp(ax.get_xlim())
            yy_s = []
            for j, v in enumerate(xmm):
                poss = [0.0]
                prev = [i for i in range(j) if abs(v - xmm[i]) < d]
                for i in prev:
                    h = np.sqrt(max(0.0, d * d - (v - xmm[i]) ** 2))
                    poss.extend([yy_s[i] + h, yy_s[i] - h])
                yy_s.append(next(t for t in sorted(poss, key=abs) if all((v - xmm[i]) ** 2 + (t - yy_s[i]) ** 2 >= d * d - 1e-7 for i in prev)))
            out = (np.array(yy_s) - (max(yy_s) + min(yy_s)) / 2) * 4 / height
            if np.max(np.abs(out)) > 0.415:
                return swarm(x, ax, d * 0.96)
            return out, d

        ttl_hdr(4.7, "a", "Residual correlations for individual transitions")
        txt(146.4, 9.2, "Median", 7.2, "bold", ha="center")
        txt(167.1, 9.2, "ρ < 0", 7.2, "bold", ha="center")
        ax = at(38, 11.5, 97.7, 32.4)
        frame(ax, (-0.32, 1.01), [-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1])
        for j, g in enumerate(groups):
            x = np.array([score(k) for k in panel(g)])
            dy, d = swarm(x, ax, 2.9)
            for mask, co in [(x >= 0, TEAL), (x < 0, RUST)]:
                ax.scatter(x[mask], 3 - j + dy[mask], color=co, s=(d * 0.90) ** 2, lw=0, zorder=2)
            yv = 11.5 + (j + 0.5) * 8.1
            txt(146.4, yv, f"{np.median(x):.3f}", 7.5, ha="center")
            txt(167.1, yv, f"{(x < 0).sum()} / {len(x)}", 7.5, ha="center")
        ax.set_xlabel("Top-512 residual Spearman ρ", fontsize=7.6, labelpad=2)

        lefts = [38, 86.5, 135]
        width = 42.2
        ttl_hdr(58.6, "b", "Examples by rank")
        leg_row(58.6, arms, [RUST, SLATE, TEAL], ["D", "o", "s"], [1, 0, 0])
        case_names = [
            [r"$\mathit{PTPN2}$ KO", r"$\mathit{YBX1}$ KO", r"$\mathit{CD247}$ CAR"],
            [r"$\mathit{BRD4}$ KO", r"$\mathit{TCF7L1}$ GOF", "MCT knock-in"],
            ["MM, day 28", "MM, late", "B-ALL, CD19"],
            ["AML, early", "SLE, day 28", "GPC3, early"],
        ]
        for i, head in enumerate(["Lowest", "Lower middle", "Highest"]):
            bx = at(lefts[i], 68.1, width, 33.5)
            frame(bx, (-0.405, 1.04), [-0.4, 0, 0.5, 1], show_labels=(i == 0))
            bx.set_title(head, fontsize=7.5, pad=4, fontweight="bold")
            for j, g in enumerate(groups):
                k = rank_cases(panel(g))[i][2]
                vals = [score(k, mdl) for mdl in arms]
                for model, v, co, mk, off in zip(arms, vals, [RUST, SLATE, TEAL], ["D", "o", "s"], [0.235, 0, -0.235]):
                    bx.plot(v, 3 - j + off, marker=mk, color=co, mfc=co if model == F else "white", ms=3.4, markeredgewidth=0.82, zorder=3)
                side = max(vals) < 0.40
                bx.text(1.01 if side else -0.363, 3 - j, case_names[j][i], fontsize=6.4,
                        ha="right" if side else "left", va="center", color=MUTED,
                        bbox=dict(boxstyle="square,pad=.06", facecolor=LIGHT if j == 1 else "white", edgecolor="none"))
        txt(107, 109.7, "Top-512 residual Spearman ρ", 7.6, ha="center")

        ttl_hdr(117.1, "c", "Mean difference across cohorts")
        leg_row(117.1, ["Versus model without language", "Versus Coexpr-SVD"], [SLATE, TEAL], ["o", "s"], [1, 1])
        for i, head in enumerate(["Top-512 residuals", "Transcriptome-wide changes", "Top-20 sign agreement"]):
            cx = at(lefts[i], 127.8, width, 34.7)
            xl = [(-0.055, 0.158), (-0.055, 0.158), (-11.0, 7.0)][i]
            ticks = [-0.05, 0, 0.05, 0.10, 0.15] if i < 2 else [-10, -5, 0, 5]
            frame(cx, xl, ticks, show_labels=(i == 0))
            cx.set_title(head, fontsize=7.4, pad=4, fontweight="bold")
            for j, g in enumerate(groups):
                for model, col, mk, off in zip(arms[1:], [SLATE, TEAL], ["o", "s"], [0.18, -0.18]):
                    mu, lo, hi, won, n_c = stats_d[g, m_cols[i], model]
                    unit = 100 if i == 2 else 1
                    cx.errorbar(mu * unit, 3 - j + off, xerr=[[unit * (mu - lo)], [unit * (hi - mu)]], fmt=mk,
                                elinewidth=1, ecolor=col, mec=col, mfc=col, ms=3.3, mew=0.7, capsize=2.0, zorder=3)
            cx.set_xlabel("Difference in Spearman ρ" if i < 2 else "Difference (percentage points)", labelpad=2, fontsize=7.3)
            if i < 2:
                cx.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, pos: "0" if x == 0 else f"{x:.2f}".replace("-", "−")))
        fig.savefig(FIG_DIR / "FigS4_Transition_Diagnostics.pdf")
        fig.savefig(FIG_DIR / "FigS4_Transition_Diagnostics.png", dpi=350)
        plt.close(fig)
        print("  Saved FigS4_Transition_Diagnostics.pdf / .png", flush=True)


def make_supp_s5_polished() -> None:
    """Regenerate Fig S5 read-only from frozen NBT_validation_20261214/products CSVs with polished enhancer labels."""
    print("[Supp S5] Polishing Fig. S5 (multi-product replication, enhancer terminology & tight S5b range)...", flush=True)
    prod_dir = VAL_DIR / "products"
    mods = ["stem_memory", "cytotoxicity", "exhaustion", "nk_like_dysfunction", "proliferation", "glycolysis", "oxphos_mito", "ifn_response"]

    def _read(path):
        with open(path) as f:
            return list(csv.DictReader(f))

    def _score(rows):
        raw = np.array([[float(r[k]) for k in mods] for r in rows])
        return np.column_stack([raw[:32, 4:7].sum(1), raw[:32, 7], raw[:32, 0] - raw[:32, 2]])

    def _diff(z):
        return np.median(z[:24], axis=0) - np.median(z[24:], axis=0)

    ref = _score(_read(prod_dir / "reference_scores.csv"))
    refdiff = _diff(ref)
    p_files = sorted(prod_dir.glob("profile_*.csv"))
    assert len(p_files) == 12
    co, cl_rows, corr_rows = [], [], []
    for pf in p_files:
        t = _read(pf)
        co.append(t[0]["cohort"])
        z = _score(t)
        cl_rows.append(_diff(z))
        corr_rows.append([[stats.spearmanr(ref[:, j], z[:, j]).statistic, stats.spearmanr(ref[:24, j], z[:24, j]).statistic] for j in range(3)])
    cl = np.array(cl_rows)
    corr = np.array(corr_rows)

    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 7.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.65, "axes.edgecolor": "#546472", "text.color": "#182e41",
        "ytick.major.size": 0, "xtick.major.size": 2.7, "axes.unicode_minus": True, "pdf.fonttype": 42, "ps.fonttype": 42,
    }):
        fig = plt.figure(figsize=(180.0 / 25.4, 138.0 / 25.4), facecolor="white")
        titles = ["Metabolic–proliferative", "Interferon response", "Memory − exhaustion"]
        cc = ["#126C87", "#B65328", "#614E89"]
        ys = 11 - np.arange(12)
        for i, label in enumerate(["Enhancer and control score differences", "Agreement with the original ranking"]):
            fig.text(0.024, 0.953 - i * 0.48, "ab"[i], weight="bold", size=11)
            fig.text(0.063, 0.953 - i * 0.48, label, weight="bold", size=9.2)
            for j in range(3):
                a = fig.add_axes([0.202 + j * 0.27, 0.617 - i * 0.478, 0.227, 0.256])
                a.set_title(titles[j], fontsize=7.6, pad=6, weight="bold")
                a.set_ylim(-0.8, 11.8)
                a.set_yticks([10, 7, 4, 1], labels=[co[ii] for ii in (0, 3, 6, 9)] if j == 0 else [""] * 4)
                for u in [2.5, 5.5, 8.5]:
                    a.axhline(u, color="#d3dde4", lw=0.55)
                a.axvline(0, color="#8c9aa8", lw=0.8, ls=":")
                if i == 0:
                    h = max(abs(np.r_[cl[:, j], refdiff[j]])) * 1.22
                    a.set_xlim(-h, h)
                    a.axvline(refdiff[j], color="#263849", lw=1.0, ls=(0, (4, 2)))
                    a.hlines(ys, 0, cl[:, j], color=cc[j], lw=0.9)
                    a.scatter(cl[:, j], ys, s=20, edgecolor="white", lw=0.4, color=cc[j], zorder=4)
                    a.set_xlabel("Median diff. (enhancer − control)", fontsize=6.8)
                else:
                    a.set_xlim(-0.08, 1.02)
                    a.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
                    a.hlines(ys, corr[:, j, 0], corr[:, j, 1], color="#95a5b2", lw=0.9)
                    a.scatter(corr[:, j, 0], ys, s=20, color=cc[j], edgecolor="white", lw=0.35, zorder=3)
                    a.scatter(corr[:, j, 1], ys, s=18, marker="s", edgecolor="#263849", lw=0.85, facecolor="white", zorder=2)
                    a.set_xlabel("Spearman correlation", fontsize=7.1)
        fig.text(0.202, 0.510, "Each row is one product. The dashed line marks the original screen.", fontsize=7.4)
        fig.text(0.202, 0.024, "Filled circles, all 32 edits. Open squares, the 24 CAR-T enhancer edits only.", fontsize=7.4)
        fig.savefig(FIG_DIR / "FigS5_MultiProduct_Screen_Replication.pdf")
        fig.savefig(FIG_DIR / "FigS5_MultiProduct_Screen_Replication.png", dpi=350)
        plt.close(fig)
        print("  Saved FigS5_MultiProduct_Screen_Replication.pdf / .png", flush=True)


def make_supp_s6() -> None:
    print("[Supp S6] Generating Fig. S6 (calibration & per-cohort LOCO)...", flush=True)
    oof_base = pd.read_csv(DATA_DIR / "fig5_patient_oof_responder_v31.csv")
    per_coh = pd.read_csv(DATA_DIR / "fig5_per_cohort_loco_v31.csv")

    fig = plt.figure(figsize=(W_FULL, 142.0 * MM))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.20], wspace=0.58)

    ax1 = fig.add_subplot(gs[0])
    ax1.plot([0.15, 0.95], [0.15, 0.95], ls="--", color="#94A3B8", lw=0.9, label="Ideal calibration (slope = 1.0)")
    for md, lbl, col, mk in [
        ("Stream1_2_3_Full_LinearCox", "Full LinearCox (slope = 0.971)", C["teal"], "o"),
        ("ThreeStream_Dual_Attention_MIL", "3-Stream Dual-Attention MIL", C["crimson"], "D"),
    ]:
        s = oof_base[oof_base["model"] == md].dropna(subset=["pred", "y_true"])
        if len(s) == 0:
            continue
        bins = pd.qcut(s["pred"], q=5, duplicates="drop")
        g = s.groupby(bins, observed=True).agg(mp=("pred", "mean"), my=("y_true", "mean"))
        ax1.plot(g["mp"], g["my"], f"-{mk}", color=col, lw=1.6, ms=5, label=lbl)
    ax1.set_xlim(0.20, 0.95)
    ax1.set_ylim(0.20, 0.95)
    ax1.set_xlabel("Predicted clinical response probability (OOF)")
    ax1.set_ylabel("Observed clinical response fraction (n = 439)")
    ax1.set_title("Cross-disease OOF calibration (22 cohorts)", pad=22, fontsize=7.7)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C["grid"], fontsize=6.0)
    despine(ax1, grid="both")
    panel_label(ax1, "a", dx=-0.18, dy=1.14)

    ax2 = fig.add_subplot(gs[1])
    pc = per_coh[(per_coh["endpoint"] == "responder_binary") & (per_coh["model"].isin(["Stream1_2_3_Full_LinearCox", "ThreeStream_Dual_Attention_MIL"]))].dropna(subset=["auroc"])
    piv_pc = pc.pivot(index="cohort_id", columns="model", values="auroc").dropna()
    n_map = pc.drop_duplicates("cohort_id").set_index("cohort_id")["n_patients"].to_dict()
    b_map = pc.drop_duplicates("cohort_id").set_index("cohort_id")["blind_external_loco"].to_dict()
    ord_pc = piv_pc["Stream1_2_3_Full_LinearCox"].sort_values(ascending=True).index.tolist()
    yp = np.arange(len(ord_pc))
    ax2.axvline(0.50, color="#94A3B8", ls=":", lw=0.9)
    h = 0.36
    ax2.barh(yp + h / 2, [piv_pc.loc[c, "Stream1_2_3_Full_LinearCox"] for c in ord_pc], height=h,
             color=C["teal"], alpha=0.88, label="Full LinearCox")
    ax2.barh(yp - h / 2, [piv_pc.loc[c, "ThreeStream_Dual_Attention_MIL"] for c in ord_pc], height=h,
             color=C["crimson"], alpha=0.85, label="3-Stream Dual-Attention MIL")
    ax2.set_yticks(yp)
    ax2.set_yticklabels([f"{c} (n={int(n_map[c])}{', blind' if b_map[c] else ''})" for c in ord_pc], fontsize=5.9)
    ax2.set_xlim(0.0, 1.08)
    ax2.set_xlabel("Per-cohort LOCO responder AUROC")
    ax2.set_title(f"Per-cohort discrimination across {len(ord_pc)} cohorts", pad=22, fontsize=7.6)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.015), frameon=False, fontsize=5.9, ncol=2,
               columnspacing=0.65, handletextpad=0.25)
    despine(ax2, grid="x")
    panel_label(ax2, "b", dx=-0.50, dy=1.14)

    save_fig(fig, "FigS6_Clinical_Calibration_and_PerCohort")


def main() -> None:
    setup_style()
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", help="Comma-separated: fig1,fig2,fig3,fig4,fig5,supp13,supp4,supp5,supp6 or all")
    args = ap.parse_args()
    want = set(args.only.split(",")) if args.only != "all" else {"fig1", "fig2", "fig3", "fig4", "fig5", "supp13", "supp4", "supp5", "supp6"}
    if "fig1" in want: make_fig1()
    if "fig2" in want: make_fig2()
    if "fig3" in want: make_fig3()
    if "fig4" in want: make_fig4()
    if "fig5" in want: make_fig5()
    if "supp13" in want: make_supp_s1_s3()
    if "supp4" in want: make_supp_s4_polished()
    if "supp5" in want: make_supp_s5_polished()
    if "supp6" in want: make_supp_s6()
    print("v3.1 FIGURE GENERATION COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
