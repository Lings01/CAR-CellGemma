#!/usr/bin/env python3
"""Generate polished Supplementary Figure S7 (Patient-Paired Longitudinal Validation).

Reads ONLY frozen CSVs from NBT_validation_20261214/paired/ and writes ONLY to
figures/FigS7_Patient_Paired_Longitudinal_Validation.{pdf,png}.

Fixes applied over frozen paired/figure.py:
- US English spelling in Panel e ('T-cell programs', replacing British 'programmes') + compact colorbar.
- Declarative panel titles in Panels c & d ('Within-block pairing advantage (Δ MAE)',
  'Absolute follow-up MAE across predictors').
- Accurate cohort pointers in Panel f pointing directly to GSE197268 (n = 29) and
  GSE290722 (n = 27) with zero label misplacement or overlap.
- Exact 180 mm double-column width, DejaVu Sans vector font (pdf.fonttype = 42), Unicode minus.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import os
BASE_DIR = Path(__file__).resolve().parents[2]
PAIRED_DIR = BASE_DIR / "data" / "validation" / "paired"
FIG_DIR = Path(os.environ.get("CAR_CELLGEMMA_FIG_OUT", str(BASE_DIR / "figures_out")))
FIG_DIR.mkdir(parents=True, exist_ok=True)


def read_csv(stem: str) -> list[dict[str, str]]:
    with open(PAIRED_DIR / f"{stem}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def get_row(rows: list[dict[str, str]], **kwargs: str) -> dict[str, str]:
    matched = [r for r in rows if all(r[k] == v for k, v in kwargs.items())]
    assert len(matched) == 1, f"Expected 1 row for {kwargs}, got {len(matched)}"
    return matched[0]


def arr_float(rows: list[dict[str, str]], key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in rows], dtype=float)


def main() -> None:
    print("[Supp S7] Generating fixed Fig. S7 (patient-paired longitudinal validation)...", flush=True)
    windows = ["early_post", "d28"]
    ws = ["Early", "Day 28 window"]
    colors = ["#0A7280", "#A5442D"]
    ink = "#1D3042"
    grey = "#6F808F"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.55,
        "axes.edgecolor": "#506272",
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })

    fig = plt.figure(figsize=(180.0 / 25.4, 183.0 / 25.4), facecolor="white")

    def header(x: float, y: float, let: str, text: str) -> None:
        fig.text(x, y, let, fontsize=11, weight="bold")
        fig.text(x + 0.032, y, text, fontsize=8.4, weight="bold")

    def legend_handles():
        return [Line2D([], [], color=c, lw=0, marker=m, ms=4.8, label=s)
                for c, m, s in zip(colors, ["o", "D"], ws)]

    raw = read_csv("paired_errors")
    match = read_csv("matching")
    comp = read_csv("comparators")
    incr = read_csv("incremental")

    # --- Panels a & b: Patient-matched vs mismatched MAE scatters ---
    for i, (win, col, ww) in enumerate(zip(windows, colors, ws)):
        data = [q for q in raw if q["window"] == win]
        n = len(data)
        au = get_row(match, window=win, endpoint="follow_up")
        x = arr_float(data, "mean_mismatched_mae")
        y = arr_float(data, "matched_mae")
        header(0.015 + i * 0.498, 0.969, "ab"[i], f"{ww}  ·  {n} patients in {au['cohorts']} cohorts")
        ax = fig.add_axes([0.103 + i * 0.485, 0.722, 0.355, 0.212])
        ax.plot([0, 0.80], [0, 0.80], ls=(0, (3, 2)), c=grey, lw=0.8)
        ax.fill_between([0, 0.80], [0, 0.80], [0, 0], color=col, alpha=0.045)
        ax.scatter(x, y, s=15, marker=["o", "D"][i], color=col, lw=0.42, edgecolor="white", alpha=0.88)
        ax.set(
            xlim=(0, 0.8), ylim=(0, 0.8),
            xticks=np.arange(0, 0.81, 0.2), yticks=np.arange(0, 0.81, 0.2),
            xlabel="Mean error with other patients’ forecasts",
            ylabel="Error with own forecast",
        )
        ax.text(0.035, 0.95, f"{(x > y).sum()}/{n} below diagonal",
                transform=ax.transAxes, va="top", fontsize=7.2, color=col, weight="bold")
        ax.text(0.97, 0.06, f"Holm P = {float(au['primary_holm']):.4f}",
                ha="right", transform=ax.transAxes, fontsize=7.2)

    # Shared Early / Day 28 legend centered cleanly between row 1 and row 2
    fig.legend(handles=legend_handles(), frameon=False, ncol=2, loc="upper center",
               bbox_to_anchor=(0.497, 0.668), fontsize=7.3, handletextpad=0.25, columnspacing=1.1)

    # --- Panel c: Within-block pairing advantage (Δ MAE) ---
    header(0.015, 0.618, "c", "Within-block pairing advantage (Δ MAE)")
    ax_c = fig.add_axes([0.161, 0.400, 0.303, 0.181])
    ax_c.axvline(0, c=grey, ls="--", lw=0.8)
    for j, ep in enumerate(["change", "follow_up", "baseline_only", "ridge"]):
        for i, win in enumerate(windows):
            a = get_row(match, window=win, endpoint=ep)
            yy = 3 - j + 0.15 - 0.30 * i
            ax_c.plot([float(a["lo"]), float(a["hi"])], [yy, yy], color=colors[i], lw=1.6)
            ax_c.scatter(float(a["gain"]), yy, color=colors[i], marker=["o", "D"][i],
                         s=19, edgecolor="white", lw=0.4, zorder=3)
    ax_c.set(
        ylim=(-0.48, 3.6), xlim=(-0.027, 0.07),
        yticks=[3, 2, 1, 0],
        yticklabels=["Change", "Follow-up", "Carry forward", "Ridge"],
        xticks=[-0.02, 0, 0.02, 0.04, 0.06],
        xlabel="Mismatch MAE − own MAE",
    )
    ax_c.tick_params(axis="y", length=0)

    # --- Panel d: Absolute follow-up MAE across all 5 predictors ---
    header(0.508, 0.618, "d", "Absolute follow-up MAE across predictors")
    ax_d = fig.add_axes([0.697, 0.400, 0.278, 0.181])
    for i, win in enumerate(windows):
        c_rows = [get_row(comp, window=win, set="exchangeable", comparator=q) for q in ["carry", "domain", "ridge"]]
        m_row = get_row(incr, window=win, training="leave_study_out", set="exchangeable")
        vals = [float(c_rows[0]["model_mae"]), *arr_float(c_rows, "comparator_mae"), float(m_row["augmented_mae"])]
        for j, val in enumerate(vals):
            y = 4 - j + 0.18 - i * 0.36
            ax_d.plot([0, val], [y, y], c=colors[i], lw=1.25)
            ax_d.scatter(val, y, color=colors[i], s=12, marker=["o", "D"][i], zorder=2)
            ax_d.text(val + 0.015, y, f"{val:.3f}", fontsize=6.5, va="center", color=ink)
    ax_d.set(
        ylim=(-0.55, 4.55), xlim=(0, 0.495),
        xticks=np.arange(0, 0.41, 0.1),
        xlabel="Follow-up MAE (lower is better)",
        yticks=[4, 3, 2, 1, 0],
        yticklabels=["CAR-CellGemma", "Carry forward", "Mean change", "Ridge", "Ridge + simulation"],
    )
    ax_d.tick_params(axis="y", length=0)

    # --- Panel e: Correlations with measured T-cell programs (US English + colorbar) ---
    header(0.015, 0.295, "e", "Correlations with measured T-cell programs")
    tab = read_csv("programmes")
    ax_e = fig.add_axes([0.160, 0.075, 0.368, 0.168])
    labs = ["Cytotoxicity", "Exhaustion", "Glycolysis", "OXPHOS", "Proliferation"]
    mods = ["cytotoxicity", "exhaustion", "glycolysis", "oxphos_mitochondrial", "proliferation"]
    cols = ["change_rho", "post_rho"]
    num = np.array([[float(get_row(tab, window=t, programme=m, set="exchangeable")[k])
                     for t in windows for k in cols] for m in mods])
    im = ax_e.imshow(num, vmin=0, vmax=1, cmap="GnBu", aspect="auto")
    ax_e.set(xticks=range(4), xticklabels=["Change", "Follow-up"] * 2, yticks=range(5), yticklabels=labs)
    ax_e.tick_params(length=0, pad=3)
    for i in range(5):
        for j in range(4):
            ax_e.text(j, i, f"{num[i, j]:.2f}", ha="center", va="center", fontsize=7.4,
                      color="white" if num[i, j] > 0.60 else ink)
    for j in range(2):
        ax_e.text(0.25 + 0.5 * j, 1.06, ws[j], ha="center", transform=ax_e.transAxes,
                  color=colors[j], weight="bold", fontsize=7.3)
    ax_e.axvline(1.5, c="white", lw=2.5)
    for sp in ax_e.spines.values():
        sp.set_visible(False)
    ax_e.set_xlabel("Spearman correlation across patients")

    cax = fig.add_axes([0.538, 0.075, 0.013, 0.168])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0.0, 0.5, 1.0])
    cb.set_ticklabels(["0.0", "0.5", "1.0"])
    cb.ax.tick_params(labelsize=6.4, length=2.0, pad=2)
    cb.outline.set_linewidth(0.45)

    # --- Panel f: Cohort dependence (with exact pointers to GSE197268 n=29 and GSE290722 n=27) ---
    header(0.625, 0.295, "f", "Cohort dependence")
    fig.text(0.972, 0.295, "Area ∝ cohort n", ha="right", fontsize=6.5, color=grey)
    ax_f = fig.add_axes([0.715, 0.075, 0.258, 0.168])
    ax_f.axvline(0, c=grey, ls="--", lw=0.8)
    co = read_csv("cohorts")
    for i, win in enumerate(windows):
        rows = [r for r in co if r["window"] == win and r["endpoint"] == "follow_up"]
        z = arr_float(rows, "gain")
        n_arr = arr_float(rows, "n")
        cids = [r["cohort"] for r in rows]
        yy = 1 - i
        y_pts = yy + np.linspace(-0.18, 0.18, len(z))
        ax_f.scatter(z, y_pts, s=9 + n_arr * 1.8, marker=["o", "D"][i],
                     edgecolors=colors[i], lw=0.95, facecolors="white", zorder=3)
        idx_max = int(n_arr.argmax())
        cid_max = cids[idx_max]
        n_max = int(n_arr[idx_max])
        x_pt, y_pt = float(z[idx_max]), float(y_pts[idx_max])
        if win == "early_post":
            # Point directly to the large GSE197268 (n = 29) circle at bottom of Early cluster
            ax_f.annotate(
                f"{cid_max} (n = {n_max})",
                xy=(x_pt, y_pt - 0.055),
                xytext=(0.025, 0.44),
                ha="center", va="center", fontsize=6.3, color=colors[i], weight="bold",
                arrowprops=dict(arrowstyle="-|>", color=colors[i], lw=0.75, mutation_scale=6, shrinkA=1, shrinkB=2),
            )
        else:
            # Point directly to the large GSE290722 (n = 27) diamond at center of Day 28 cluster
            ax_f.annotate(
                f"{cid_max} (n = {n_max})",
                xy=(x_pt, y_pt - 0.075),
                xytext=(0.036, -0.37),
                ha="center", va="center", fontsize=6.3, color=colors[i], weight="bold",
                arrowprops=dict(arrowstyle="-|>", color=colors[i], lw=0.75, mutation_scale=6, shrinkA=1, shrinkB=2),
            )

    ax_f.set(
        ylim=(-0.54, 1.44), xlim=(-0.042, 0.072),
        xticks=[-0.03, 0, 0.03, 0.06],
        yticks=[1, 0], yticklabels=["Early", "Day 28"],
        xlabel="Pairing gain in MAE",
    )
    ax_f.tick_params(axis="y", length=0)

    out_stem = FIG_DIR / "FigS7_Patient_Paired_Longitudinal_Validation"
    fig.savefig(f"{out_stem}.pdf")
    fig.savefig(f"{out_stem}.png", dpi=350)
    plt.close(fig)
    print(f"  Saved {out_stem.name}.pdf / .png", flush=True)


if __name__ == "__main__":
    main()
