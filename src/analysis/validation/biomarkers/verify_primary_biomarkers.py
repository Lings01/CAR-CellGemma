#!/usr/bin/env python3
"""Reproduce Fig. 5f and quantify the effect of clinical baseline selection.

Run with ./workspace/.venv/bin/python -B
Only aggregate results are written beside this script. No model is refit.
"""
import ast
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats

OUT = Path(__file__).resolve().parent
PAPER = OUT.parents[1]
ROOT = Path("./workspace/v3_1")
MIL = ROOT / "corpus/mil_v3"
KEYS = {
    "patients": MIL / "baseline_patients_v3.csv",
    "index": MIL / "baseline_bags_index_v3.jsonl",
    "samples": MIL / "baseline_branch_samples_v3.csv",
    "simulation": ROOT / "checkpoints/p2_tristream_survival_v3_1/stream2_virtual_deltas.npz",
    "feature_code": ROOT / "scripts/training_v3_1/02_train_v3_1_tristream_survival.py",
    "vocabulary": ROOT / "data/processed/gene_vocab.json",
    "figure_table": PAPER / "data_v31/fig5_stream2_virtual_biomarkers_v31.csv",
    "oof": PAPER / "data_v31/fig5_patient_oof_responder_v31.csv",
}
FIG = [
    "vdelta_tum_hm_myeloma_bcma_axis", "vdelta_t_hm_glycolysis",
    "vdelta_t_hm_ifng_jak_stat", "vdelta_t_hm_oxphos_mitochondrial",
    "vdelta_t_ifng", "vdelta_t_gzmb", "vdelta_t_hm_il1b_myeloid_stroma_axis",
    "vdelta_t_hm_stem_memory", "vdelta_t_hm_tissue_homing_chemokine",
    "vdelta_t_tox", "vdelta_t_tcf7",
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def get_definition(tree, name):
    return ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.AnnAssign)
                                 and n.target.id == name))


def build_table(a, feature_names, require_target=False):
    """Match the original two-sided tests and equal-weight population-variance standardizer."""
    rows = []
    y = a["responder_binary"].to_numpy(dtype=np.float64)
    for feat in feature_names:
        x = a[feat].to_numpy(dtype=np.float64)
        keep = np.isfinite(x) & np.isin(y, [0, 1])
        if feat.startswith("vdelta_tum_"):
            keep &= a.vdelta_has_tum.to_numpy() == 1
        elif feat.startswith("vdelta_t_"):
            keep &= a.vdelta_has_t.to_numpy() == 1
        if require_target and feat == "vdelta_tum_primary_target":
            keep &= a.target_measured.to_numpy(dtype=bool)
        # The availability indicator itself uses all labelled patients.
        if keep.sum() < 20 or np.std(x[keep]) < 1e-12:
            continue
        rr, nn = x[keep & (y == 1)], x[keep & (y == 0)]
        assert min(len(rr), len(nn)) > 2
        rho, ps = stats.spearmanr(x[keep], y[keep])
        pmw = stats.mannwhitneyu(rr, nn, alternative="two-sided").pvalue
        d = (rr.mean() - nn.mean()) / (np.sqrt((rr.var() + nn.var()) / 2) + 1e-9)
        rows.append(dict(feature=feat, n_patients=int(keep.sum()), spearman_rho=rho,
                         spearman_p=ps, mw_p=pmw, mean_R=rr.mean(), mean_NR=nn.mean(), cohen_d=d))
    return (pd.DataFrame(rows).sort_values("spearman_rho", key=np.abs, ascending=False)
            .reset_index(drop=True))


def true_coverage(primary):
    """Check that detected-expression masks and the target mapping support each feature."""
    tree = ast.parse(KEYS["feature_code"].read_text())
    targets = get_definition(tree, "CAR_TARGET_TO_GENES")
    mods = get_definition(tree, "HALLMARK_MODULES_V3")
    gi = {g.upper(): k for k, g in enumerate(json.loads(KEYS["vocabulary"].read_text())["genes"])}
    valid = []
    dominant_tumor_labels = []
    for r in primary.itertuples():
        with np.load(MIL / "bags" / (r.bag_id + ".npz"), allow_pickle=False) as f:
            mask = f["measured_mask"] & f["clean_bio_mask"]
            if r.vdelta_has_tum:
                dominant_tumor_labels.append(str(f["tumor_dominant_cell_type"].item()))
        def seen(g):
            return g in gi and bool(mask[gi[g]])
        assert all(seen(g) for g in ("GZMB", "TOX", "TCF7", "IFNG"))
        assert all(any(seen(g) for g in genes) for genes in mods.values())
        if r.vdelta_has_tum:
            assert all(seen(g) for g in ("TNFRSF17", "CD19"))
        has_target = any(seen(g) for g in targets.get(str(r.car_target).upper(), []))
        valid.append(has_target and bool(r.vdelta_has_tum))
        if r.vdelta_has_tum and not has_target:
            assert r.vdelta_tum_primary_target == 0.0
    return np.asarray(valid, dtype=bool), pd.Series(dominant_tumor_labels).value_counts().to_dict()


def counts(x):
    t = x[x.vdelta_has_tum == 1]
    return dict(n=len(x), responder=int(x.responder_binary.sum()),
                nonresponder=int((x.responder_binary == 0).sum()),
                cohorts=int(x.cohort_id.nunique()), pre=int((x.baseline_branch == "pre").sum()),
                product=int((x.baseline_branch == "infusion").sum()),
                tumor_n=len(t), tumor_responders=int(t.responder_binary.sum()),
                tumor_nonresponders=int((t.responder_binary == 0).sum()),
                tumor_cohorts=int(t.cohort_id.nunique()))


def main():
    orig = pd.read_csv(KEYS["figure_table"], float_precision="round_trip")
    patients = pd.read_csv(KEYS["patients"])
    eligible = patients[patients.responder_binary.isin([0, 1])].set_index("patient_id", verify_integrity=True)
    oof = pd.read_csv(KEYS["oof"])
    labels = oof.groupby("patient_id").y_true
    assert labels.nunique().eq(1).all() and set(labels.first().index) == set(eligible.index)
    assert labels.first().loc[eligible.index].eq(eligible.responder_binary).all()
    with np.load(KEYS["simulation"], allow_pickle=False) as z:
        names = z["feature_names"].astype(str).tolist()
        feats = pd.DataFrame(z["features"].astype(np.float64), columns=names, index=z["bag_ids"].astype(str))
    ix = pd.DataFrame([json.loads(l) for l in KEYS["index"].read_text().splitlines() if l.strip()])
    assert feats.index.is_unique and ix.bag_id.is_unique and set(feats.index) == set(ix.bag_id)
    indexed = ix.join(feats, on="bag_id", validate="one_to_one")
    sample = pd.read_csv(KEYS["samples"]).dropna(subset=["bag_id"]).set_index("bag_id", verify_integrity=True)
    samples = sample.loc[indexed.bag_id]
    assert np.array_equal(samples.patient_id.to_numpy(), indexed.patient_id.to_numpy())
    ntum = np.expm1(samples.log1p_n_tumor_cells).round().astype(int)
    assert np.array_equal(ntum.to_numpy() >= 10, indexed.vdelta_has_tum.to_numpy().astype(bool))
    labelled = indexed[indexed.responder_binary.isin([0, 1])]
    first = labelled.drop_duplicates("patient_id", keep="first").set_index("patient_id").loc[eligible.index]
    primary = indexed.set_index("bag_id", drop=False).loc[eligible.primary_bag_id].set_index("patient_id")
    assert first.index.equals(primary.index) and primary.index.equals(eligible.index)
    assert len(first) == len(primary) == 439
    assert (first.responder_binary == primary.responder_binary).all()
    assert (primary.responder_binary == eligible.responder_binary).all()
    assert (primary.cohort_id == eligible.cohort_id).all()
    assert np.all(np.expm1(sample.loc[primary.bag_id].log1p_n_t_cells).round() > 0)
    coverage, tumor_labels = true_coverage(primary)
    primary["target_measured"] = coverage
    assert (primary.vdelta_has_t == 1).all()
    switched = first.bag_id != primary.bag_id
    assert first.baseline_branch[switched].eq("infusion").all()
    assert primary.baseline_branch[switched].eq("pre").all()
    assert primary.compartment_type[switched].eq("PBMC").all()
    old = build_table(first, names)
    exact = build_table(primary, names)
    covered = build_table(primary, names, require_target=True)
    assert all(list(t.columns) == list(orig.columns) for t in (old, exact, covered))
    assert set(orig.feature) == set(old.feature) == set(exact.feature) == set(covered.feature)
    a, b = [d.set_index("feature").sort_index() for d in (orig, old)]
    error = (a-b).abs().max()
    assert np.allclose(a.values, b.values, atol=1e-16, rtol=1e-9)
    cmp = old.merge(exact, on="feature", suffixes=("_first", "_primary"), validate="one_to_one")
    cmp["delta_rho"] = cmp.spearman_rho_primary - cmp.spearman_rho_first
    cmp["sign_change"] = np.sign(cmp.spearman_rho_primary) != np.sign(cmp.spearman_rho_first)
    cmp["in_fig5f"] = cmp.feature.isin(FIG)
    cmp["mw_bh_q_primary"] = stats.false_discovery_control(cmp.mw_p_primary.to_numpy(), method="bh")
    cmp["spearman_bh_q_primary"] = stats.false_discovery_control(cmp.spearman_p_primary.to_numpy(), method="bh")
    plotted = cmp.loc[cmp.in_fig5f]
    assert len(plotted) == len(FIG)
    summary = {
        "first": counts(first), "primary": counts(primary),
        "clinical_baseline_keys_matching_oof_labels": len(eligible),
        "clinical_pre_records_using_available_product_simulation":
            int(((eligible.primary_branch == "pre") & (primary.baseline_branch == "infusion")).sum()),
        "changed_product_to_pre_pbmc": int(switched.sum()),
        "changed_by_cohort": primary[switched].groupby("cohort_id").size().to_dict(),
        "tumor_entered": int(((first.vdelta_has_tum == 0) & (primary.vdelta_has_tum == 1)).sum()),
        "tumor_left": int(((first.vdelta_has_tum == 1) & (primary.vdelta_has_tum == 0)).sum()),
        "tumor_retained": int(((first.vdelta_has_tum == 1) & (primary.vdelta_has_tum == 1)).sum()),
        "tumor_source_types": primary[primary.vdelta_has_tum == 1].compartment_type.value_counts().to_dict(),
        "tumor_dominant_cell_labels": tumor_labels,
        "tumor_primary_target_mapped": int(primary.target_measured.sum()),
        "n_bags": len(ix), "labelled_bags": len(labelled),
        "missing_label_minus_one_bags": int(ix.responder_binary.eq(-1).sum()),
        "n_original_features_matched": len(old), "max_abs_error_first_vs_original": error.to_dict(),
        "all_features_sign_changes": int(cmp.sign_change.sum()),
        "panel_sign_changes": int(plotted.sign_change.sum()),
        "panel_max_abs_rho_change": float(plotted.delta_rho.abs().max()),
        "panel_max_mw_p": float(plotted.mw_p_primary.max()),
        "panel_max_mw_bh_q_over_32": float(plotted.mw_bh_q_primary.max()),
        "panel_max_spearman_p": float(plotted.spearman_p_primary.max()),
        "source_sha256": {name:sha(path) for name,path in KEYS.items()},
        "versions": dict(python=platform.python_version(),numpy=np.__version__,
                         pandas=pd.__version__,scipy=scipy.__version__),
    }
    sensitivity = []
    for label, subgroup in [("all eligible",primary), ("pre-infusion blood or marrow",primary[primary.baseline_branch=="pre"]),
                            ("infusion product",primary[primary.baseline_branch=="infusion"]),
                            ("multiple myeloma",primary[primary.disease=="MM"])]:
        tumor = subgroup[subgroup.vdelta_has_tum == 1]
        res = build_table(tumor, ["vdelta_tum_hm_myeloma_bcma_axis"])
        if len(res):
            sensitivity.append(dict(scope=label, n_cohorts=tumor.cohort_id.nunique(),
                                    n_responders=int(tumor.responder_binary.sum()), **res.iloc[0].to_dict()))
    pd.DataFrame(sensitivity).to_csv(OUT / "tumor_module_descriptive_sensitivity.csv", index=False)
    # Use the same columns as the existing table, retaining exact clinical predictor inputs.
    exact.to_csv(OUT / "fig5_stream2_virtual_biomarkers_v31.csv", index=False)
    covered.to_csv(OUT / "primary_measured_target_only.csv", index=False)
    old.to_csv(OUT / "first_record_reproduction.csv", index=False)
    cmp.sort_values("delta_rho",key=np.abs,ascending=False).to_csv(OUT / "first_vs_primary.csv", index=False)
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k != "source_sha256"}, indent=2))
    print(plotted[["feature","n_patients_primary","spearman_rho_first","spearman_rho_primary",
                   "mean_R_primary","mean_NR_primary","mw_p_primary","mw_bh_q_primary"]].to_string(index=False))


if __name__ == "__main__":
    main()

