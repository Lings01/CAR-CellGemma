#!/usr/bin/env python3
"""CAR-CellGemma v3.1 Step 02: Multi-Worker CPU-Only 102-Cohort Harmonizer.

Strict Rule 0 Guard:
  - Enforces CUDA_VISIBLE_DEVICES="" (100% CPU-only; never competes with running v3.0 GPU jobs).
  - Refuses to write inside ./workspace/{data/processed,corpus,checkpoints,
    eval/v1_benchmark}, /v2/, or /v3/.
  - Symlinks all 49 verified v2 .h5ad files read-only into --output-dir (49 + 53 new WTA = 102 WTA).
  - Quarantines GSE314616 (477-gene BD Rhapsody targeted panel) with an explicit manifest receipt.
  - Emits v3_1_harmonization_manifest.json and v3_1_clinical_patient_id_dump.json.
"""

from __future__ import annotations

import os

# Strictly CPU-only before importing numeric/ML stacks
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import gc
import hashlib
import json
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anndata as ad
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v3_1_cohort_loaders import discover_and_load_v3_1_cohort
from v3_1_cohort_specs import (
    SCHEMA_VERSION_V3_1,
    V3_1_CLINICAL_METADATA_OVERRIDES,
    V3_1_LOCO_GROUP_MAP,
    V3_1_QUARANTINED_COHORTS,
)
from v3_1_forensics import HGNC_ALIASES, align_and_standardize_v3_1

FORBIDDEN_WRITE_ROOTS: tuple[Path, ...] = (
    Path("./workspace/data/processed"),
    Path("./workspace/corpus"),
    Path("./workspace/checkpoints"),
    Path("./workspace/eval/v1_benchmark"),
    Path("./workspace/v2"),
    Path("./workspace/v3"),
)


def assert_rule0_safe_output_dir(output_dir: Path, v2_processed_dir: Path | None = None) -> None:
    """Hard-blocks any write path targeting immutable v1, v2, or actively running v3.0 directories."""
    out_res = output_dir.resolve()
    for bad in FORBIDDEN_WRITE_ROOTS:
        bad_res = bad.resolve() if bad.exists() else bad
        if out_res == bad_res or out_res.is_relative_to(bad_res):
            raise RuntimeError(f"RULE 0 VIOLATION: refusing to write inside protected path {bad} (got {output_dir})")
    if v2_processed_dir is not None:
        v2_res = v2_processed_dir.resolve()
        if out_res == v2_res or out_res.is_relative_to(v2_res):
            raise RuntimeError(f"RULE 0 VIOLATION: --output-dir ({output_dir}) overlaps --v2-processed-dir ({v2_processed_dir})")


def load_gene_vocab_and_aliases(
    gene_vocab_json: Path,
    output_dir: Path,
    hgnc_map_tsv: Path | None = None,
) -> tuple[list[str], str, dict[str, str]]:
    """Loads canonical 20,273-gene vocab read-only and copies it into --output-dir/gene_vocab.json."""
    if not gene_vocab_json.is_file():
        raise FileNotFoundError(f"Canonical gene_vocab.json not found: {gene_vocab_json}")
    payload = json.loads(gene_vocab_json.read_text(encoding="utf-8"))
    genes = [str(g).upper() for g in payload["genes"]]
    sha = hashlib.sha256("\n".join(genes).encode("utf-8")).hexdigest()
    if payload.get("sha256") and str(payload["sha256"]) != sha:
        raise ValueError(f"gene_vocab.json sha256 mismatch: header={payload['sha256']} vs computed={sha}")

    alias_map = dict(HGNC_ALIASES)
    eff_hgnc = hgnc_map_tsv
    if eff_hgnc is None:
        for cand in (gene_vocab_json.parent / "hgnc_ensembl_map.tsv", Path("./workspace/data/processed/hgnc_ensembl_map.tsv")):
            if cand.is_file():
                eff_hgnc = cand
                break
    if eff_hgnc and eff_hgnc.is_file():
        df = pd.read_csv(eff_hgnc, sep="\t", dtype=str).fillna("")
        cols_low = {c.lower(): c for c in df.columns}
        sym_col = next((cols_low[k] for k in ("symbol", "hgnc_symbol", "approved_symbol", "gene_symbol") if k in cols_low), None)
        if sym_col:
            for alt_k in ("ensembl_gene_id", "ensembl_id", "ensg", "prev_symbol", "alias_symbol", "synonyms"):
                if alt_k in cols_low:
                    for sym, alts in zip(df[sym_col], df[cols_low[alt_k]]):
                        su = sym.strip().upper()
                        if not su:
                            continue
                        for a in re.split(r"[|,;\s]+", alts):
                            au = a.strip().upper().split(".", 1)[0] if a.strip().upper().startswith("ENSG") else a.strip().upper()
                            if au and au != su and au not in alias_map:
                                alias_map[au] = su

    dst_vocab = output_dir / "gene_vocab.json"
    if dst_vocab.resolve() != gene_vocab_json.resolve():
        tmp = dst_vocab.with_suffix(f".json.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, dst_vocab)
    return genes, sha, alias_map


def load_v3_1_catalogs(catalog_paths: list[Path], output_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Loads v3.1 clinical & perturbation catalog metadata across canonical search dirs; fails loudly if missing."""
    idx: dict[str, dict[str, Any]] = {}
    resolved_paths: list[Path] = []
    if catalog_paths:
        for cp in catalog_paths:
            if not cp.is_file():
                raise FileNotFoundError(f"Explicit --catalogs file not found: {cp}")
            resolved_paths.append(cp)
    else:
        search_dirs: list[Path] = [
            SCRIPT_DIR.parent / "v3_catalogs",
            SCRIPT_DIR / "v3_catalogs",
        ]
        if output_dir is not None:
            search_dirs.extend([output_dir.parent / "catalogs", output_dir.parent.parent / "catalogs"])
        search_dirs.append(Path("./workspace/v3/data/catalogs"))
        for fname in ("catalog_v3_new_clinical.json", "catalog_v3_new_perturb.json"):
            hit = next((d / fname for d in search_dirs if (d / fname).is_file()), None)
            if hit is not None:
                resolved_paths.append(hit)
    if not resolved_paths:
        raise FileNotFoundError(
            "No v3.1 clinical/perturbation catalog JSONs found. Pass --catalogs or stage "
            "catalog_v3_new_{clinical,perturb}.json in <output_dir>/../catalogs."
        )
    for cp in resolved_paths:
        raw = json.loads(cp.read_text(encoding="utf-8"))
        kind = "clinical" if "clinical" in cp.name.lower() else "perturb"
        items = raw.get("open_datasets", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        for it in items:
            if not isinstance(it, dict):
                continue
            cid = str(it.get("cohort_id") or it.get("accession") or "").strip()
            if not cid:
                continue
            rec = dict(it)
            rec["_catalog_kind"] = kind
            if cid in V3_1_CLINICAL_METADATA_OVERRIDES:
                rec.update(V3_1_CLINICAL_METADATA_OVERRIDES[cid])
            if cid in V3_1_LOCO_GROUP_MAP:
                rec["loco_group"] = V3_1_LOCO_GROUP_MAP[cid]
            idx[cid] = rec
    if not idx:
        raise ValueError(f"Loaded zero cohort entries from catalogs: {[str(p) for p in resolved_paths]}")
    return idx


def symlink_v2_verified_cohorts(
    v2_processed_dir: Path,
    output_dir: Path,
    vocab_genes: list[str],
    vocab_sha: str,
) -> list[dict[str, Any]]:
    """Creates read-only symlinks in --output-dir for all verified v2 .h5ad files (Rule 0: NEVER modifies v2!)."""
    receipts: list[dict[str, Any]] = []
    if not v2_processed_dir.is_dir():
        print(f"[v3.1] Warning: v2 processed dir missing ({v2_processed_dir}); skipping v2 symlinks.", file=sys.stderr)
        return receipts

    for src in sorted(v2_processed_dir.glob("*.h5ad")):
        cid = src.stem
        real_src = src.resolve()
        if not real_src.is_file():
            continue
        bk = ad.read_h5ad(real_src, backed="r")
        try:
            if list(bk.var_names) != vocab_genes:
                raise ValueError(f"v2 cohort {cid} var_names do not match canonical gene_vocab.json!")
            n_obs, n_vars = int(bk.n_obs), int(bk.n_vars)
            n_meas = int(bk.var["measured_in_cohort"].sum()) if "measured_in_cohort" in bk.var.columns else n_vars
            n_pats = int(bk.obs["patient_id"].nunique()) if "patient_id" in bk.obs.columns else 0
            sp_role = str(bk.obs["split_role"].iloc[0]) if "split_role" in bk.obs.columns and n_obs > 0 else "train"
        finally:
            bk.file.close()

        dst = output_dir / f"{cid}.h5ad"
        if dst.is_symlink():
            if dst.resolve() != real_src:
                dst.unlink()
                os.symlink(real_src, dst)
        elif not dst.exists():
            os.symlink(real_src, dst)

        receipts.append({
            "cohort_id": cid,
            "reused_from_v2_symlink": True,
            "v2_source_path": str(real_src),
            "h5ad_path": str(dst),
            "n_cells_after_qc": n_obs,
            "n_genes_vocab": n_vars,
            "n_genes_measured": n_meas,
            "n_patients": n_pats,
            "split_role": sp_role,
            "gene_vocab_sha256": vocab_sha,
        })
    print(f"[v3.1] Symlinked {len(receipts)} verified v2 .h5ad cohorts read-only into {output_dir}")
    return receipts


def extract_clinical_patient_dump_entry(h5ad_path: Path, cohort_id: str) -> dict[str, Any]:
    """Extracts exact patient_ids, sample counts, hygiene flags, and metadata previews from a harmonized .h5ad."""
    bk = ad.read_h5ad(h5ad_path, backed="r")
    try:
        obs = bk.obs.copy()
        raw_cols = list(bk.uns.get("raw_metadata_cols_seen", []))
        obs_head3 = [str(x) for x in bk.obs_names[:3]]
    finally:
        bk.file.close()

    pids_full = sorted(obs["patient_id"].astype(str).unique().tolist())
    pids_short = [p.split("__", 1)[1] if p.startswith(f"{cohort_id}__") else p for p in pids_full]
    per_pt: dict[str, Any] = {}
    for p_full, p_short in zip(pids_full, pids_short):
        sub = obs.loc[obs["patient_id"].astype(str) == p_full]
        per_pt[p_short] = {
            "patient_id_full": p_full,
            "n_cells": int(len(sub)),
            "n_samples": int(sub["sample_id"].astype(str).nunique()),
            "timepoint_groups": sorted(sub["timepoint_group"].astype(str).unique().tolist()),
            "compartment_types": sorted(sub["compartment_type"].astype(str).unique().tolist()),
            "modalities": sorted(sub["modality"].astype(str).unique().tolist()) if "modality" in sub.columns else [],
            "is_healthy_donor": bool(sub["is_healthy_donor"].astype(bool).any()) if "is_healthy_donor" in sub.columns else False,
            "exclude_from_baseline_mil": bool(sub["exclude_from_baseline_mil"].astype(bool).any()) if "exclude_from_baseline_mil" in sub.columns else False,
        }

    resp_ser = obs["clinical_response"].astype(str) if "clinical_response" in obs.columns else pd.Series(["NA"] * len(obs))
    n_pts_resp = int(obs.loc[resp_ser != "NA", "patient_id"].nunique()) if len(obs) else 0
    return {
        "cohort_id": cohort_id,
        "n_cells": int(len(obs)),
        "n_patients": len(pids_full),
        "n_samples": int(obs["sample_id"].astype(str).nunique()),
        "split_v3_1": str(obs["split_v3_1"].iloc[0]) if len(obs) else "train",
        "loco_group": str(obs["loco_group"].iloc[0]) if len(obs) else cohort_id,
        "disease": obs["disease"].astype(str).value_counts().to_dict(),
        "car_target": obs["car_target"].astype(str).value_counts().to_dict(),
        "costim_domain": obs["costim_domain"].astype(str).value_counts().to_dict(),
        "modality": obs["modality"].astype(str).value_counts().to_dict() if "modality" in obs.columns else {},
        "compartment_types": obs["compartment_type"].astype(str).value_counts().to_dict(),
        "timepoint_groups": obs["timepoint_group"].astype(str).value_counts().to_dict(),
        "clinical_response_cells": resp_ser.value_counts().to_dict(),
        "n_patients_with_response": n_pts_resp,
        "n_healthy_donor_cells": int(obs["is_healthy_donor"].astype(bool).sum()) if "is_healthy_donor" in obs.columns else 0,
        "n_ex_vivo_cells": int(obs["is_ex_vivo"].astype(bool).sum()) if "is_ex_vivo" in obs.columns else 0,
        "n_excluded_from_baseline_mil": int(obs["exclude_from_baseline_mil"].astype(bool).sum()) if "exclude_from_baseline_mil" in obs.columns else 0,
        "hygiene_flags": obs["sample_hygiene_flag"].astype(str).value_counts().to_dict() if "sample_hygiene_flag" in obs.columns else {},
        "patient_ids_full": pids_full,
        "patient_ids_short": pids_short,
        "patient_sample_counts": per_pt,
        "sample_ids_head20": sorted(obs["sample_id"].astype(str).unique().tolist())[:20],
        "raw_metadata_cols_seen": raw_cols,
        "obs_names_head3": obs_head3,
    }


def _read_resumed_summary(h5ad_path: Path, cohort_id: str) -> dict[str, Any]:
    bk = ad.read_h5ad(h5ad_path, backed="r")
    try:
        obs = bk.obs
        n_obs = int(bk.n_obs)
        n_meas = int(bk.var["measured_in_cohort"].sum()) if "measured_in_cohort" in bk.var.columns else int(bk.n_vars)
        return {
            "cohort_id": cohort_id,
            "resumed_existing": True,
            "h5ad_path": str(h5ad_path),
            "is_clinical": bool(bk.uns.get("is_clinical", False)),
            "loco_group": str(bk.uns.get("loco_group", cohort_id)),
            "split_v3_1": str(obs["split_v3_1"].iloc[0]) if "split_v3_1" in obs.columns and n_obs > 0 else "train",
            "n_cells_after_qc": n_obs,
            "n_genes_measured": n_meas,
            "n_patients": int(obs["patient_id"].nunique()) if "patient_id" in obs.columns else 0,
            "n_samples": int(obs["sample_id"].nunique()) if "sample_id" in obs.columns else 0,
            "has_raw_counts": bool(bk.uns.get("has_raw_counts", False)),
        }
    finally:
        bk.file.close()


def _harmonize_one_worker(task: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str | None]:
    """Process-pool worker harmonizing a single v3.1 cohort strictly on CPU."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cohort_id = task["cohort_id"]
    cohort_dir = Path(task["cohort_dir"])
    out_h5ad = Path(task["out_h5ad"])
    tmp_root = Path(task["tmp_root"])
    t0 = time.perf_counter()
    try:
        if task["resume"] and out_h5ad.is_file() and not out_h5ad.is_symlink():
            return cohort_id, _read_resumed_summary(out_h5ad, cohort_id), None
        vocab_genes: list[str] = task["vocab_genes"]
        raw_ad, srcs, meta_log = discover_and_load_v3_1_cohort(
            cohort_id=cohort_id,
            cohort_dir=cohort_dir,
            vocab_set=set(vocab_genes),
            rscript_bin=task["rscript_bin"],
            alias_map=task["alias_map"],
            tmp_root=tmp_root,
        )
        harm_ad, summary = align_and_standardize_v3_1(
            adata=raw_ad,
            cohort_id=cohort_id,
            vocab_genes=vocab_genes,
            vocab_sha256=task["vocab_sha"],
            alias_map=task["alias_map"],
            catalog_meta=task["catalog_meta"],
            source_files=srcs,
            in_dir_meta_log=meta_log,
            min_genes=task["min_genes"],
            max_genes=task["max_genes"],
            min_counts=task["min_counts"],
            max_mt_pct=task["max_mt_pct"],
        )
        del raw_ad
        tmp_h5ad = out_h5ad.with_suffix(f".h5ad.{os.getpid()}.tmp")
        harm_ad.write_h5ad(tmp_h5ad, compression="gzip")
        os.replace(tmp_h5ad, out_h5ad)
        del harm_ad
        gc.collect()
        summary["h5ad_path"] = str(out_h5ad)
        summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
        return cohort_id, summary, None
    except Exception as exc:
        gc.collect()
        return cohort_id, None, f"{type(exc).__name__}: {exc}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CAR-CellGemma v3.1 102-cohort CPU-only harmonizer.")
    p.add_argument("--workers", type=int, default=4, help="Parallel CPU workers (CUDA_VISIBLE_DEVICES='').")
    p.add_argument("--cohort", type=str, nargs="*", default=None, help="Optional cohort ID(s) to run (space or comma-separated).")
    p.add_argument("--resume", action="store_true", help="Skip already-harmonized valid .h5ad outputs.")
    p.add_argument("--raw-root", type=Path, default=Path("./raw_data"))
    p.add_argument("--v2-processed-dir", type=Path, default=Path("./workspace/v2/data/processed"))
    p.add_argument("--gene-vocab-json", type=Path, default=Path("./workspace/v2/data/processed/gene_vocab.json"))
    p.add_argument("--output-dir", type=Path, default=Path("./workspace/v3_1/data/processed"))
    p.add_argument("--catalogs", type=Path, nargs="*", default=[])
    p.add_argument("--hgnc-map-tsv", type=Path, default=None)
    p.add_argument("--rscript-bin", type=str, default="auto")
    p.add_argument("--tmp-dir", type=Path, default=None)
    p.add_argument("--skip-v2-symlinks", action="store_true")
    p.add_argument("--min-genes", type=int, default=200)
    p.add_argument("--max-genes", type=int, default=12000)
    p.add_argument("--min-counts", type=float, default=500.0)
    p.add_argument("--max-mt-pct", type=float, default=20.0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    assert_rule0_safe_output_dir(args.output_dir, args.v2_processed_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = args.tmp_dir or (args.output_dir.parent.parent / "cache" / "tmp")
    tmp_root.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmp_root)

    vocab_genes, vocab_sha, alias_map = load_gene_vocab_and_aliases(args.gene_vocab_json, args.output_dir, args.hgnc_map_tsv)
    cat_idx = load_v3_1_catalogs(args.catalogs, output_dir=args.output_dir)
    rscript_bin = ("/usr/bin/Rscript" if Path("/usr/bin/Rscript").is_file() else shutil.which("Rscript")) if args.rscript_bin == "auto" else args.rscript_bin

    v2_receipts: list[dict[str, Any]] = []
    if not args.skip_v2_symlinks:
        v2_receipts = symlink_v2_verified_cohorts(args.v2_processed_dir, args.output_dir, vocab_genes, vocab_sha)

    only_set: set[str] | None = None
    if args.cohort:
        only_set = {tok.strip() for item in args.cohort for tok in item.split(",") if tok.strip()}

    raw_dirs = {d.name: d for d in sorted(args.raw_root.iterdir()) if d.is_dir() and not d.name.startswith(".")} if args.raw_root.is_dir() else {}
    target_cids = sorted(cid for cid in (set(raw_dirs) | set(V3_1_QUARANTINED_COHORTS)) if not only_set or cid in only_set)

    quarantined: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    for cid in target_cids:
        if cid in V3_1_QUARANTINED_COHORTS:
            quarantined.append({
                "cohort_id": cid,
                "status": "quarantined",
                "reason": V3_1_QUARANTINED_COHORTS[cid],
                "n_genes_raw_panel": 477 if cid == "GSE314616" else None,
                "excluded_from_wta_atlas": True,
                "raw_dir_present": cid in raw_dirs,
            })
            print(f"[v3.1] QUARANTINE {cid}: {V3_1_QUARANTINED_COHORTS[cid]}")
            continue
        if cid not in raw_dirs:
            continue
        if cid not in cat_idx:
            raise ValueError(
                f"Target cohort {cid} is missing from loaded v3.1 catalogs (loaded {len(cat_idx)} cohorts). "
                "Refusing silent clinical fallback; provide complete catalog_v3_new_{clinical,perturb}.json via --catalogs."
            )
        tasks.append({
            "cohort_id": cid,
            "cohort_dir": str(raw_dirs[cid]),
            "out_h5ad": str(args.output_dir / f"{cid}.h5ad"),
            "tmp_root": str(tmp_root),
            "resume": bool(args.resume),
            "vocab_genes": vocab_genes,
            "vocab_sha": vocab_sha,
            "alias_map": alias_map,
            "catalog_meta": cat_idx.get(cid, {}),
            "rscript_bin": rscript_bin,
            "min_genes": args.min_genes,
            "max_genes": args.max_genes,
            "min_counts": args.min_counts,
            "max_mt_pct": args.max_mt_pct,
        })

    # Schedule largest cohort (GSE279945) first so multi-worker tail latency stays minimal
    tasks.sort(key=lambda t: (0 if t["cohort_id"] == "GSE279945" else 1, t["cohort_id"]))
    new_summaries: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    if args.workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            cid, sm, err = _harmonize_one_worker(t)
            if err:
                errors.append({"cohort_id": cid, "error": err})
                print(f"[v3.1] FAIL {cid}: {err}", file=sys.stderr)
            elif sm:
                new_summaries.append(sm)
                print(f"[v3.1] OK {cid}: {sm['n_cells_after_qc']:,} cells, {sm['n_patients']} pts, {sm['n_genes_measured']} genes")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_harmonize_one_worker, t): t["cohort_id"] for t in tasks}
            for fut in as_completed(futs):
                cid, sm, err = fut.result()
                if err:
                    errors.append({"cohort_id": cid, "error": err})
                    print(f"[v3.1] FAIL {cid}: {err}", file=sys.stderr)
                elif sm:
                    new_summaries.append(sm)
                    print(f"[v3.1] OK {cid}: {sm['n_cells_after_qc']:,} cells, {sm['n_patients']} pts, {sm['n_genes_measured']} genes")

    new_summaries.sort(key=lambda x: x["cohort_id"])
    clinical_dump: dict[str, Any] = {}
    for sm in new_summaries:
        if sm.get("is_clinical") and Path(sm["h5ad_path"]).is_file():
            clinical_dump[sm["cohort_id"]] = extract_clinical_patient_dump_entry(Path(sm["h5ad_path"]), sm["cohort_id"])

    manifest = {
        "schema_version": SCHEMA_VERSION_V3_1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "raw_root": str(args.raw_root),
        "v2_processed_dir": str(args.v2_processed_dir),
        "output_dir": str(args.output_dir),
        "gene_vocab_sha256": vocab_sha,
        "n_genes_vocab": len(vocab_genes),
        "counts": {
            "n_v2_symlinks": len(v2_receipts),
            "n_new_wta_harmonized": len(new_summaries),
            "n_total_wta_cohorts": len(v2_receipts) + len(new_summaries),
            "n_quarantined": len(quarantined),
            "n_clinical_dumped": len(clinical_dump),
            "n_failed": len(errors),
        },
        "v2_symlinks": v2_receipts,
        "new_wta_cohorts": new_summaries,
        "quarantined_cohorts": quarantined,
        "errors": errors,
    }
    for fname, payload in (("v3_1_harmonization_manifest.json", manifest), ("v3_1_clinical_patient_id_dump.json", clinical_dump)):
        out_p = args.output_dir / fname
        tmp_p = out_p.with_suffix(f".json.{os.getpid()}.tmp")
        tmp_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_p, out_p)

    print(f"[v3.1] DONE: v2_symlinks={len(v2_receipts)}, new_wta={len(new_summaries)}, total_wta={len(v2_receipts)+len(new_summaries)}, quarantined={len(quarantined)}, failed={len(errors)}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
