#!/usr/bin/env python3
"""CAR-CellGemma v3.1 Cohort Discovery, Specialized Multi-Modal Loaders & Composite Metadata Joiners.

Handles all specialized layouts verified in scratch/v3_1_raw_audit.json:
  - GSE297676 paired rawcount.rds + meta.rds (57 Moffitt patients kept)
  - GSE193736 OverCITE-seq (GEX + ORF + HTO demux inside RAW.tar)
  - GSE309375 dual top-level .h5 + RAW.tar clinical APH*/BM* .h5 (skips 48 bulk UOCB CSVs)
  - GSE228127 per-file droplet pre-filtering (n_counts>=500, n_genes>=200) on 6 raw .h5 files
  - GSE311890 strict single-object ingestion of GSM9334014_seurat_9p_TCR_harmony.rds
  - GSE217245 simultaneous 18 MTX triplets + 9 .h5 files
  - GSE295634 simultaneous 11 MTX triplets + 5 paired CART_EM/dCART_EM decitabine count files
  - GSE255850 CellHashing (GEX_FB_Library, CellHashing_Ab) -> UPN demux
  - GSE143417 PoKI-seq *_TCR.tsv.gz ki.gene joiner
  - Composite (channel/batch/sample, barcode) joins for GSE246490, GSE289201, GSE296419, GSE310399, GSE216286, GSE294601
  - Stdlib .xlsx metadata joins for GSE261235, GSE309375, GSE274905
"""

from __future__ import annotations

import csv
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from v3_1_cohort_specs import (
    V3_1_FILE_EXCLUDE_REGEX,
    V3_1_FILE_INCLUDE_REGEX,
    V3_1_LOAD_BOTH_TOPLEVEL_AND_TAR,
    demux_count_matrix_to_calls,
    extract_gsm_id,
    maybe_double_gzip_open,
    read_xlsx_stdlib,
)
from v3_1_readers import (
    dedup_var_names_sum,
    discover_10x_mtx_bundles,
    is_valid_non_html_file,
    load_10x_h5_sparse,
    load_10x_mtx_bundle,
    load_delimited_matrix,
    load_h5ad_memory_safe,
    load_rds_via_rscript,
    peek_delim_and_shift,
    safe_extract_archive,
)

ARCHIVE_EXTS = (".tar", ".tar.gz", ".tgz", ".zip")
NON_EXPR_KW = (
    "meta", "annotation", "barcode", "feature", "clinical", "pheno", "sample_info",
    "cell_info", "readme", "vdj", "contig", "clonotype", "tcr", "bcr", "adt",
    "protein", "summary", "sdrf", "guide", "sgrna", "antibody", "antibodies",
    "hto", "hashtag", "airr", "sample_assign", "hashing_assignment", "donorassign",
    "samplesheet", "sampleassignment", "orf_counts", "methyl",
)


def _strip_extract_prefix(tag: str) -> str:
    return re.sub(r"^\d+_", "", str(tag).strip())


def _clean_sample_key(s: str) -> str:
    s = _strip_extract_prefix(s)
    s = re.sub(r"^GSM\d+[_\-]", "", s, flags=re.IGNORECASE)
    s = re.sub(r"(?:[_\-](?:sample_)?filtered_feature_bc_matrix|[_\-]raw_feature_bc_matrix|[_\-]feature_bc_matrix|[_\-]gex_rna|[_\-]rna_counts|[_\-]cellbender.*|[_\-]matrix)$", "", s, flags=re.IGNORECASE)
    return re.sub(r"[\-_.\s]+", "_", s.lower()).strip("_")


def _strip_bc_suffix(bc: str) -> str:
    return re.sub(r"(?:[-_]\d+)+$", "", str(bc).strip())


def _concat_adatas(adatas: list[ad.AnnData]) -> ad.AnnData:
    if len(adatas) == 1:
        return adatas[0]
    cleaned = [dedup_var_names_sum(a) for a in adatas]
    has_raw_all = all(bool(a.uns.get("_loader_has_raw_counts_hint", False)) for a in cleaned)
    merged = ad.concat(cleaned, join="outer", label="concat_sample_idx", index_unique="-")
    merged.uns["_loader_has_raw_counts_hint"] = has_raw_all
    return merged


def _load_gse193736_overcite(cohort_dir: Path, vocab_set: set[str], alias_map: dict[str, str], tmp_root: Path | None) -> tuple[ad.AnnData, list[str], list[dict[str, Any]]]:
    """Dedicated OverCITE-seq loader: pairs GEX_counts + ORF_counts + HTO_counts inside GSE193736_RAW.tar."""
    tar_path = next(cohort_dir.glob("*RAW.tar"), None)
    if tar_path is None:
        raise FileNotFoundError(f"GSE193736_RAW.tar not found in {cohort_dir}")
    with tempfile.TemporaryDirectory(prefix="gse193736_", dir=str(tmp_root) if tmp_root else None) as tmpd:
        td = Path(tmpd)
        safe_extract_archive(tar_path, td)
        files = sorted(td.rglob("*.csv.gz"))
        gex_f = next((f for f in files if "gex_counts" in f.name.lower()), None)
        orf_f = next((f for f in files if "orf_counts" in f.name.lower()), None)
        hto_f = next((f for f in files if "hto_counts" in f.name.lower()), None)
        if gex_f is None:
            raise FileNotFoundError("GSE193736 GEX_counts.csv.gz missing inside RAW.tar")
        adata = load_delimited_matrix(gex_f, vocab_set=vocab_set, sample_tag="GSM5819660_OverCITE", alias_map=alias_map)
        meta_log: list[dict[str, Any]] = []
        raw_bcs = adata.obs["raw_barcode"].astype(str).tolist()
        for tag, cf, col_name, min_u, min_f in (("ORF", orf_f, "_orf_call", 3.0, 0.70), ("HTO", hto_f, "_hto_call", 10.0, 0.60)):
            if cf is None:
                continue
            sep, _ = peek_delim_and_shift(cf)
            with maybe_double_gzip_open(cf, "rt") as fh:
                df = pd.read_csv(fh, sep=sep, index_col=0, low_memory=False)
            num = df.select_dtypes(include=[np.number])
            # Orient as cells x features (whichever axis matches raw_bcs more)
            r_hit = sum(1 for x in num.index.astype(str)[:500] if x in set(raw_bcs))
            c_hit = sum(1 for x in num.columns.astype(str)[:500] if x in set(raw_bcs))
            if c_hit > r_hit:
                num = num.T
            num.index = num.index.astype(str).str.strip()
            aligned = num.reindex(raw_bcs).fillna(0.0)
            calls = demux_count_matrix_to_calls(aligned.to_numpy(dtype=np.float32), list(aligned.columns.astype(str)), min_umi=min_u, min_frac=min_f)
            adata.obs[col_name] = calls
            n_ok = sum(1 for c in calls if c not in ("UNKNOWN", "MULTI_GUIDE"))
            meta_log.append({"file": cf.name, "join_level": f"overcite_{tag.lower()}", "matched": n_ok, "total": len(calls), "cols": [col_name]})
        return adata, [str(tar_path), gex_f.name], meta_log


def _load_gse297676_paired_rds(cohort_dir: Path, rscript_bin: str | None, tmp_root: Path | None) -> tuple[ad.AnnData, list[str], list[dict[str, Any]]]:
    """Dedicated loader for GSE297676_rawcount.rds + GSE297676_meta.rds (keeps all 57 Moffitt patients!)."""
    if not rscript_bin:
        raise RuntimeError("Rscript unavailable for GSE297676 paired RDS ingestion.")
    raw_rds = next((f for f in sorted(cohort_dir.iterdir()) if f.name.lower().endswith("rawcount.rds")), None)
    meta_rds = next((f for f in sorted(cohort_dir.iterdir()) if f.name.lower().endswith("meta.rds")), None)
    if raw_rds is None:
        raise FileNotFoundError(f"GSE297676_rawcount.rds not found in {cohort_dir}")
    adata = load_rds_via_rscript(raw_rds, rscript_bin=rscript_bin, tmp_root=tmp_root, paired_meta_rds=meta_rds)
    adata.obs["raw_sample_id"] = adata.obs["orig.ident"].astype(str) if "orig.ident" in adata.obs.columns else raw_rds.stem
    srcs = [str(raw_rds)] + ([str(meta_rds)] if meta_rds else [])
    mlog = [{"file": meta_rds.name, "join_level": "paired_meta_rds", "matched": int(adata.n_obs), "total": int(adata.n_obs), "cols": list(adata.obs.columns[:15])}] if meta_rds else []
    return adata, srcs, mlog


def _load_gse309375_clinical_only(cohort_dir: Path, tmp_root: Path | None) -> tuple[ad.AnnData, list[str], list[dict[str, Any]]]:
    """Loads 7 top-level APH*/BM* .h5 + 9 clinical APH*/BM* .h5 in RAW.tar; strictly skips 48 bulk UOCB CSVs."""
    adatas: list[ad.AnnData] = []
    srcs: list[str] = []
    seen_stems: set[str] = set()
    bulk_gsm_re = re.compile(r"GSM92664(?:1[7-9]|[2-5]\d|6[0-4])", re.IGNORECASE)
    clin_pat = re.compile(r"(?:^|[_\-])(APH\d+|BM\d+)(?:[_\-]|$)", re.IGNORECASE)

    for f in sorted(cohort_dir.glob("*.h5")):
        if not is_valid_non_html_file(f) or not clin_pat.search(f.name):
            continue
        adatas.append(load_10x_h5_sparse(f, sample_tag=f.stem))
        srcs.append(str(f))
        seen_stems.add(f.stem.lower())

    tar_path = next(cohort_dir.glob("*RAW.tar"), None)
    if tar_path is not None and is_valid_non_html_file(tar_path):
        with tempfile.TemporaryDirectory(prefix="gse309375_", dir=str(tmp_root) if tmp_root else None) as tmpd:
            td = Path(tmpd)
            safe_extract_archive(tar_path, td)
            srcs.append(str(tar_path))
            for f in sorted(td.rglob("*.h5")):
                if bulk_gsm_re.search(f.name) or not clin_pat.search(f.name):
                    continue
                if f.stem.lower() in seen_stems:
                    continue
                adatas.append(load_10x_h5_sparse(f, sample_tag=f.stem))
                srcs.append(f.name)
                seen_stems.add(f.stem.lower())

    if not adatas:
        raise FileNotFoundError(f"No clinical APH*/BM* .h5 matrices found in {cohort_dir}")
    merged = _concat_adatas(adatas)
    xlsx_files = [f for f in sorted(cohort_dir.glob("*.xlsx")) if is_valid_non_html_file(f)]
    merged.obs, mlog = join_in_dir_metadata(merged.obs, xlsx_files, cohort_id="GSE309375")
    return merged, srcs, mlog


def _extract_hashtag_num(text: str) -> str:
    """Extracts explicit hashtag index (1..12) from HashtagN / HashN / HTON / CHN / TotalSeq-C025N; returns '' if absent/NA."""
    s = str(text or "").strip()
    if not s or s.upper() in ("NA", "NAN", "NONE", "UNKNOWN", "MULTI_GUIDE"):
        return ""
    m = re.search(r"(?:hashtag\s*0*(\d+)|hash(?:[_\-\s]?sample)?[_\-\s]?0*(\d+)|hto[_\-]?0*(\d+)|\bch\s*0*(\d+)\b)", s, flags=re.IGNORECASE)
    if m:
        return str(int(m.group(1) or m.group(2) or m.group(3) or m.group(4)))
    m_ts = re.search(r"totalseq[_\-]?[bc]0*(25[1-9]|26[0-5])", s, flags=re.IGNORECASE)
    if m_ts:
        return str(int(m_ts.group(1)) - 250)
    return ""


def _join_gse223071_processed_metadata(obs: pd.DataFrame, meta_files: list[Path]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Catch #11: csv.reader right-aligned parser for GSE223071_processed_metadata.csv.gz (handles unquoted V(D)J commas)."""
    mf = next((f for f in meta_files if "processed_metadata" in f.name.lower()), None)
    if mf is None or "raw_barcode" not in obs.columns:
        return obs, []
    pt_re = re.compile(r"^Pt\d+$", re.IGNORECASE)
    bc_rec: dict[str, tuple[str, str, str, str, str]] = {}
    orig_counts: dict[str, dict[tuple[str, str, str], int]] = {}
    n_shifted = 0
    with maybe_double_gzip_open(mf, "rt", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            return obs, []
        header = [h.strip() for h in header]
        n_hdr = len(header)
        idx_ct = header.index("cell_type") - n_hdr if "cell_type" in header else -11
        idx_pt = header.index("patient_number") - n_hdr if "patient_number" in header else -10
        idx_rs = header.index("response") - n_hdr if "response" in header else -9
        idx_tp = header.index("time_point") - n_hdr if "time_point" in header else -8
        for row in reader:
            if len(row) < abs(idx_ct) + 2:
                continue
            if len(row) != n_hdr:
                n_shifted += 1
            bc, orig = row[0].strip(), row[1].strip()
            ct = row[idx_ct].strip()
            pt = row[idx_pt].strip()
            rs = row[idx_rs].strip()
            tp = row[idx_tp].strip()
            if pt_re.match(pt):
                pt = f"Pt{int(pt[2:])}"
                bc_rec[bc] = (orig, ct, pt, rs, tp)
                bucket = orig_counts.setdefault(orig, {})
                bucket[(pt, rs, tp)] = bucket.get((pt, rs, tp), 0) + 1
            else:
                bc_rec[bc] = (orig, "", "", "", "")

    orig_mode: dict[str, tuple[str, str, str]] = {
        orig: max(cnts.items(), key=lambda kv: kv[1])[0] for orig, cnts in orig_counts.items() if cnts
    }
    orig_l, ct_l, pt_l, rs_l, tp_l = [], [], [], [], []
    hits = 0
    for bc in obs["raw_barcode"].astype(str):
        rec = bc_rec.get(bc.strip())
        if rec is None:
            orig_l.append(""); ct_l.append("Other"); pt_l.append("UNASSIGNED"); rs_l.append("NA"); tp_l.append("unknown")
            continue
        hits += 1
        orig, ct, pt, rs, tp = rec
        if not pt and orig in orig_mode:
            pt, rs, tp = orig_mode[orig]
        orig_l.append(orig)
        ct_l.append(ct or "Other")
        pt_l.append(pt or "UNASSIGNED")
        rs_l.append(rs or "NA")
        tp_l.append(tp or "unknown")

    if hits > 0:
        obs = obs.copy()
        obs["orig.ident"] = orig_l
        obs["cell_type"] = ct_l
        obs["patient_number"] = pt_l
        obs["response"] = rs_l
        obs["time_point"] = tp_l
        return obs, [{"file": mf.name, "join_level": "gse223071_csv_right_aligned", "matched": hits, "total": len(obs), "shifted_rows_repaired": n_shifted, "cols": ["orig.ident", "cell_type", "patient_number", "response", "time_point"]}]
    return obs, []


def _join_gse255850_hashing(obs: pd.DataFrame, meta_files: list[Path]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Catch #12: maps GSE255850 (GEX_FB_Library, explicit CellHashing_Ab) -> UPN; skips CellHashing_Ab='NA' multi-UPN pools!"""
    add_f = next((f for f in meta_files if "additional_metadata" in f.name.lower()), None)
    if add_f is None or "raw_sample_id" not in obs.columns:
        return obs, []
    with maybe_double_gzip_open(add_f, "rt", encoding="utf-8-sig") as fh:
        df = pd.read_csv(fh, dtype=str).fillna("")
    df.columns = [c.lstrip("\ufeff").strip() for c in df.columns]
    if not {"UPN", "CellHashing_Ab", "GEX_FB_Library"}.issubset(df.columns):
        return obs, []

    lut: dict[tuple[str, str], dict[str, str]] = {}
    for _, row in df.iterrows():
        ht_num = _extract_hashtag_num(str(row["CellHashing_Ab"]))
        if not ht_num:
            # Strict guard: skip CellHashing_Ab="NA" multi-UPN batches so they NEVER collide or overwrite!
            continue
        f_codes = re.findall(r"F\d{4,6}", str(row["GEX_FB_Library"]), flags=re.IGNORECASE)
        rec = {"UPN": str(row["UPN"]).strip(), "Manufacture": str(row.get("Manufacture", "")).strip(), "Batch": str(row.get("Batch", "")).strip()}
        for fc in f_codes:
            lut[(fc.upper(), ht_num)] = rec

    hto_vals = obs["_hto_call"].astype(str).tolist() if "_hto_call" in obs.columns else [""] * len(obs)
    upns, mfgs, batches = [], [], []
    hits = 0
    for sid, hto in zip(obs["raw_sample_id"].astype(str), hto_vals):
        ht_num = _extract_hashtag_num(hto)
        if not ht_num:
            upns.append("UNASSIGNED"); mfgs.append(""); batches.append("")
            continue
        f_codes = re.findall(r"F\d{4,6}", sid, flags=re.IGNORECASE)
        found = next((lut[(fc.upper(), ht_num)] for fc in f_codes if (fc.upper(), ht_num) in lut), None)
        if found:
            upns.append(found["UPN"]); mfgs.append(found["Manufacture"]); batches.append(found["Batch"])
            hits += 1
        else:
            upns.append("UNASSIGNED"); mfgs.append(""); batches.append("")
    if hits > 0 or len(lut) > 0:
        obs = obs.copy()
        obs["UPN"] = upns
        obs["Manufacture"] = mfgs
        obs["hash_batch"] = batches
        return obs, [{"file": add_f.name, "join_level": "cell_hashing_lib_hto_strict", "matched": hits, "total": len(obs), "hashed_lut_entries": len(lut), "cols": ["UPN", "Manufacture", "hash_batch"]}]
    return obs, []


def _join_gse261235_xlsx(obs: pd.DataFrame, meta_files: list[Path]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Maps GSE261235_Supplemental_metadata.xlsx separating unhashed GEX+CAR libraries from hashed multi-UPN GEX+FB pools."""
    xf = next((f for f in meta_files if f.name.lower().endswith(".xlsx") and "supplemental" in f.name.lower()), None)
    if xf is None or "raw_sample_id" not in obs.columns:
        return obs, []
    df = read_xlsx_stdlib(xf, sheet_index=0)
    if df.empty or "Library Name" not in df.columns or "Title" not in df.columns:
        return obs, []

    hashed_lut: dict[tuple[str, str], dict[str, str]] = {}
    unhashed_cands: dict[str, list[dict[str, str]]] = {}
    for _, row in df.iterrows():
        lib = str(row.get("Library Name", "")).strip()
        title = str(row.get("Title", "")).strip()
        if not lib or lib.upper().endswith("-TCR") or re.search(r",\s*TCR\b", title, re.IGNORECASE):
            continue
        f_codes = [c.upper() for c in re.findall(r"F\d{4,6}", lib, flags=re.IGNORECASE)]
        upn_m = re.search(r"(UPN-\d+)", title, flags=re.IGNORECASE)
        upn = upn_m.group(1).upper() if upn_m else ""
        if not f_codes or not upn:
            continue
        rec = {"UPN": upn, "Tissue": str(row.get("Tissue", "")).strip(), "Title": title, "Diagnosis": str(row.get("Diagnosis", "")).strip()}
        ht_num = _extract_hashtag_num(str(row.get("Antibody", "")))
        for fc in f_codes:
            if ht_num:
                hashed_lut[(fc, ht_num)] = rec
            else:
                unhashed_cands.setdefault(fc, []).append(rec)
    unhashed_lut = {fc: recs[0] for fc, recs in unhashed_cands.items() if len({r["UPN"] for r in recs}) == 1}

    hto_vals = obs["_hto_call"].astype(str).tolist() if "_hto_call" in obs.columns else [""] * len(obs)
    upns, tissues, titles = [], [], []
    hits = 0
    for sid, hto in zip(obs["raw_sample_id"].astype(str), hto_vals):
        f_codes = [c.upper() for c in re.findall(r"F\d{4,6}", sid, flags=re.IGNORECASE)]
        ht_num = _extract_hashtag_num(hto)
        rec = None
        if ht_num:
            rec = next((hashed_lut[(fc, ht_num)] for fc in f_codes if (fc, ht_num) in hashed_lut), None)
        if rec is None:
            is_hashed_lib = any(any(k[0] == fc for k in hashed_lut) for fc in f_codes)
            if not is_hashed_lib:
                rec = next((unhashed_lut[fc] for fc in f_codes if fc in unhashed_lut), None)
        if rec:
            upns.append(rec["UPN"]); tissues.append(rec["Tissue"]); titles.append(rec["Title"])
            hits += 1
        else:
            upns.append("UNASSIGNED"); tissues.append(""); titles.append("")
    if hits > 0:
        obs = obs.copy()
        obs["UPN"] = upns
        obs["tissue"] = tissues
        obs["sample_title_xlsx"] = titles
        return obs, [{"file": xf.name, "join_level": "gse261235_xlsx_hashed_and_unhashed", "matched": hits, "total": len(obs), "cols": ["UPN", "tissue", "sample_title_xlsx"]}]
    return obs, []


def _join_gse143417_poki_ki(obs: pd.DataFrame, meta_files: list[Path]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Joins GSE143417 PoKI-seq *_TCR.tsv.gz / *_invivo*.tsv.gz (sample_cellBC -> ki.gene) onto obs."""
    ki_files = [f for f in sorted(meta_files) if f.name.lower().endswith((".tsv.gz", ".tsv")) and ("tcr" in f.name.lower() or "invivo" in f.name.lower() or "ki" in f.name.lower())]
    if not ki_files or "raw_barcode" not in obs.columns:
        return obs, []
    sample_bc_to_ki: dict[tuple[str, str], str] = {}
    bc_to_ki: dict[str, str] = {}
    used = 0
    for kf in ki_files:
        try:
            with maybe_double_gzip_open(kf, "rt") as fh:
                df = pd.read_csv(fh, sep="\t", dtype=str, low_memory=False)
        except Exception:
            continue
        lmap = {c.lower(): c for c in df.columns}
        ki_col = lmap.get("ki.gene") or lmap.get("ki_gene") or lmap.get("knockin")
        bc_col = lmap.get("sample_cellbc") or lmap.get("cellbc") or lmap.get("barcode") or lmap.get("cell_barcode")
        if not ki_col or not bc_col:
            continue
        used += 1
        sk = re.sub(r"_(?:tcr|gex)$", "", _clean_sample_key(re.sub(r"\.tsv(\.gz)?$", "", kf.name, flags=re.IGNORECASE)))
        for b_raw, ki_raw in zip(df[bc_col].astype(str), df[ki_col].astype(str)):
            b = b_raw.strip()
            k = ki_raw.strip()
            if not b or not k or k.lower() in ("nan", "none"):
                continue
            bc_core = _strip_bc_suffix(b.split("_")[-1])
            clean_k = "MULTI_GUIDE" if "," in k else k
            sample_bc_to_ki[(sk, bc_core)] = clean_k
            bc_to_ki[b] = clean_k
    if not sample_bc_to_ki:
        return obs, []
    calls = []
    hits = 0
    for sid, bc in zip(obs["raw_sample_id"].astype(str), obs["raw_barcode"].astype(str)):
        sk = re.sub(r"_(?:tcr|gex)$", "", _clean_sample_key(sid))
        bc_core = _strip_bc_suffix(bc.split("_")[-1])
        val = sample_bc_to_ki.get((sk, bc_core)) or bc_to_ki.get(bc) or "UNKNOWN"
        if val not in ("UNKNOWN", "MULTI_GUIDE"):
            hits += 1
        calls.append(val)
    if hits > 0:
        obs = obs.copy()
        obs["ki_gene_call"] = calls
        return obs, [{"file": f"PoKI_TCR_ki ({used} files)", "join_level": "poki_sample_barcode", "matched": hits, "total": len(obs), "cols": ["ki_gene_call"]}]
    return obs, []


def join_in_dir_metadata(obs: pd.DataFrame, meta_files: list[Path], cohort_id: str) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Composite (channel/sample/batch, barcode), companion-file, barcode, and stdlib .xlsx metadata joiner."""
    joined_log: list[dict[str, Any]] = []
    if not meta_files:
        return obs, joined_log
    out = obs.copy()

    if cohort_id == "GSE223071":
        out, l223 = _join_gse223071_processed_metadata(out, meta_files)
        joined_log.extend(l223)
    if cohort_id == "GSE255850":
        out, l255 = _join_gse255850_hashing(out, meta_files)
        joined_log.extend(l255)
    if cohort_id == "GSE261235":
        out, l261 = _join_gse261235_xlsx(out, meta_files)
        joined_log.extend(l261)
    if cohort_id == "GSE143417":
        out, l143 = _join_gse143417_poki_ki(out, meta_files)
        joined_log.extend(l143)

    meta_kw = ("meta", "annot", "guide", "sgrna", "grna", "perturb", "construct", "sdrf", "clinical", "pheno", "sample_info", "cell_info", "assignment", "donorassign", "sample_assign", "treatment_groups")
    skip_kw = ("contig", "clonotype", "vdj", "airr", "rawcounts", "rna_counts", "adt_counts", "gex_counts", "orf_counts", "hto_counts", "matrix", "features", "genes", "readme", "samplesheet", "additional_metadata", "processed_metadata", "supplemental_metadata")

    cand_files = [
        f for f in sorted(meta_files)
        if is_valid_non_html_file(f)
        and f.stat().st_size < 300 * 1024 * 1024
        and (f.name.lower().endswith(".xlsx") or any(k in f.name.lower() for k in meta_kw))
        and not any(sk in f.name.lower() for sk in skip_kw if not (sk in ("matrix", "rawcounts") and "meta" in f.name.lower()))
    ]

    obs_s_clean = [_clean_sample_key(s) for s in out["raw_sample_id"].astype(str)] if "raw_sample_id" in out.columns else [""] * len(out)
    obs_gsm = [extract_gsm_id(s) for s in out["raw_sample_id"].astype(str)] if "raw_sample_id" in out.columns else [""] * len(out)
    obs_bc = out["raw_barcode"].astype(str).tolist() if "raw_barcode" in out.columns else out.index.astype(str).tolist()
    obs_bc_strip = [_strip_bc_suffix(b) for b in obs_bc]

    for mf in cand_files:
        try:
            if mf.name.lower().endswith(".xlsx"):
                df = read_xlsx_stdlib(mf, sheet_index=0)
            else:
                sep, shifted = peek_delim_and_shift(mf)
                with maybe_double_gzip_open(mf, "rt", encoding="utf-8-sig") as fh_peek:
                    first_ln = fh_peek.readline().strip()
                first_toks = [t.strip().strip('"') for t in first_ln.split(sep)] if first_ln else []
                is_headerless_hash = (
                    "hashing_assignment" in mf.name.lower()
                    and len(first_toks) >= 2
                    and bool(re.fullmatch(r"[ACGT]{10,}(?:-\d+)?", first_toks[0]))
                )
                with maybe_double_gzip_open(mf, "rt", encoding="utf-8-sig") as fh:
                    if is_headerless_hash:
                        col_names = (
                            ["barcode", "hto_id", "hashing_assignment"]
                            if len(first_toks) == 3
                            else (["barcode", "hashing_assignment"] if len(first_toks) == 2 else ["barcode", "hto_id", "hashing_assignment"] + [f"col_{k}" for k in range(3, len(first_toks))])
                        )
                        df = pd.read_csv(fh, sep=sep, header=None, names=col_names, low_memory=False)
                    elif shifted:
                        df = pd.read_csv(fh, sep=sep, index_col=0, low_memory=False)
                        idx_s = df.index.astype(str).str.strip()
                        if not idx_s.str.fullmatch(r"\d+").all():
                            df.insert(0, "_row_barcode", idx_s.tolist())
                        df = df.reset_index(drop=True)
                    else:
                        df = pd.read_csv(fh, sep=sep, low_memory=False)
            if df.empty or df.shape[1] < 2:
                continue
        except Exception:
            continue

        df.columns = [str(c).lstrip("\ufeff").strip() for c in df.columns]
        low_cols = {c.lower(): c for c in df.columns}
        bc_col = next((low_cols[k] for k in ("_row_barcode", "barcode_geo", "barcode_lib", "cell_barcode", "cell.id", "cell_id", "cellid", "barcode", "cell", "cells", "cbc", "unnamed: 0") if k in low_cols), None)
        ch_col = next((low_cols[k] for k in ("channel", "batch", "library_geo", "sample_id", "sample", "orig.ident", "library", "library_id") if k in low_cols and low_cols[k] != bc_col), None)

        # 1. Per-sample companion file join (matches exact GSM/stem first, then substring fallback)
        mf_gsm = extract_gsm_id(mf.name)
        mf_stem_clean = _clean_sample_key(re.sub(r"(?:_donorassign.*|_hashing_assignment.*|_cell_sample_assign.*|cell_type_annotation(?:_csf)?_?)\.(?:tsv|csv|txt)(?:\.gz)?$", "", mf.name, flags=re.IGNORECASE))
        comp_mask = np.zeros(len(out), dtype=bool)
        if any(k in mf.name.lower() for k in ("donorassign", "hashing_assignment", "cell_sample_assign", "cell_type_annotation")):
            for i in range(len(out)):
                if (mf_gsm and obs_gsm[i] == mf_gsm) or (mf_stem_clean and obs_s_clean[i] == mf_stem_clean):
                    comp_mask[i] = True
            if not comp_mask.any() and len(mf_stem_clean) >= 4:
                for i in range(len(out)):
                    if mf_stem_clean in obs_s_clean[i] or obs_s_clean[i] in mf_stem_clean:
                        comp_mask[i] = True
            if comp_mask.any() and (bc_col or df.shape[1] >= 2):
                use_bc = bc_col or df.columns[0]
                b_ser = df[use_bc].astype(str).str.strip()
                df_d = df.loc[~b_ser.duplicated(keep="first")].copy()
                df_d.index = pd.Index(b_ser.loc[~b_ser.duplicated(keep="first")].tolist())
                df_d_strip = df_d.copy()
                df_d_strip.index = pd.Index([_strip_bc_suffix(x) for x in df_d.index])
                df_d_strip = df_d_strip.loc[~df_d_strip.index.duplicated(keep="first")]
                idxs = np.where(comp_mask)[0]
                sub_bc = pd.Index([obs_bc[i] for i in idxs])
                sub_bcs = pd.Index([obs_bc_strip[i] for i in idxs])
                use_ref, use_k = (df_d, sub_bc) if int(sub_bc.isin(df_d.index).sum()) >= int(sub_bcs.isin(df_d_strip.index).sum()) else (df_d_strip, sub_bcs)
                n_h = int(use_k.isin(use_ref.index).sum())
                if n_h >= 5:
                    added = []
                    for col in use_ref.columns:
                        if col == use_bc or col.lower().startswith("unnamed:"):
                            continue
                        if col not in out.columns:
                            out[col] = pd.Series([None] * len(out), index=out.index, dtype="object")
                        elif out[col].dtype != "object":
                            out[col] = out[col].astype("object")
                        vals = pd.Series(use_k).map(use_ref[col]).to_numpy()
                        ok = pd.notna(vals)
                        if ok.any():
                            out.iloc[idxs[ok], out.columns.get_loc(col)] = vals[ok]
                            added.append(col)
                    if added:
                        joined_log.append({"file": mf.name, "join_level": "companion_sample_barcode", "matched": n_h, "total": int(len(idxs)), "cols": added[:12]})
                    continue

        # 2. Composite (channel/batch/sample, barcode) cell join (prevents barcode collision across channels!)
        if bc_col is not None and ch_col is not None and len(df) >= 10:
            ck = pd.Index([f"{_clean_sample_key(s)}|{b.strip()}" for s, b in zip(df[ch_col].astype(str), df[bc_col].astype(str))])
            obs_ck = pd.Index([f"{s}|{b}" for s, b in zip(obs_s_clean, obs_bc)])
            ck_strip = pd.Index([f"{_clean_sample_key(s)}|{_strip_bc_suffix(b)}" for s, b in zip(df[ch_col].astype(str), df[bc_col].astype(str))])
            obs_ck_strip = pd.Index([f"{s}|{b}" for s, b in zip(obs_s_clean, obs_bc_strip)])
            h_exact, h_strip = int(obs_ck.isin(ck).sum()), int(obs_ck_strip.isin(ck_strip).sum())
            if max(h_exact, h_strip) >= 10:
                use_ck, use_obs_ck, n_h = (ck, obs_ck, h_exact) if h_exact >= h_strip else (ck_strip, obs_ck_strip, h_strip)
                df_d = df.loc[~use_ck.duplicated(keep="first")].copy()
                df_d.index = use_ck[~use_ck.duplicated(keep="first")]
                added = []
                for col in df_d.columns:
                    if col == bc_col or col.lower().startswith("unnamed:"):
                        continue
                    mapped = pd.Series(use_obs_ck).map(df_d[col]).set_axis(out.index)
                    if col not in out.columns:
                        out[col] = mapped
                        added.append(col)
                    else:
                        cur = out[col].astype("object").copy()
                        fill = mapped.notna() & (cur.isna() | cur.astype(str).isin(["", "nan", "None", "NA", "unknown", "UNKNOWN"]))
                        if fill.any():
                            cur.loc[fill] = mapped.loc[fill]
                            out[col] = cur
                            added.append(f"{col}(fill)")
                if added:
                    joined_log.append({"file": mf.name, "join_level": "composite_sample_barcode", "matched": n_h, "total": len(out), "cols": added[:15]})
                continue

        # 3. Direct barcode-level join
        if bc_col is not None and len(df) >= 10:
            k_ser = df[bc_col].astype(str).str.strip()
            df_d = df.loc[~k_ser.duplicated(keep="first")].copy()
            df_d.index = pd.Index(k_ser.loc[~k_ser.duplicated(keep="first")].tolist())
            cand_k = [out.index.astype(str), pd.Index(obs_bc), pd.Index(obs_bc_strip)]
            best_k = max(cand_k, key=lambda idx: int(idx.isin(df_d.index).sum()))
            n_h = int(best_k.isin(df_d.index).sum())
            if n_h >= 10 and (n_h >= int(0.05 * len(out)) or n_h >= int(0.20 * len(df_d))):
                added = []
                for col in df_d.columns:
                    if col == bc_col or col.lower().startswith("unnamed:"):
                        continue
                    mapped = pd.Series(best_k).map(df_d[col]).set_axis(out.index)
                    if col not in out.columns:
                        out[col] = mapped
                        added.append(col)
                    else:
                        cur = out[col].astype("object").copy()
                        fill = mapped.notna() & (cur.isna() | cur.astype(str).isin(["", "nan", "None", "NA", "unknown", "UNKNOWN"]))
                        if fill.any():
                            cur.loc[fill] = mapped.loc[fill]
                            out[col] = cur
                            added.append(f"{col}(fill)")
                if added:
                    joined_log.append({"file": mf.name, "join_level": "cell_barcode", "matched": n_h, "total": len(out), "cols": added[:15]})
                continue

        # 4. Sample-level join (including .xlsx metadata sheets for GSE261235 / GSE309375)
        if len(df) <= 5000 and "raw_sample_id" in out.columns:
            uniq_s = out["raw_sample_id"].astype(str).unique().tolist()
            best_map: dict[str, pd.Series] = {}
            best_scol = None
            for scol in df.columns[:10]:
                krows = [(str(r[scol]).strip(), r) for _, r in df.iterrows() if len(str(r[scol]).strip()) >= 3 and str(r[scol]).strip().lower() not in ("nan", "none")]
                smap: dict[str, pd.Series] = {}
                for uv in uniq_s:
                    ul = uv.lower()
                    for kv, row in sorted(krows, key=lambda x: -len(x[0])):
                        if kv.lower() in ul or ul in kv.lower():
                            smap[uv] = row
                            break
                if len(smap) > len(best_map):
                    best_map, best_scol = smap, scol
            if best_map:
                added = []
                obs_s = out["raw_sample_id"].astype(str)
                for col in df.columns:
                    if col == best_scol or col in out.columns or col.lower().startswith("unnamed:"):
                        continue
                    mapped = obs_s.map(lambda v: best_map[v][col] if v in best_map else np.nan)
                    if mapped.notna().any():
                        out[col] = mapped
                        added.append(col)
                if added:
                    joined_log.append({"file": mf.name, "join_level": "sample", "matched_samples": len(best_map), "total_samples": len(uniq_s), "cols": added[:12]})

    return out, joined_log


def _discover_recursive(
    search_dir: Path,
    cohort_id: str,
    vocab_set: set[str],
    rscript_bin: str | None,
    alias_map: dict[str, str],
    tmp_root: Path | None,
    ex_re: re.Pattern[str] | None,
    in_re: re.Pattern[str] | None,
    depth: int = 0,
) -> tuple[ad.AnnData, list[str], list[dict[str, Any]]]:
    all_files: list[Path] = []
    archives: list[Path] = []
    for root, _, fnames in os.walk(search_dir, followlinks=True):
        for fn in sorted(fnames):
            if fn.endswith(".part") or fn.startswith("."):
                continue
            fp = Path(root) / fn
            rel_s = str(fp.relative_to(search_dir))
            if ex_re and (ex_re.search(fn) or ex_re.search(rel_s)):
                continue
            if not is_valid_non_html_file(fp):
                continue
            if fn.lower().endswith(ARCHIVE_EXTS):
                archives.append(fp)
                continue
            # Never block archives with file_include_regex (critical for GSE311890 inside RAW.tar!)
            if in_re and not (in_re.search(fn) or in_re.search(rel_s)):
                continue
            all_files.append(fp)

    aux_h5ad = re.compile(r"(?:^|[_\-.])(protein|adt|de_stats|deg_stats|atac)(?:[_\-.]|$)", re.IGNORECASE)
    h5ads = [f for f in all_files if f.name.lower().endswith(".h5ad") and not aux_h5ad.search(f.stem)]
    rdss = [f for f in all_files if f.name.lower().endswith((".rds", ".rds.gz", ".rdata", ".rda")) and not f.name.lower().endswith("meta.rds")]
    non_mat_h5 = re.compile(r"(molecule_info|atac_fragments|peak_bc_matrix|cloupe|vdj)", re.IGNORECASE)
    h5s_all = [f for f in all_files if f.name.lower().endswith(".h5") and not non_mat_h5.search(f.name)]
    h5s_filt = [f for f in h5s_all if "filtered" in f.name.lower()]
    h5s = h5s_filt if h5s_filt else h5s_all
    mtx_bundles = discover_10x_mtx_bundles(all_files)
    meta_files = [f for f in all_files if f.name.lower().endswith((".csv", ".csv.gz", ".tsv", ".tsv.gz", ".txt", ".txt.gz", ".xlsx"))]

    adatas: list[ad.AnnData] = []
    srcs: list[str] = []
    meta_log: list[dict[str, Any]] = []

    if h5ads:
        for f in h5ads:
            a = load_h5ad_memory_safe(f)
            if "raw_sample_id" not in a.obs.columns:
                a.obs["raw_sample_id"] = f.stem
            if "raw_barcode" not in a.obs.columns:
                a.obs["raw_barcode"] = a.obs_names.astype(str)
            adatas.append(a)
            srcs.append(str(f))
    elif rdss:
        if not rscript_bin:
            raise RuntimeError(f"Found .rds in {cohort_id} but Rscript is unavailable.")
        for f in rdss:
            a = load_rds_via_rscript(f, rscript_bin=rscript_bin, tmp_root=tmp_root)
            if "raw_sample_id" not in a.obs.columns:
                a.obs["raw_sample_id"] = re.sub(r"\.(?:rds(?:\.gz)?|rdata|rda)$", "", f.name, flags=re.IGNORECASE)
            adatas.append(a)
            srcs.append(str(f))
    elif mtx_bundles or h5s:
        # Load BOTH mtx_bundles AND non-overlapping h5s (essential for GSE217245: 18 MTX + 9 .h5!)
        seen_gsms: set[str] = set()
        for mtx_f, bc_f, feat_f, stag in mtx_bundles:
            clean_tag = _strip_extract_prefix(stag)
            adatas.append(load_10x_mtx_bundle(mtx_f, bc_f, feat_f, sample_tag=clean_tag))
            srcs.append(str(mtx_f))
            g = extract_gsm_id(mtx_f.name) or extract_gsm_id(clean_tag)
            if g:
                seen_gsms.add(g)
        pre_mc, pre_mg = (500.0, 200) if cohort_id == "GSE228127" else (0.0, 0)
        for f in h5s:
            g = extract_gsm_id(f.name)
            if g and g in seen_gsms:
                continue
            adatas.append(load_10x_h5_sparse(f, sample_tag=_strip_extract_prefix(f.stem), prefilter_min_counts=pre_mc, prefilter_min_genes=pre_mg))
            srcs.append(str(f))
    elif archives and depth < 3:
        with tempfile.TemporaryDirectory(prefix=f"arc_{cohort_id}_", dir=str(tmp_root) if tmp_root else None) as tmpd:
            ext_root = Path(tmpd)
            for idx, arc in enumerate(sorted(archives)):
                arc_tag = re.sub(r"\.(tar\.gz|tgz|tar|zip)$", "", arc.name, flags=re.IGNORECASE)
                sub = ext_root / f"{idx:02d}_{arc_tag}"
                sub.mkdir(parents=True, exist_ok=True)
                safe_extract_archive(arc, sub)
                srcs.append(str(arc))
            sub_ad, sub_srcs, sub_meta = _discover_recursive(ext_root, cohort_id, vocab_set, rscript_bin, alias_map, tmp_root, ex_re, in_re, depth + 1)
            if meta_files:
                sub_ad.obs, outer_log = join_in_dir_metadata(sub_ad.obs, meta_files, cohort_id=cohort_id)
                sub_meta = sub_meta + outer_log
            return sub_ad, srcs + sub_srcs, sub_meta
    else:
        tables = [f for f in all_files if f.name.lower().endswith((".csv.gz", ".tsv.gz", ".txt.gz", ".csv", ".tsv")) and not any(k in f.name.lower() for k in NON_EXPR_KW)]
        for tf in tables:
            try:
                stag = re.sub(r"\.(csv|tsv|txt)(\.gz)?$", "", tf.name, flags=re.IGNORECASE)
                adatas.append(load_delimited_matrix(tf, vocab_set=vocab_set, sample_tag=_strip_extract_prefix(stag), alias_map=alias_map))
                srcs.append(str(tf))
            except Exception as exc:
                print(f"[v3.1_loader] {cohort_id} skipping non-expression {tf.name}: {exc}", file=sys.stderr)

    if not adatas:
        raise FileNotFoundError(f"No readable scRNA-seq matrix found for {cohort_id} under {search_dir}")
    merged = _concat_adatas(adatas)
    if meta_files:
        merged.obs, meta_log = join_in_dir_metadata(merged.obs, meta_files, cohort_id=cohort_id)
    return merged, srcs, meta_log


def discover_and_load_v3_1_cohort(
    cohort_id: str,
    cohort_dir: Path,
    vocab_set: set[str],
    rscript_bin: str | None,
    alias_map: dict[str, str],
    tmp_root: Path | None = None,
) -> tuple[ad.AnnData, list[str], list[dict[str, Any]]]:
    """Unified entry point loading any of the 53 WTA v3.1 cohorts cleanly."""
    if cohort_id == "GSE297676":
        return _load_gse297676_paired_rds(cohort_dir, rscript_bin=rscript_bin, tmp_root=tmp_root)
    if cohort_id == "GSE193736":
        return _load_gse193736_overcite(cohort_dir, vocab_set=vocab_set, alias_map=alias_map, tmp_root=tmp_root)
    if cohort_id in V3_1_LOAD_BOTH_TOPLEVEL_AND_TAR:
        return _load_gse309375_clinical_only(cohort_dir, tmp_root=tmp_root)

    ex_pat = V3_1_FILE_EXCLUDE_REGEX.get(cohort_id)
    in_pat = V3_1_FILE_INCLUDE_REGEX.get(cohort_id)
    ex_re = re.compile(ex_pat, re.IGNORECASE) if ex_pat else None
    in_re = re.compile(in_pat, re.IGNORECASE) if in_pat else None
    return _discover_recursive(cohort_dir, cohort_id, vocab_set, rscript_bin, alias_map, tmp_root, ex_re, in_re, depth=0)
