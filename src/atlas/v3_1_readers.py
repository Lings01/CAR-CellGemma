#!/usr/bin/env python3
"""CAR-CellGemma v3.1 Modular Format Readers (CPU-Only, Zero External Excel Dependencies).

Covers every file layout verified in scratch/v3_1_raw_audit.json:
  - Plain, single-gzipped, and double-gzipped files (maybe_double_gzip_open -> GSE345979)
  - Sparse 10x HDF5 (.h5) with per-file droplet pre-filtering (GSE228127 raw 727K droplets)
  - .rds / .rds.gz / .RData Rscript bridge (Seurat v5 Assay5, v4, SCE, Matrix, paired meta.rds)
  - Memory-safe chunked sparse .h5ad reader (13.23 GiB GSE279945, 1.50 GiB GSE266486)
  - 10x MTX triplets + _cols/_rows (GSE223071) + MatrixMarket .txt.gz (GSE244180) + CRISPR/HTO demux
  - Delimited CSV/TSV/space-separated count tables (GSE224915, GSE192998, GSE274905, GSE294601)
  - Stdlib .xlsx reader (re-exported from v3_1_cohort_specs.read_xlsx_stdlib)
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

from v3_1_cohort_specs import (
    demux_count_matrix_to_calls,
    extract_gsm_id,
    maybe_double_gzip_bytes,
    maybe_double_gzip_open,
    read_xlsx_stdlib,
)

__all__ = [
    "maybe_double_gzip_bytes",
    "maybe_double_gzip_open",
    "read_xlsx_stdlib",
    "demux_count_matrix_to_calls",
    "extract_gsm_id",
    "is_valid_non_html_file",
    "safe_extract_archive",
    "to_csr_float32",
    "detect_expression_scale",
    "dedup_var_names_sum",
    "peek_delim_and_shift",
    "discover_10x_mtx_bundles",
    "load_10x_mtx_bundle",
    "load_10x_h5_sparse",
    "load_rds_via_rscript",
    "load_h5ad_memory_safe",
    "load_delimited_matrix",
]

RDS_EXPORT_RSCRIPT = r"""
suppressPackageStartupMessages({
  library(Matrix)
  library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
in_path <- args[1]
out_dir <- args[2]
meta_rds <- if (length(args) >= 3 && nzchar(args[3])) args[3] else ""
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

load_r_object <- function(p) {
  if (grepl("\\.(rdata|rda)$", tolower(p))) {
    e <- new.env(parent = emptyenv())
    nms <- load(p, envir = e)
    for (nm in nms) {
      x <- get(nm, envir = e)
      if (inherits(x, "Seurat") || inherits(x, "SingleCellExperiment") || inherits(x, "Matrix") || is.matrix(x)) return(x)
    }
    return(get(nms[1], envir = e))
  }
  readRDS(p)
}

extract_one_seurat <- function(sobj) {
  suppressPackageStartupMessages(library(SeuratObject))
  assays_avail <- tryCatch(names(sobj@assays), error = function(e) names(attributes(sobj)$assays))
  assay_use <- if ("RNA" %in% assays_avail) "RNA" else assays_avail[1]
  assay_obj <- tryCatch(sobj@assays[[assay_use]], error = function(e) attributes(sobj)$assays[[assay_use]])
  has_raw <- FALSE; layer_used <- NA; m <- NULL
  if (inherits(assay_obj, "Assay5")) {
    has_v5 <- exists("LayerData", envir = asNamespace("SeuratObject"), mode = "function")
    if (has_v5) {
      assay_obj <- tryCatch(SeuratObject::JoinLayers(assay_obj), error = function(e) assay_obj)
      lvs <- SeuratObject::Layers(assay_obj)
      if ("counts" %in% lvs) { m <- SeuratObject::LayerData(assay_obj, layer = "counts"); has_raw <- TRUE; layer_used <- "counts" }
      else if ("data" %in% lvs) { m <- SeuratObject::LayerData(assay_obj, layer = "data"); layer_used <- "data" }
      else { stop(paste("No counts/data in Assay5:", paste(lvs, collapse=","))) }
    } else {
      a <- attributes(assay_obj); ll <- a$layers; ln <- names(ll)
      cnt <- if ("counts" %in% ln) "counts" else grep("^counts(\\.|$)", ln, value = TRUE)
      dat <- if ("data" %in% ln) "data" else grep("^data(\\.|$)", ln, value = TRUE)
      if (length(cnt) >= 1) { m <- if (length(cnt) == 1) ll[[cnt[1]]] else do.call(cbind, lapply(cnt, function(k) ll[[k]])); has_raw <- TRUE; layer_used <- "Assay5_attr_counts" }
      else if (length(dat) >= 1) { m <- if (length(dat) == 1) ll[[dat[1]]] else do.call(cbind, lapply(dat, function(k) ll[[k]])); layer_used <- "Assay5_attr_data" }
      else { stop("No Assay5 layers") }
      fn <- tryCatch(attributes(a$features)$dimnames[[1]], error = function(e) NULL)
      cn <- tryCatch(attributes(a$cells)$dimnames[[1]], error = function(e) NULL)
      if (!is.null(fn) && length(fn) == nrow(m)) rownames(m) <- fn
      if (!is.null(cn) && length(cn) == ncol(m)) colnames(m) <- cn
    }
  } else {
    mc <- tryCatch(GetAssayData(sobj, assay = assay_use, slot = "counts"), error = function(e) NULL)
    nz <- !is.null(mc) && nrow(mc) > 0 && ncol(mc) > 0 && (if (inherits(mc, "sparseMatrix")) length(mc@x) > 0 else any(mc != 0))
    if (nz) { m <- mc; has_raw <- TRUE; layer_used <- "counts" }
    else { m <- GetAssayData(sobj, assay = assay_use, slot = "data"); layer_used <- "data" }
  }
  md <- tryCatch(sobj@meta.data, error = function(e) attributes(sobj)$meta.data)
  md$cell_barcode <- rownames(md)
  list(mat = m, md = md, has_raw = has_raw, assay_used = assay_use, layer_used = layer_used)
}

obj <- load_r_object(in_path)
info <- list(r_class = paste(class(obj), collapse=","), has_raw_counts = FALSE, assay_used = NA, layer_used = NA, n_genes = 0, n_cells = 0)
mat <- NULL; md <- NULL
if (inherits(obj, "Seurat")) {
  res <- extract_one_seurat(obj); mat <- res$mat; md <- res$md
  info$has_raw_counts <- res$has_raw; info$assay_used <- res$assay_used; info$layer_used <- res$layer_used
} else if (inherits(obj, "SingleCellExperiment")) {
  suppressPackageStartupMessages(library(SingleCellExperiment))
  an <- assayNames(obj)
  if ("counts" %in% an) { mat <- assay(obj, "counts"); info$has_raw_counts <- TRUE; info$layer_used <- "counts" }
  else if ("logcounts" %in% an) { mat <- assay(obj, "logcounts"); info$layer_used <- "logcounts" }
  else { mat <- assay(obj, 1); info$layer_used <- an[1] }
  info$assay_used <- "SingleCellExperiment"; md <- as.data.frame(colData(obj)); md$cell_barcode <- colnames(obj)
} else if (inherits(obj, "Matrix") || is.matrix(obj)) {
  mat <- obj; info$assay_used <- "raw_matrix"; info$layer_used <- "matrix"; info$has_raw_counts <- TRUE
  cn <- colnames(mat); if (is.null(cn)) cn <- paste0("cell_", seq_len(ncol(mat)))
  md <- data.frame(cell_barcode = cn, stringsAsFactors = FALSE)
} else if (is.list(obj) && length(obj) >= 1 && all(vapply(obj, function(x) inherits(x, "Seurat"), logical(1)))) {
  nms <- if (is.null(names(obj))) paste0("elem_", seq_along(obj)) else names(obj)
  parts <- lapply(seq_along(obj), function(i) { r <- extract_one_seurat(obj[[i]]); r$md$raw_sample_id <- nms[i]; r })
  cg <- Reduce(intersect, lapply(parts, function(r) rownames(r$mat)))
  mat <- do.call(cbind, lapply(parts, function(r) r$mat[cg, , drop = FALSE]))
  ac <- unique(unlist(lapply(parts, function(r) colnames(r$md))))
  md <- do.call(rbind, lapply(parts, function(r) { df <- r$md; for (cc in setdiff(ac, colnames(df))) df[[cc]] <- NA; df[, ac, drop = FALSE] }))
  info$has_raw_counts <- all(vapply(parts, function(r) isTRUE(r$has_raw), logical(1)))
  info$assay_used <- "SeuratList"; info$layer_used <- "merged_list"
} else {
  stop(paste("Unsupported R object class:", paste(class(obj), collapse=",")))
}

if (nzchar(meta_rds) && file.exists(meta_rds)) {
  ext_md <- as.data.frame(readRDS(meta_rds), stringsAsFactors = FALSE)
  cn <- colnames(mat)
  id_col <- intersect(c("CellID", "cell_id", "cell_barcode", "barcode"), colnames(ext_md))
  if (length(id_col) >= 1 && all(cn %in% ext_md[[id_col[1]]])) {
    idx <- match(cn, ext_md[[id_col[1]]])
    md <- ext_md[idx, , drop = FALSE]; md$cell_barcode <- cn
  } else if (all(cn %in% rownames(ext_md))) {
    md <- ext_md[cn, , drop = FALSE]; md$cell_barcode <- cn
  } else if (nrow(ext_md) == ncol(mat)) {
    md <- ext_md; md$cell_barcode <- cn
  }
  info$paired_meta_rds <- basename(meta_rds)
}

if (!inherits(mat, "dgCMatrix")) mat <- as(mat, "dgCMatrix")
info$n_genes <- nrow(mat); info$n_cells <- ncol(mat)
for (cc in colnames(md)) {
  if (is.factor(md[[cc]]) || is.character(md[[cc]])) {
    md[[cc]] <- gsub("[\r\n\t]+", " ", as.character(md[[cc]]))
  }
}
writeMM(mat, file = file.path(out_dir, "matrix.mtx"))
writeLines(rownames(mat), con = file.path(out_dir, "features.tsv"))
writeLines(colnames(mat), con = file.path(out_dir, "barcodes.tsv"))
gz_md <- gzfile(file.path(out_dir, "obs_metadata.tsv.gz"), "wt")
write.table(md, file = gz_md, sep = "\t", quote = FALSE, row.names = FALSE, col.names = TRUE)
close(gz_md)
writeLines(toJSON(info, auto_unbox = TRUE, pretty = TRUE), con = file.path(out_dir, "export_info.json"))
"""


def is_valid_non_html_file(path: Path) -> bool:
    """Rejects 0-byte files and HTML/XML error pages before parsing."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with open(path, "rb") as f:
            head = f.read(512)
        low = head.lstrip().lower()
        if low.startswith((b"<!doctype html", b"<html", b"<?xml")):
            return False
        if b"<title>404" in low or b"404 not found" in low or b"403 forbidden" in low:
            return False
        return True
    except OSError:
        return False


def safe_extract_archive(arc: Path, dest: Path) -> None:
    """Safely extracts tar/tar.gz/zip archives blocking path traversal and macOS AppleDouble files."""
    dest_resolved = dest.resolve()
    if arc.name.lower().endswith(".zip"):
        with zipfile.ZipFile(arc, "r") as zf:
            for member in zf.infolist():
                m_path = Path(member.filename)
                if "__MACOSX" in m_path.parts or m_path.name.startswith("._"):
                    continue
                if m_path.is_absolute() or ".." in m_path.parts:
                    raise RuntimeError(f"Unsafe zip member in {arc.name}: {member.filename}")
                if not (dest / m_path).resolve().is_relative_to(dest_resolved):
                    raise RuntimeError(f"Zip traversal blocked in {arc.name}: {member.filename}")
                zf.extract(member, dest)
    else:
        with tarfile.open(arc, "r:*") as tf:
            safe_members = []
            for member in tf.getmembers():
                m_path = Path(member.name)
                if "__MACOSX" in m_path.parts or m_path.name.startswith("._"):
                    continue
                if m_path.is_absolute() or ".." in m_path.parts:
                    raise RuntimeError(f"Unsafe tar member in {arc.name}: {member.name}")
                if member.issym() or member.islnk():
                    continue
                if not (dest / m_path).resolve().is_relative_to(dest_resolved):
                    raise RuntimeError(f"Tar traversal blocked in {arc.name}: {member.name}")
                safe_members.append(member)
            tf.extractall(dest, members=safe_members)


def to_csr_float32(mat: Any) -> sp.csr_matrix:
    if sp.issparse(mat):
        return mat.tocsr().astype(np.float32)
    return sp.csr_matrix(np.asarray(mat, dtype=np.float32))


def detect_expression_scale(X: sp.spmatrix | np.ndarray) -> dict[str, Any]:
    """Detects raw integer counts, linear normalized, log1p, or negative-scaled matrices."""
    nz = np.asarray(X.data, dtype=np.float64) if sp.issparse(X) else np.asarray(X, dtype=np.float64)[np.asarray(X) != 0]
    if nz.size == 0:
        return {"scale": "empty", "is_integer_like": False, "min": 0.0, "max": 0.0, "p99": 0.0}
    min_val, max_val = float(np.min(nz)), float(np.max(nz))
    sample = nz[:: max(1, nz.size // 250_000)]
    p99 = float(np.percentile(sample, 99))
    frac_int = float(np.mean(np.abs(sample - np.round(sample)) < 1e-4))
    is_int = frac_int > 0.995
    if min_val < -1e-4:
        scale = "scaled_negative"
    elif is_int and max_val >= 10.0:
        scale = "raw_counts"
    elif (not is_int) and max_val <= 20.0 and p99 <= 12.0:
        scale = "already_log_normalized"
    elif max_val > 20.0:
        scale = "linear_normalized"
    else:
        scale = "already_log_normalized" if not is_int else "raw_counts"
    return {"scale": scale, "is_integer_like": is_int, "frac_integer": round(frac_int, 4), "min": round(min_val, 4), "max": round(max_val, 4), "p99": round(p99, 4)}


def dedup_var_names_sum(adata: ad.AnnData) -> ad.AnnData:
    """Sums duplicate gene-symbol columns cleanly without suffix-renaming."""
    if not adata.obs.columns.is_unique:
        adata.obs = adata.obs.loc[:, ~adata.obs.columns.duplicated()].copy()
    if not adata.obs_names.is_unique:
        adata.obs_names_make_unique()
    if adata.var_names.is_unique:
        return adata
    raw_names = [str(g) for g in adata.var_names]
    name_to_uid: dict[str, int] = {}
    unique_names, first_pos, dst_cols = [], [], []
    for col_i, g in enumerate(raw_names):
        uid = name_to_uid.get(g)
        if uid is None:
            uid = len(unique_names)
            name_to_uid[g] = uid
            unique_names.append(g)
            first_pos.append(col_i)
        dst_cols.append(uid)
    X_csr = to_csr_float32(adata.X)
    proj = sp.csr_matrix((np.ones(len(raw_names), dtype=np.float32), (np.arange(len(raw_names)), dst_cols)), shape=(len(raw_names), len(unique_names)), dtype=np.float32)
    if detect_expression_scale(X_csr)["scale"] == "already_log_normalized":
        X_lin = X_csr.copy()
        X_lin.data = np.expm1(np.clip(X_lin.data, 0.0, 15.0))
        X_new = (X_lin @ proj).tocsr().astype(np.float32)
        X_new.data = np.log1p(np.maximum(X_new.data, 0.0))
    else:
        X_new = (X_csr @ proj).tocsr().astype(np.float32)
    new_var = adata.var.iloc[first_pos].copy()
    new_var.index = pd.Index(unique_names, name="gene_symbol")
    out = ad.AnnData(X=X_new, obs=adata.obs.copy(), var=new_var)
    out.uns = dict(adata.uns)
    return out


def peek_delim_and_shift(mf: Path) -> tuple[str, bool]:
    """Detects delimiter and R write.table shifted headers (handles double-gzipped files too)."""
    with maybe_double_gzip_open(mf, "rt") as fh:
        l0 = fh.readline().rstrip("\r\n")
        l1 = fh.readline().rstrip("\r\n")
    if "\t" in l0:
        sep = "\t"
        n0 = len(next(csv.reader([l0], delimiter="\t"), []))
        n1 = len(next(csv.reader([l1], delimiter="\t"), [])) if l1 else 0
    elif "," in l0:
        sep = ","
        n0 = len(next(csv.reader([l0], delimiter=","), []))
        n1 = len(next(csv.reader([l1], delimiter=","), [])) if l1 else 0
    else:
        sep = r"\s+"
        try:
            n0, n1 = len(shlex.split(l0)), (len(shlex.split(l1)) if l1 else 0)
        except ValueError:
            n0, n1 = len(l0.split()), (len(l1.split()) if l1 else 0)
    return sep, bool(l1 and n0 > 0 and n1 == n0 + 1)


def _is_matrix_market_file(path: Path) -> bool:
    try:
        raw = path.read_bytes()[:4096]
        depth = 0
        while len(raw) >= 2 and raw[:2] == b"\x1f\x8b" and depth < 4:
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
                raw = gz.read(256)
            depth += 1
        return raw.lstrip().startswith(b"%%MatrixMarket")
    except Exception:
        return False


def _norm_sep(s: str) -> str:
    return re.sub(r"[\-_.\s]+", "_", s.lower()).strip("_")


def discover_10x_mtx_bundles(all_files: list[Path]) -> list[tuple[Path, Path, Path, str]]:
    """Discovers 10x MTX, _cols/_rows (GSE223071), MatrixMarket .txt.gz (GSE244180), and separator-mismatched (GSE278612) bundles."""
    bundles: list[tuple[Path, Path, Path, str]] = []
    mtx_pat = re.compile(r"(?:raw_umis?|raw_counts|rna_counts|matrix|counts|umi|expr)?\.(?:mtx|txt)(?:\.gz)?$", re.IGNORECASE)
    mtx_files = [
        f for f in all_files
        if is_valid_non_html_file(f)
        and (
            f.name.lower().endswith((".mtx", ".mtx.gz"))
            or (f.name.lower().endswith((".txt", ".txt.gz")) and "counts" in f.name.lower() and _is_matrix_market_file(f))
        )
    ]
    by_parent: dict[Path, list[Path]] = {}
    for f in all_files:
        by_parent.setdefault(f.parent, []).append(f)

    for mtx_f in sorted(mtx_files):
        if re.search(r"(?:^|[_\-.])(adt|hto|antibody|protein|cite|vdj|atac|peaks?)(?:[_\-.]|$)", mtx_f.name, re.IGNORECASE):
            continue
        parent = mtx_f.parent
        siblings = by_parent.get(parent, [])
        sib_low = {s.name.lower(): s for s in siblings}
        stem_no_ext = re.sub(r"\.(?:mtx|txt)(?:\.gz)?$", "", mtx_f.name, flags=re.IGNORECASE)
        prefix = mtx_pat.sub("", mtx_f.name)
        pref_low = prefix.lower()
        gsm = extract_gsm_id(mtx_f.name)

        def _find_partner(suffixes: tuple[str, ...], fallback_re: str) -> Path | None:
            for suf in suffixes:
                for bp in (pref_low, stem_no_ext.lower()):
                    for cand in (f"{bp}{suf}", f"{bp}_{suf}" if bp and not bp.endswith(("_", "-", ".")) else ""):
                        if cand and cand in sib_low:
                            return sib_low[cand]
            # Separator-normalized prefix match (catches GSE278612 nt_KO_matrix vs nt-KO-features!)
            norm_pref = _norm_sep(prefix)
            for s in siblings:
                if s == mtx_f or not re.search(fallback_re, s.name, re.IGNORECASE):
                    continue
                s_base = re.sub(fallback_re, "", s.name, flags=re.IGNORECASE)
                if norm_pref and _norm_sep(s_base) == norm_pref:
                    return s
            # GSM-level sibling fallback (unique partner sharing exact GSM ID)
            if gsm:
                gsm_cands = [s for s in siblings if s != mtx_f and extract_gsm_id(s.name) == gsm and re.search(fallback_re, s.name, re.IGNORECASE)]
                if len(gsm_cands) == 1:
                    return gsm_cands[0]
            if not pref_low or len(mtx_files) == 1:
                cands = [s for s in siblings if s != mtx_f and re.search(fallback_re, s.name, re.IGNORECASE)]
                if len(cands) == 1:
                    return cands[0]
            return None

        bc_file = _find_partner(
            ("barcodes.tsv.gz", "barcodes.tsv", "barcodes.txt.gz", "barcodes.txt", "barcodes.csv.gz", "cols.tsv.gz", "cols.tsv", "cellmeta.txt.gz"),
            r"(?:barcodes|cells(?:_colnames)?|cols|cellmeta)\.(?:tsv|txt|csv)(?:\.gz)?$",
        )
        feat_file = _find_partner(
            ("features.tsv.gz", "features.tsv", "genes.tsv.gz", "genes.tsv", "rows.tsv.gz", "rows.tsv", "genenames.txt.gz", "features.txt.gz", "genes.txt.gz"),
            r"(?:features(?:_rownames)?|genes|rows|genenames)\.(?:tsv|txt|csv)(?:\.gz)?$",
        )
        if bc_file is not None and feat_file is not None:
            generic = {
                "filtered_feature_bc_matrix",
                "raw_feature_bc_matrix",
                "sample_filtered_feature_bc_matrix",
                "sample_raw_feature_bc_matrix",
                "outs",
                "hg38",
                "grch38",
                "matrix",
                "gex",
                "rna",
            }
            tag = prefix.rstrip("_-.")
            if not tag:
                cur = parent
                while cur.name.lower() in generic and cur.parent != cur:
                    cur = cur.parent
                tag = cur.name
            bundles.append((mtx_f, bc_file, feat_file, tag))
    return bundles


def _extract_non_gex_and_car_flags(X: sp.csr_matrix, feat_names: list[str], feat_ids: list[str], feat_types: list[str] | None) -> tuple[sp.csr_matrix, list[str], dict[str, Any]]:
    """Extracts CRISPR Guide Capture, HTO/Hashtag demux calls, and CAR transgene expression before GEX subsetting."""
    extra_obs: dict[str, Any] = {}
    car_idx = [i for i, (fn, fi) in enumerate(zip(feat_names, feat_ids)) if re.match(r"^(?:cartlenti|car_?mrna|car_?transgene|axi-?cel|tisa-?cel|cd19-?car|bcma-?car|il13-?car)$", fn.strip(), re.IGNORECASE) or re.match(r"^cartlenti$", fi.strip(), re.IGNORECASE)]
    if car_idx:
        extra_obs["_car_feature_umi"] = np.asarray(X[:, car_idx].sum(axis=1)).ravel().astype(np.float32)

    if feat_types is None:
        return X, feat_names, extra_obs

    ft_low = [str(ft).strip().lower() for ft in feat_types]
    crispr_idx = [i for i, ft in enumerate(ft_low) if "crispr" in ft or "guide" in ft]
    if len(crispr_idx) >= 2:
        g_mat = X[:, crispr_idx].toarray().astype(np.float32)
        g_lbls = [feat_names[i] or feat_ids[i] for i in crispr_idx]
        extra_obs["_crispr_guide_call"] = demux_count_matrix_to_calls(g_mat, g_lbls, min_umi=3.0, min_frac=0.70, min_ratio_top2=2.0)

    hto_pat = re.compile(r"(?:hash(?:tag)?(?:[_\-\s]?sample)?[_\-\s]?\d+|hto[_\-]?\d+|totalseq[_\-]?[bc]0*(?:25\d|26\d)|totalseq.*hashtag|\bch\s*0*\d+\b|\bbc\d+\b|sampletag\d+)", re.IGNORECASE)
    hto_idx, hto_lbls = [], []
    for i, ft in enumerate(ft_low):
        if ft == "gene expression" or i in crispr_idx:
            continue
        c0, c1 = feat_ids[i].strip(), feat_names[i].strip()
        if "multiplexing" in ft or hto_pat.search(c0) or hto_pat.search(c1):
            if c1 and re.match(r"^(?:hash|hto|bc)\d+$", c1, re.IGNORECASE) and c0 and hto_pat.search(c0) and len(c0) > len(c1):
                lbl = c0
            elif c1 and (hto_pat.search(c1) or not hto_pat.search(c0)):
                lbl = c1
            else:
                lbl = c0 or c1
            hto_idx.append(i)
            hto_lbls.append(lbl)
    if len(hto_idx) >= 2:
        h_mat = X[:, hto_idx].toarray().astype(np.float32)
        h_tot = h_mat.sum(axis=1)
        if h_tot.size > 0 and float(np.median(h_tot)) < 8.0 and float(np.percentile(h_tot, 90)) < 15.0:
            extra_obs["_hto_call"] = demux_count_matrix_to_calls(h_mat, hto_lbls, min_umi=2.0, min_frac=0.75, min_ratio_top2=2.0)
        else:
            extra_obs["_hto_call"] = demux_count_matrix_to_calls(h_mat, hto_lbls, min_umi=10.0, min_frac=0.60, min_ratio_top2=2.0)

    if any(ft == "gene expression" for ft in ft_low):
        gex_mask = np.array([ft == "gene expression" for ft in ft_low], dtype=bool)
        X = X[:, gex_mask]
        feat_names = [g for g, keep in zip(feat_names, gex_mask) if keep]
    return X, feat_names, extra_obs


def _read_lines_auto(path: Path) -> list[str]:
    with maybe_double_gzip_open(path, "rt") as fh:
        return [ln.rstrip("\r\n") for ln in fh if ln.strip()]


def load_10x_mtx_bundle(
    mtx_file: Path,
    bc_file: Path,
    feat_file: Path,
    sample_tag: str,
    prefilter_min_counts: float = 0.0,
    prefilter_min_genes: int = 0,
) -> ad.AnnData:
    """Loads 10x MTX (plain/gzip/double-gzip), handles _cols/_rows & GSE244180 cellMeta barcodes, demuxes guides/HTOs."""
    mtx_bytes = maybe_double_gzip_bytes(mtx_file)
    mat = scipy.io.mmread(io.BytesIO(mtx_bytes))
    X = mat.T.tocsr().astype(np.float32)

    # Barcodes (also supports GSE244180_cellMeta.txt.gz where row index holds barcodes)
    meta_from_bc: pd.DataFrame | None = None
    if "cellmeta" in bc_file.name.lower():
        sep_m, shifted_m = peek_delim_and_shift(bc_file)
        with maybe_double_gzip_open(bc_file, "rt") as fh:
            meta_from_bc = pd.read_csv(fh, sep=sep_m, index_col=0 if shifted_m else None, low_memory=False)
        barcodes = meta_from_bc.index.astype(str).str.strip().tolist() if shifted_m else meta_from_bc.iloc[:, 0].astype(str).str.strip().tolist()
    else:
        bc_lines = _read_lines_auto(bc_file)
        bc_sep = "," if ".csv" in bc_file.name.lower() else "\t"
        barcodes = [ln.split(bc_sep)[0].strip().strip('"') for ln in bc_lines]
        if len(barcodes) == X.shape[0] + 1 and barcodes[0].lower() in ("barcode", "barcodes", "col", "cell", "cells", "cell_id", "x", "v1"):
            barcodes = barcodes[1:]

    feat_lines = _read_lines_auto(feat_file)
    feat_sep = "\t" if (feat_lines and "\t" in feat_lines[0]) else ("," if ".csv" in feat_file.name.lower() else None)
    rows_split = [ln.split(feat_sep) if feat_sep else ln.split() for ln in feat_lines]
    if len(rows_split) == X.shape[1] + 1 and rows_split[0][0].strip().strip('"').lower() in ("row", "gene", "genes", "gene_id", "feature", "features", "symbol", "x", "v1"):
        rows_split = rows_split[1:]
    feat_ids = [r[0].strip().strip('"') for r in rows_split]
    feat_names = [(r[1].strip().strip('"') if len(r) >= 2 and r[1].strip() else r[0].strip().strip('"')) for r in rows_split]
    feat_types = [r[2].strip().strip('"') for r in rows_split] if (rows_split and len(rows_split[0]) >= 3) else None

    if X.shape[0] != len(barcodes) and X.shape[1] == len(barcodes):
        X = X.T.tocsr()
    if X.shape[0] != len(barcodes) or X.shape[1] != len(feat_names):
        raise ValueError(f"MTX shape mismatch in {mtx_file.name}: X={X.shape}, bc={len(barcodes)}, feat={len(feat_names)}")

    # Auto droplet prefilter for raw unfiltered >150K droplet MTX (e.g., GSE345979_Cema_cel_Lot1_AP 662,101 cols)
    eff_mc, eff_mg = float(prefilter_min_counts), int(prefilter_min_genes)
    if eff_mc <= 0 and eff_mg <= 0 and X.shape[0] > 150_000:
        row_umi = np.asarray(X.sum(axis=1)).ravel()
        if float(np.mean(row_umi < 200.0)) > 0.50:
            eff_mc, eff_mg = 500.0, 200
    if eff_mc > 0 or eff_mg > 0:
        gex_cols = np.array([str(ft).strip().lower() == "gene expression" for ft in feat_types], dtype=bool) if feat_types else np.ones(X.shape[1], dtype=bool)
        Xg = X[:, gex_cols] if gex_cols.any() else X
        keep = (np.asarray(Xg.sum(axis=1)).ravel() >= eff_mc) & (np.asarray((Xg > 0).sum(axis=1)).ravel() >= eff_mg)
        X = X[keep, :]
        barcodes = [b for b, k in zip(barcodes, keep) if k]
        if meta_from_bc is not None:
            meta_from_bc = meta_from_bc.iloc[np.where(keep)[0]].copy()

    X, gex_names, extra_obs = _extract_non_gex_and_car_flags(X, feat_names, feat_ids, feat_types)
    obs = pd.DataFrame(index=pd.Index([f"{sample_tag}_{b}" for b in barcodes], name="cell_id"))
    obs["raw_sample_id"] = sample_tag
    obs["raw_barcode"] = barcodes
    if meta_from_bc is not None and len(meta_from_bc) == len(obs):
        for c in meta_from_bc.columns:
            obs[str(c).strip()] = meta_from_bc[c].to_numpy()
    for k, v in extra_obs.items():
        obs[k] = v
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=pd.Index(gex_names, name="gene_symbol")))
    adata.uns["_loader_has_raw_counts_hint"] = True
    return adata


def load_10x_h5_sparse(
    path: Path,
    sample_tag: str,
    prefilter_min_counts: float = 0.0,
    prefilter_min_genes: int = 0,
    gex_only: bool = True,
) -> ad.AnnData:
    """Sparse 10x HDF5 (.h5) loader with per-file droplet pre-filtering (e.g., raw GSE228127 727K droplets)."""
    def _dec(arr: Any) -> list[str]:
        return [x.decode("utf-8", errors="replace") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr]

    with h5py.File(path, "r") as f:
        if "matrix" in f:
            grp = f["matrix"]
            data = grp["data"][:].astype(np.float32)
            indices = grp["indices"][:].astype(np.int32)
            indptr = grp["indptr"][:].astype(np.int64)
            shape = tuple(int(v) for v in grp["shape"][:])
            barcodes = _dec(grp["barcodes"][:])
            fgrp = grp["features"]
            feat_names = _dec(fgrp["name"][:]) if "name" in fgrp else _dec(fgrp["id"][:])
            feat_ids = _dec(fgrp["id"][:]) if "id" in fgrp else list(feat_names)
            feat_types = _dec(fgrp["feature_type"][:]) if "feature_type" in fgrp else None
        else:
            gk = next(iter(f.keys()))
            grp = f[gk]
            data = grp["data"][:].astype(np.float32)
            indices = grp["indices"][:].astype(np.int32)
            indptr = grp["indptr"][:].astype(np.int64)
            shape = tuple(int(v) for v in grp["shape"][:])
            barcodes = _dec(grp["barcodes"][:])
            feat_names = _dec(grp["gene_names"][:]) if "gene_names" in grp else _dec(grp["genes"][:])
            feat_ids = _dec(grp["genes"][:]) if "genes" in grp else list(feat_names)
            feat_types = None

    n_genes, n_cells = shape[0], shape[1]
    if len(indptr) == n_cells + 1:
        X = sp.csr_matrix((data, indices, indptr), shape=(n_cells, n_genes), dtype=np.float32)
    else:
        X = sp.csc_matrix((data, indices, indptr), shape=(n_genes, n_cells), dtype=np.float32).T.tocsr()

    if prefilter_min_counts > 0 or prefilter_min_genes > 0:
        if feat_types and any(str(ft).strip().lower() == "gene expression" for ft in feat_types):
            gex_cols = np.array([str(ft).strip().lower() == "gene expression" for ft in feat_types], dtype=bool)
            Xg = X[:, gex_cols]
        else:
            Xg = X
        keep = (np.asarray(Xg.sum(axis=1)).ravel() >= prefilter_min_counts) & (np.asarray((Xg > 0).sum(axis=1)).ravel() >= prefilter_min_genes)
        X = X[keep, :]
        barcodes = [b for b, k in zip(barcodes, keep) if k]

    if gex_only:
        X, feat_names, extra_obs = _extract_non_gex_and_car_flags(X, feat_names, feat_ids, feat_types)
    else:
        extra_obs = {}

    obs = pd.DataFrame(index=pd.Index([f"{sample_tag}_{b}" for b in barcodes], name="cell_id"))
    obs["raw_sample_id"] = sample_tag
    obs["raw_barcode"] = barcodes
    for k, v in extra_obs.items():
        obs[k] = v
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=pd.Index(feat_names, name="gene_symbol")))
    adata.uns["_loader_has_raw_counts_hint"] = True
    return dedup_var_names_sum(adata)


def load_rds_via_rscript(
    rds_path: Path,
    rscript_bin: str,
    tmp_root: Path | None = None,
    paired_meta_rds: Path | None = None,
    timeout: int = 3600,
) -> ad.AnnData:
    """Exports .rds/.rds.gz/.RData (Seurat v4/v5, SCE, Matrix, paired meta.rds) to sparse MTX + obs TSV -> AnnData."""
    if tmp_root is not None:
        tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rds_v31_", dir=str(tmp_root) if tmp_root else None) as tmpd:
        tmp_path = Path(tmpd)
        eff_rds = rds_path
        if rds_path.name.lower().endswith(".rds.gz"):
            eff_rds = tmp_path / rds_path.name[:-3]
            with gzip.open(rds_path, "rb") as gi, open(eff_rds, "wb") as go:
                shutil.copyfileobj(gi, go, length=4 * 1024 * 1024)
        r_file = tmp_path / "export_v31.R"
        r_file.write_text(RDS_EXPORT_RSCRIPT, encoding="utf-8")
        out_dir = tmp_path / "out"
        cmd = [rscript_bin, str(r_file), str(eff_rds), str(out_dir), str(paired_meta_rds) if paired_meta_rds else ""]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Rscript export failed for {rds_path.name} (rc={proc.returncode}): {proc.stderr.strip()[-600:]}")
        info = json.loads((out_dir / "export_info.json").read_text(encoding="utf-8"))
        mat = scipy.io.mmread(str(out_dir / "matrix.mtx")).T.tocsr().astype(np.float32)
        genes = (out_dir / "features.tsv").read_text(encoding="utf-8").splitlines()
        barcodes = (out_dir / "barcodes.tsv").read_text(encoding="utf-8").splitlines()
        obs = pd.read_csv(out_dir / "obs_metadata.tsv.gz", sep="\t", low_memory=False)
        obs.index = pd.Index(barcodes, name="cell_id") if len(obs) == len(barcodes) else pd.Index(barcodes, name="cell_id")
        if len(obs) != len(barcodes):
            obs = pd.DataFrame(index=pd.Index(barcodes, name="cell_id"))
        if "raw_barcode" not in obs.columns:
            obs["raw_barcode"] = barcodes
        adata = ad.AnnData(X=mat, obs=obs, var=pd.DataFrame(index=pd.Index(genes, name="gene_symbol")))
        adata.uns["_loader_has_raw_counts_hint"] = bool(info.get("has_raw_counts", False))
        adata.uns["_rds_export_info"] = info
        return dedup_var_names_sum(adata)


def _read_h5_matrix_chunked(obj: Any, chunk_size: int = 25_000, sample_rows: int | None = None) -> sp.csr_matrix:
    """Reads an HDF5 CSR/CSC group or dense dataset directly via h5py into float32 CSR (scipy-version-proof)."""
    if isinstance(obj, h5py.Dataset):
        n_rows = min(int(obj.shape[0]), sample_rows) if sample_rows else int(obj.shape[0])
        chunks = [sp.csr_matrix(np.asarray(obj[s : min(n_rows, s + chunk_size)], dtype=np.float32)) for s in range(0, n_rows, chunk_size)]
        return sp.vstack(chunks, format="csr") if len(chunks) > 1 else (chunks[0] if chunks else sp.csr_matrix((0, int(obj.shape[1])), dtype=np.float32))
    enc = str(obj.attrs.get("encoding-type", obj.attrs.get("h5sparse_format", "csr_matrix"))).lower()
    shape = tuple(int(v) for v in obj.attrs["shape"])
    n_obs, n_vars = shape[0], shape[1]
    indptr = obj["indptr"][:]
    if "csc" in enc:
        data = obj["data"][:].astype(np.float32, copy=False)
        indices = obj["indices"][:].astype(np.int32, copy=False)
        m = sp.csc_matrix((data, indices, indptr), shape=(n_obs, n_vars), dtype=np.float32).tocsr()
        return m[:sample_rows] if sample_rows else m
    n_rows = min(n_obs, sample_rows) if sample_rows else n_obs
    chunks = []
    for s in range(0, n_rows, chunk_size):
        e = min(n_rows, s + chunk_size)
        p0, p1 = int(indptr[s]), int(indptr[e])
        data = obj["data"][p0:p1].astype(np.float32, copy=False)
        indices = obj["indices"][p0:p1].astype(np.int32, copy=False)
        sub_ptr = (indptr[s : e + 1] - p0).astype(np.int64)
        chunks.append(sp.csr_matrix((data, indices, sub_ptr), shape=(e - s, n_vars), dtype=np.float32))
    return sp.vstack(chunks, format="csr") if len(chunks) > 1 else (chunks[0] if chunks else sp.csr_matrix((0, n_vars), dtype=np.float32))


def load_h5ad_memory_safe(path: Path, chunk_size: int = 25_000) -> ad.AnnData:
    """Memory-safe sparse chunked .h5ad loader via direct h5py CSR slicing (handles 13.23 GiB GSE279945)."""
    with h5py.File(path, "r") as hf:
        source_mode, has_raw_hint, target_obj = "X", False, hf["X"]
        if "layers" in hf and "counts" in hf["layers"]:
            if detect_expression_scale(_read_h5_matrix_chunked(hf["layers"]["counts"], sample_rows=2000))["scale"] == "raw_counts":
                source_mode, has_raw_hint, target_obj = "layers_counts", True, hf["layers"]["counts"]
        if source_mode == "X":
            sc_x = detect_expression_scale(_read_h5_matrix_chunked(hf["X"], sample_rows=2000))
            if sc_x["scale"] == "raw_counts":
                has_raw_hint = True
            elif "raw" in hf and "X" in hf["raw"]:
                if detect_expression_scale(_read_h5_matrix_chunked(hf["raw"]["X"], sample_rows=2000))["scale"] == "raw_counts":
                    source_mode, has_raw_hint, target_obj = "raw_X", True, hf["raw"]["X"]
        X_csr = _read_h5_matrix_chunked(target_obj, chunk_size=chunk_size)

    bk = ad.read_h5ad(path, backed="r")
    try:
        obs = bk.obs.copy()
        var = bk.raw.var.copy() if (source_mode == "raw_X" and bk.raw is not None) else bk.var.copy()
    finally:
        bk.file.close()

    adata = ad.AnnData(X=X_csr, obs=obs, var=var)
    adata.uns["_loader_has_raw_counts_hint"] = has_raw_hint
    adata.uns["_h5ad_source_mode"] = source_mode
    return dedup_var_names_sum(adata)


def load_delimited_matrix(
    path: Path,
    vocab_set: set[str],
    sample_tag: str,
    alias_map: dict[str, str] | None = None,
) -> ad.AnnData:
    """Loads delimited (CSV/TSV/whitespace, single/double-gzipped) expression matrices into float32 CSR AnnData."""
    sep, _ = peek_delim_and_shift(path)
    with maybe_double_gzip_open(path, "rt") as fh:
        df = pd.read_csv(fh, sep=sep, index_col=0, low_memory=False)
    amap = alias_map or {}

    def _canon(g: str) -> str:
        u = str(g).strip().upper()
        u = u.split(".", 1)[0] if u.startswith("ENSG") and "." in u else u
        return amap.get(u, u)

    num_df = df.select_dtypes(include=[np.number])
    if num_df.empty:
        raise ValueError(f"No numeric matrix columns in {path.name}")
    row_hits = sum(1 for r in num_df.index.astype(str)[:500] if _canon(r) in vocab_set)
    col_hits = sum(1 for c in num_df.columns.astype(str)[:500] if _canon(c) in vocab_set)
    if row_hits == 0 and col_hits == 0:
        raise ValueError(f"Table {path.name} has 0 human gene vocabulary matches (non-expression table).")
    if row_hits >= col_hits:
        num_df = num_df.T
    X = sp.csr_matrix(num_df.to_numpy(dtype=np.float32))
    cids = [str(c).strip().strip('"') for c in num_df.index]
    obs = pd.DataFrame(index=pd.Index([f"{sample_tag}_{c}" if not c.startswith(sample_tag) else c for c in cids], name="cell_id"))
    obs["raw_sample_id"] = sample_tag
    obs["raw_barcode"] = cids
    var = pd.DataFrame(index=pd.Index([str(g).strip().strip('"') for g in num_df.columns], name="gene_symbol"))
    return dedup_var_names_sum(ad.AnnData(X=X, obs=obs, var=var))
