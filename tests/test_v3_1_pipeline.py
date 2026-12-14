#!/usr/bin/env python3
"""Synthetic Unit & End-to-End Verification Suite for CAR-CellGemma v3.1 Pipeline.

Verifies:
  1. Double-gzipped files (GSE345979_Cema_cel_Lot1_AP) & stdlib .xlsx (zero openpyxl)
  2. Sparse 10x .h5 droplet pre-filtering (GSE228127 raw unfiltered droplets)
  3. Memory-safe chunked .h5ad reader (GSE279945 float64 -> float32 CSR)
  4. 10x MTX bundle discovery (separator-mismatched GSE278612, _cols/_rows GSE223071, MatrixMarket .txt.gz GSE244180)
  5. Rscript bridge (.rds dgCMatrix + paired meta.rds -> GSE297676 57 Moffitt pts; Seurat/Matrix) when Rscript exists
  6. Rule 0 hard write-protection guard against v1/v2/v3 paths (allowing v3_1)
  7. All 14 forensic catches (#229/#231/#232): GSE314616 quarantine, GSE297676 Moffitt loco_group,
     GSE345979 double-gzip & no RAW.tar double-count, GSE228127 prefilter, GSE266486 B_ALL/tisa-cel/4-1BBz,
     GSE306092 ex_vivo_spheroid, GSE296419 P1D0 baseline MIL exclusion, GSE309375 clinical APH*/BM* only,
     GSE322796 healthy normal volunteers, GSE217245 TCE vs CAR-T + CART_5/P1759 overlap flag,
     GSE324824 MS CD19 CAR-T CARTLenti + prior-DMT guard, GSE295634 decitabine CART_EM/dCART_EM pairs,
     GSE311890 single harmony RDS include inside RAW.tar, GSE279945 chunked h5ad, plus GSE218985 dual-polarity!
  8. Full 02_harmonize_v3_1_new54.py CLI run: v2 symlinks, manifest JSON, clinical patient_id dump JSON.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import scipy.io
import scipy.sparse as sp


def _make_synthetic_xlsx(path: Path, rows: list[list[str]] | None = None) -> None:
    """Writes a minimal valid OOXML .xlsx file using pure stdlib zipfile."""
    from xml.sax.saxutils import escape

    rows = rows or [["Library", "Patient"], ["F04857", "UPN-514"]]
    strings: list[str] = []
    s_idx: dict[str, int] = {}

    def _sid(val: str) -> int:
        if val not in s_idx:
            s_idx[val] = len(strings)
            strings.append(val)
        return s_idx[val]

    row_xml = []
    for r_i, row in enumerate(rows, 1):
        cells = []
        for c_i, val in enumerate(row):
            col = chr(ord("A") + c_i)
            cells.append(f'<c r="{col}{r_i}" t="s"><v>{_sid(str(val))}</v></c>')
        row_xml.append(f'<row r="{r_i}">{"".join(cells)}</row>')
    si_xml = "".join(f"<si><t>{escape(s)}</t></si>" for s in strings)
    shared = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="{len(strings)}" uniqueCount="{len(strings)}">'
        f"{si_xml}</sst>"
    )
    sheet = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
        f'{"".join(row_xml)}</sheetData></worksheet>'
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/sharedStrings.xml", shared)
        zf.writestr("xl/worksheets/sheet1.xml", sheet)


def _write_10x_h5(path: Path, counts_cells_x_genes: np.ndarray, barcodes: list[str], genes: list[str], ftypes: list[str] | None = None) -> None:
    import h5py

    csc = sp.csc_matrix(counts_cells_x_genes.T, dtype=np.int32)
    with h5py.File(path, "w") as f:
        g = f.create_group("matrix")
        g.create_dataset("data", data=csc.data)
        g.create_dataset("indices", data=csc.indices)
        g.create_dataset("indptr", data=csc.indptr)
        g.create_dataset("shape", data=np.array(csc.shape, dtype=np.int64))
        g.create_dataset("barcodes", data=np.array([b.encode() for b in barcodes]))
        fg = g.create_group("features")
        fg.create_dataset("id", data=np.array([x.encode() for x in genes]))
        fg.create_dataset("name", data=np.array([x.encode() for x in genes]))
        ft = ftypes or (["Gene Expression"] * len(genes))
        fg.create_dataset("feature_type", data=np.array([x.encode() for x in ft]))


def _write_mtx_triplet(
    out_dir: Path,
    prefix: str,
    counts_cells_x_genes: np.ndarray,
    barcodes: list[str],
    genes: list[str],
    double_gzip_bc_feat: bool = False,
    ftypes: list[str] | None = None,
    feat_prefix: str | None = None,
) -> None:
    coo = sp.coo_matrix(counts_cells_x_genes.T, dtype=np.int32)
    buf = io.BytesIO()
    scipy.io.mmwrite(buf, coo)
    (out_dir / f"{prefix}matrix.mtx.gz").write_bytes(gzip.compress(buf.getvalue()))
    bc_raw = ("\n".join(barcodes) + "\n").encode()
    ft = ftypes or (["Gene Expression"] * len(genes))
    feat_raw = ("\n".join(f"ENSG{i:011d}\t{g}\t{t}" for i, (g, t) in enumerate(zip(genes, ft))) + "\n").encode()
    bc_gz = gzip.compress(bc_raw)
    feat_gz = gzip.compress(feat_raw)
    if double_gzip_bc_feat:
        bc_gz = gzip.compress(bc_gz)
        feat_gz = gzip.compress(feat_gz)
    (out_dir / f"{prefix}barcodes.tsv.gz").write_bytes(bc_gz)
    fp = feat_prefix if feat_prefix is not None else prefix
    (out_dir / f"{fp}features.tsv.gz").write_bytes(feat_gz)


def test_core_stdlib_and_specs() -> None:
    """Runs even without pandas/anndata (verifies gzip, demux, GSM maps, and static forensic specs)."""
    from v3_1_cohort_specs import (
        V3_1_CLINICAL_METADATA_OVERRIDES,
        V3_1_FILE_EXCLUDE_REGEX,
        V3_1_FILE_INCLUDE_REGEX,
        V3_1_LOCO_GROUP_MAP,
        V3_1_QUARANTINED_COHORTS,
        demux_count_matrix_to_calls,
        infer_v3_1_donor_from_sample,
        infer_v3_1_sample_perturbation,
        maybe_double_gzip_open,
    )

    assert "GSE314616" in V3_1_QUARANTINED_COHORTS
    assert V3_1_CLINICAL_METADATA_OVERRIDES["GSE266486"]["disease"] == "B_ALL"
    assert V3_1_CLINICAL_METADATA_OVERRIDES["GSE266486"]["costim_domain"] == "4-1BBz"
    assert V3_1_LOCO_GROUP_MAP["GSE297676"] == "moffitt_jitc2025_yu"
    assert "RAW\\.tar" in V3_1_FILE_EXCLUDE_REGEX["GSE345979"]
    assert "seurat_9p_TCR_harmony" in V3_1_FILE_INCLUDE_REGEX["GSE311890"]

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "double.tsv.gz"
        p.write_bytes(gzip.compress(gzip.compress(b"AAACCTG-1\nAAACCTG-2\n")))
        with maybe_double_gzip_open(p, "rt") as fh:
            lines = fh.read().splitlines()
        assert lines == ["AAACCTG-1", "AAACCTG-2"]

    calls = demux_count_matrix_to_calls(np.array([[25.0, 1.0], [10.0, 9.0], [1.0, 0.0]], dtype=np.float32), ["LTBR", "tNGFR"])
    assert calls == ["LTBR", "MULTI_GUIDE", "UNKNOWN"]
    assert infer_v3_1_sample_perturbation("GSM10186867_NK-cells_SampleTag02_hs", "GSE354023", "drug")[0] == "VTP-50469"
    assert infer_v3_1_donor_from_sample("GSM6710033_CART_5_P1759", "GSE217245") == "CART_5"
    print("[TEST] PASS: core stdlib + double-gzip + demux + cohort specs")


def test_full_pipeline_synthetic() -> None:
    """Full end-to-end synthetic verification of readers, all 14 forensic rules, Rule 0, symlinks, manifest & dump."""
    import anndata as ad
    import pandas as pd

    from v3_1_cohort_loaders import discover_and_load_v3_1_cohort
    from v3_1_cohort_specs import read_xlsx_stdlib
    from v3_1_forensics import HGNC_ALIASES, align_and_standardize_v3_1
    from v3_1_readers import load_10x_h5_sparse, load_h5ad_memory_safe, load_rds_via_rscript

    # Import Rule 0 guard & CLI runner from 02_harmonize_v3_1_new54.py
    import importlib.util

    spec = importlib.util.spec_from_file_location("harm_v31", SCRIPT_DIR / "02_harmonize_v3_1_new54.py")
    harm_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(harm_mod)

    # 1. Rule 0 write-protection guard
    for bad in ("./workspace/data/processed", "./workspace/v2/data/processed", "./workspace/v3/data/processed"):
        blocked = False
        try:
            harm_mod.assert_rule0_safe_output_dir(Path(bad))
        except RuntimeError:
            blocked = True
        assert blocked, f"Rule 0 failed to block {bad}"
    harm_mod.assert_rule0_safe_output_dir(Path("./workspace/v3_1/data/processed"))

    # Synthetic 600-gene canonical vocabulary (passes >=500 vocab guard + hallmark/CAR markers)
    base_genes = ["CD3D", "CD3E", "CD8A", "CD4", "IL7R", "TNFRSF17", "CD19", "MS4A1", "LYZ", "CD14", "MT-CO1"]
    vocab_genes = sorted(set(base_genes + [f"GENE{i:04d}" for i in range(600)]))
    vocab_sha = hashlib.sha256("\n".join(vocab_genes).encode()).hexdigest()
    n_g = len(vocab_genes)
    rng = np.random.default_rng(42)

    def _counts(n_cells: int) -> np.ndarray:
        m = rng.poisson(2.0, size=(n_cells, n_g)).astype(np.float32)
        m[:, :250] = np.maximum(m[:, :250], 3.0)  # guarantees n_genes>=250, n_counts>=750, low MT
        m[:, vocab_genes.index("MT-CO1")] = 1.0
        return m

    with tempfile.TemporaryDirectory(prefix="v31_synth_") as td_s:
        td = Path(td_s)
        # 2. Stdlib .xlsx reader
        xlsx_p = td / "meta.xlsx"
        _make_synthetic_xlsx(xlsx_p)
        df_x = read_xlsx_stdlib(xlsx_p)
        assert list(df_x.columns) == ["Library", "Patient"] and df_x.iloc[0]["Patient"] == "UPN-514"

        # 3. Raw .h5 droplet pre-filter (GSE228127 catch)
        h5_raw = td / "raw.h5"
        mat_drop = np.vstack([_counts(4), np.zeros((20, n_g), dtype=np.float32)])
        _write_10x_h5(h5_raw, mat_drop, [f"BC{i}-1" for i in range(24)], vocab_genes)
        ad_h5 = load_10x_h5_sparse(h5_raw, sample_tag="GSE228127_CAR1", prefilter_min_counts=500.0, prefilter_min_genes=200)
        assert ad_h5.n_obs == 4, f"Expected 4 filtered cells, got {ad_h5.n_obs}"

        # 4. Chunked .h5ad reader (GSE279945 float64 -> float32 CSR + Categorical SMILES with NaN catch!)
        h5ad_p = td / "op3.h5ad"
        ad_src = ad.AnnData(
            X=sp.csr_matrix(_counts(6).astype(np.float64)),
            obs=pd.DataFrame({
                "sm_name": pd.Categorical(["DMSO", "Dasatinib", "DMSO", "Dasatinib", "DMSO", "Imatinib"]),
                "control": [True, False, True, False, True, False],
                "donor_id": pd.Categorical(["D1"] * 6),
                "SMILES": pd.Categorical([np.nan, "CC", np.nan, "CC", np.nan, "CN"]),
            }, index=[f"C{i}" for i in range(6)]),
            var=pd.DataFrame(index=vocab_genes),
        )
        ad_src.write_h5ad(h5ad_p)
        ad_mem = load_h5ad_memory_safe(h5ad_p, chunk_size=2)
        assert ad_mem.X.dtype == np.float32 and ad_mem.n_obs == 6
        (td / "raw" / "GSE279945").mkdir(parents=True, exist_ok=True)
        shutil.copy(h5ad_p, td / "raw" / "GSE279945" / "GSE279945_op3.h5ad")

        # 5. Build mini raw_root + v2_dir for end-to-end multi-cohort forensic verification
        raw_root = td / "raw"
        v2_dir = td / "v2_proc"
        out_dir = td / "v3_1_proc"
        v2_dir.mkdir(parents=True)
        vocab_json = v2_dir / "gene_vocab.json"
        vocab_json.write_text(json.dumps({"genes": vocab_genes, "sha256": vocab_sha}), encoding="utf-8")
        # One mock v2 .h5ad to test read-only symlinking
        ad_v2 = ad.AnnData(
            X=sp.csr_matrix(_counts(3)),
            obs=pd.DataFrame({"patient_id": ["GSE210079__P1"] * 3, "split_role": ["test_loco"] * 3}, index=[f"V{i}" for i in range(3)]),
            var=pd.DataFrame({"measured_in_cohort": [True] * n_g}, index=vocab_genes),
        )
        ad_v2.write_h5ad(v2_dir / "GSE210079.h5ad")

        # 5a. GSE314616 (quarantined)
        (raw_root / "GSE314616").mkdir(parents=True)
        (raw_root / "GSE314616" / "dummy.txt").write_text("477-gene panel")

        # 5b. GSE345979 (double-gzipped Cema_cel_Lot1_AP + RAW.tar excluded)
        d345 = raw_root / "GSE345979"
        d345.mkdir(parents=True)
        _write_mtx_triplet(d345, "GSE345979_Cema_cel_Lot1_AP_", _counts(4), [f"AA{i}-1" for i in range(4)], vocab_genes, double_gzip_bc_feat=True)
        _write_mtx_triplet(d345, "GSE345979_ALLO715_", _counts(3), [f"BB{i}-1" for i in range(3)], vocab_genes)
        with tarfile.open(d345 / "GSE345979_RAW.tar", "w") as tf:
            ti = tarfile.TarInfo("dummy_vdj.csv")
            ti.size = 4
            tf.addfile(ti, io.BytesIO(b"a,b\n"))

        # 5c. GSE266486 (B_ALL, tisa-cel, 4-1BBz)
        d266 = raw_root / "GSE266486"
        d266.mkdir(parents=True)
        ad266 = ad.AnnData(
            X=sp.csr_matrix(_counts(4)),
            obs=pd.DataFrame({"Patient": ["Pt006", "Pt006", "Pt007", "Pt007"], "Cell_Source": ["Bag", "CARPos", "CARNeg", "PBMC"], "Formatted_Sample_Name": ["Pt006_Bag", "Pt006_CARPos", "Pt007_CARNeg", "Pt007_PBMC"]}, index=[f"K{i}" for i in range(4)]),
            var=pd.DataFrame(index=vocab_genes),
        )
        ad266.write_h5ad(d266 / "GSE266486_Patient_Aggregate_Dataset.h5ad")

        # 5d. Blocker #4: GSE306092 (nested inner tar FL1_LN2_matrix/sample_filtered_feature_bc_matrix + DLBCL6_LN1_matrix!)
        d306 = raw_root / "GSE306092"
        d306.mkdir(parents=True)
        inner_tars = []
        for g_pref, inner_name, bpref in (
            ("GSM9193025_FL1_LN2_matrix", "FL1_LN2_matrix", "SA"),
            ("GSM9193036_DLBCL6_LN1_matrix", "DLBCL6_LN1_matrix", "SB"),
        ):
            stage = td / f"stage_{inner_name}"
            mat_dir = stage / inner_name / "sample_filtered_feature_bc_matrix"
            mat_dir.mkdir(parents=True)
            _write_mtx_triplet(mat_dir, "", _counts(3), [f"{bpref}{i}-1" for i in range(3)], vocab_genes)
            it_p = td / f"{g_pref}.tar.gz"
            with tarfile.open(it_p, "w:gz") as itf:
                itf.add(stage / inner_name, arcname=inner_name)
            inner_tars.append(it_p)
        with tarfile.open(d306 / "GSE306092_RAW.tar", "w") as tf:
            for it_p in inner_tars:
                tf.add(it_p, arcname=it_p.name)

        # 5e. GSE296419 (P1D0 excluded from baseline_pre MIL + P#D0/D7/D21/IP/Tumor timepoints + unannotated cell sample_id fallback)
        d296 = raw_root / "GSE296419"
        d296.mkdir(parents=True)
        p1d0_bcs = [f"A{i}-1" for i in range(6)]
        _write_10x_h5(d296 / "GSM8970097_P1D0_filtered.h5", _counts(6), p1d0_bcs, vocab_genes)
        _write_10x_h5(d296 / "GSM8970122_P5D0_run2_filtered.h5", _counts(2), [f"B{i}-1" for i in range(2)], vocab_genes)
        _write_10x_h5(d296 / "GSM9543425_P13D7_filtered.h5", _counts(2), [f"C{i}-1" for i in range(2)], vocab_genes)
        _write_10x_h5(d296 / "GSM8970105_P2D21_filtered.h5", _counts(2), [f"D{i}-1" for i in range(2)], vocab_genes)
        _write_10x_h5(d296 / "GSM8970147_IP_P3_filtered.h5", _counts(2), [f"E{i}-1" for i in range(2)], vocab_genes)
        _write_10x_h5(d296 / "GSM8970155_Tumor_P1_Pre_filtered.h5", _counts(2), [f"F{i}-1" for i in range(2)], vocab_genes)
        _write_10x_h5(d296 / "GSM8970156_Tumor_P1_Post_filtered.h5", _counts(2), [f"G{i}-1" for i in range(2)], vocab_genes)
        # Companion annotation covers only 5/6 P1D0 barcodes; remaining cells have sample_id=NaN and MUST fall back to raw_sids (never GSE296419__None!)
        ann296 = ["barcode,sample_id,cell_type_level3"] + [f"{b},P1D0,Microglia" for b in p1d0_bcs[:5]]
        (d296 / "GSM8970097_cell_type_annotation_CSF_P1D0.csv.gz").write_bytes(gzip.compress(("\n".join(ann296) + "\n").encode()))

        # 5f. GSE309375 (top-level APH7 + RAW.tar BM1, skipping bulk UOCB_exp.csv.gz)
        d309 = raw_root / "GSE309375"
        d309.mkdir(parents=True)
        _write_10x_h5(d309 / "GSE309375_APH7_sample_filtered_feature_bc_matrix.h5", _counts(3), [f"A{i}-1" for i in range(3)], vocab_genes)
        bm1_h5 = td / "GSM9266407_BM1_filtered_feature_bc_matrix.h5"
        _write_10x_h5(bm1_h5, _counts(3), [f"B{i}-1" for i in range(3)], vocab_genes)
        bulk_csv = td / "GSM9266417_UOCB_CART19_IL10_Rep1_exp.csv.gz"
        bulk_csv.write_bytes(gzip.compress(b"gene,c1\nCD3D,5\n"))
        with tarfile.open(d309 / "GSE309375_RAW.tar", "w") as tf:
            tf.add(bm1_h5, arcname=bm1_h5.name)
            tf.add(bulk_csv, arcname=bulk_csv.name)

        # 5g. GSE322796 (EC1 clinical vs Normal Volunteer GSM9558952)
        d322 = raw_root / "GSE322796"
        d322.mkdir(parents=True)
        _write_mtx_triplet(d322, "GSM9558942_EC1_", _counts(3), [f"E{i}-1" for i in range(3)], vocab_genes)
        _write_mtx_triplet(d322, "GSM9558952_NV1_", _counts(3), [f"N{i}-1" for i in range(3)], vocab_genes)

        # 5h. GSE217245 (MTX TCE PT2 + .h5 CAR-T CART_5_P1759 overlap with GSE226335!)
        d217 = raw_root / "GSE217245"
        d217.mkdir(parents=True)
        _write_mtx_triplet(d217, "GSM6709993_PT2_P1860_RNA_", _counts(3), [f"T{i}-1" for i in range(3)], vocab_genes)
        _write_10x_h5(d217 / "GSM6710033_CART_5_P1759_filtered.h5", _counts(3), [f"C{i}-1" for i in range(3)], vocab_genes)

        # 5i. GSE324824 (MS CD19 CAR-T: BOTH CSF + PBMC metadata files must merge via Step 3 NaN-fill!)
        d324 = raw_root / "GSE324824"
        d324.mkdir(parents=True)
        g324 = ["CARTLenti"] + vocab_genes
        m324_csf = np.hstack([np.array([[2.0], [0.0], [5.0]] * 4, dtype=np.float32)[:10], _counts(10)])
        m324_pb = np.hstack([np.array([[3.0], [0.0]] * 5, dtype=np.float32)[:10], _counts(10)])
        csf_bcs = [f"INIMS_C{i}" for i in range(10)]
        pb_bcs = [f"INIMS_P{i}" for i in range(10)]
        _write_mtx_triplet(d324, "GSE324824_CSF_RNA_", m324_csf, csf_bcs, g324)
        _write_mtx_triplet(d324, "GSE324824_PBMC_RNA_", m324_pb, pb_bcs, g324)
        csf_rows = ["cell_barcode,sample,sample_type,timepoint,patient,treatment"] + [
            f"{b},INIMS_0106,CSF,{'Baseline' if i < 3 else ('Day 14' if i < 7 else 'Month 6')},MS3,Ofatumumab" for i, b in enumerate(csf_bcs)
        ]
        pb_rows = ["cell_barcode,sample,sample_type,timepoint,patient,treatment"] + [
            f"{b},INIMS_0107,PBMC,{'Baseline' if i < 4 else ('Day 14' if i < 8 else 'Month 6')},MS4,Ocrelizumab" for i, b in enumerate(pb_bcs)
        ]
        (d324 / "GSE324824_CSF_metadata_per_cell.csv.gz").write_bytes(gzip.compress(("\n".join(csf_rows) + "\n").encode()))
        (d324 / "GSE324824_PBMC_metadata_per_cell.csv.gz").write_bytes(gzip.compress(("\n".join(pb_rows) + "\n").encode()))

        # 5j. GSE295634 (Patient_03 clinical MTX + decoy methylKit CpG methylation .txt.gz that must be skipped!)
        d295 = raw_root / "GSE295634"
        d295.mkdir(parents=True)
        _write_mtx_triplet(d295, "GSM8954018_Patient_03_", _counts(3), [f"P{i}-1" for i in range(3)], vocab_genes)
        (d295 / "GSM9615706_CART_EM_methylKit.txt.gz").write_bytes(gzip.compress(b"chrBase\tchr\tbase\tstrand\tcoverage\tfreqC\tfreqT\nchr1.100\tchr1\t100\tF\t10\t50\t50\n"))

        # 5k. GSE278612 (separator-mismatched nt_KO_matrix vs nt-KO-features!)
        d278 = raw_root / "GSE278612"
        d278.mkdir(parents=True)
        _write_mtx_triplet(d278, "GSM8551251_nt_KO_", _counts(3), [f"X{i}-1" for i in range(3)], vocab_genes, feat_prefix="GSM8551251_nt-KO-")
        _write_mtx_triplet(d278, "GSM8551252_ITK_KO_", _counts(3), [f"Y{i}-1" for i in range(3)], vocab_genes, feat_prefix="GSM8551252_ITK-KO-")

        # 5l. GSE218985 (dual-polarity CRISPRi + CRISPRa guide capture)
        d218 = raw_root / "GSE218985"
        d218.mkdir(parents=True)
        g218 = vocab_genes + ["TCF7_g1", "NTC_1"]
        ft218 = ["Gene Expression"] * n_g + ["CRISPR Guide Capture", "CRISPR Guide Capture"]
        g_cnt = np.array([[20.0, 0.0], [0.0, 20.0], [18.0, 1.0]], dtype=np.float32)
        _write_mtx_triplet(d218, "GSM6761464_CRISPRi_D1_", np.hstack([_counts(3), g_cnt]), [f"I{i}-1" for i in range(3)], g218, ftypes=ft218)
        _write_mtx_triplet(d218, "GSM6761467_CRISPRa_D1_", np.hstack([_counts(3), g_cnt]), [f"A{i}-1" for i in range(3)], g218, ftypes=ft218)

        # 5m. Optional Rscript paired RDS test (GSE297676) if Rscript + Matrix + jsonlite are installed
        rbin = "/usr/bin/Rscript" if Path("/usr/bin/Rscript").is_file() else shutil.which("Rscript")
        has_r_rds = False
        if rbin:
            chk = subprocess.run([rbin, "-e", "library(Matrix); library(jsonlite); cat('OK')"], capture_output=True, text=True)
            if chk.returncode == 0 and "OK" in chk.stdout:
                has_r_rds = True
                d297 = raw_root / "GSE297676"
                d297.mkdir(parents=True)
                g_r = ",".join(f'"{g}"' for g in vocab_genes)
                r_mk = (
                    f"library(Matrix); set.seed(1); m <- Matrix(3, nrow={n_g}, ncol=4, sparse=TRUE); "
                    f"rownames(m) <- c({g_r}); colnames(m) <- c('C1_CAR42','C2_CAR42','C3_CAR122','C4_CAR122'); "
                    f"m['MT-CO1',] <- 0; saveRDS(as(m,'dgCMatrix'), '{d297}/GSE297676_rawcount.rds'); "
                    f"df <- data.frame(orig.ident=c('CAR42','CAR42','CAR122','CAR122'), CellID=colnames(m), "
                    f"Products=c('axi-cel','axi-cel','tisa-cel','tisa-cel'), Respond=c('CR','CR','NR','NR'), "
                    f"CRS=c(1,1,2,2), ICANS=c(0,0,1,1), check.names=FALSE); "
                    f"df[['axi-cel CAR']] <- c('CAR+','CAR-','CAR-','CAR-'); df[['tisa-cel CAR']] <- c('CAR-','CAR-','CAR+','CAR-'); "
                    f"saveRDS(df, '{d297}/GSE297676_meta.rds')"
                )
                subprocess.run([rbin, "-e", r_mk], check=True)

                # 5n. GSE311890 (RAW.tar with harmony RDS + decoy subset RDS -> must load ONLY harmony RDS!)
                d311 = raw_root / "GSE311890"
                d311.mkdir(parents=True)
                r311 = (
                    f"library(Matrix); m <- Matrix(3, nrow={n_g}, ncol=3, sparse=TRUE); "
                    f"rownames(m) <- c({g_r}); colnames(m) <- c('P21_peak_1','P21_peak_2','P21_yr9_3'); m['MT-CO1',] <- 0; "
                    f"saveRDS(as(m,'dgCMatrix'), '{td}/GSM9334014_seurat_9p_TCR_harmony.rds'); "
                    f"saveRDS(as(m,'dgCMatrix'), '{td}/GSM9334014_datap_T_new.rds')"
                )
                subprocess.run([rbin, "-e", r311], check=True)
                with tarfile.open(d311 / "GSE311890_RAW.tar", "w") as tf:
                    tf.add(td / "GSM9334014_seurat_9p_TCR_harmony.rds", arcname="GSM9334014_seurat_9p_TCR_harmony.rds")
                    tf.add(td / "GSM9334014_datap_T_new.rds", arcname="GSM9334014_datap_T_new.rds")

        # 5o. GSE244180 (MatrixMarket .txt.gz + geneNames.txt.gz + shifted cellMeta.txt.gz)
        d244 = raw_root / "GSE244180"
        d244.mkdir(parents=True)
        buf244 = io.BytesIO()
        scipy.io.mmwrite(buf244, sp.coo_matrix(_counts(4).T, dtype=np.int32))
        (d244 / "GSE244180_counts.txt.gz").write_bytes(gzip.compress(buf244.getvalue()))
        (d244 / "GSE244180_geneNames.txt.gz").write_bytes(gzip.compress(("\n".join(vocab_genes) + "\n").encode()))
        meta244 = "nCount_RNA time treat donor\nBC1 1000 day7 nt donor01\nBC2 1200 day14 iber donor01\nBC3 1100 day7 nt donor02\nBC4 1300 day14 iber donor02\n"
        (d244 / "GSE244180_cellMeta.txt.gz").write_bytes(gzip.compress(meta244.encode()))

        # 5p. Catch #11 + #258: GSE223071 (Pre-Infusion->infusion/IP, Post-Infusion->early_post/PBMC, Repeated_Killing->in_vitro)
        d223 = raw_root / "GSE223071"
        d223.mkdir(parents=True)
        buf223 = io.BytesIO()
        scipy.io.mmwrite(buf223, sp.coo_matrix(_counts(5).T, dtype=np.int32))
        (d223 / "GSE223071_rna_counts.mtx.gz").write_bytes(gzip.compress(buf223.getvalue()))
        (d223 / "GSE223071_rna_counts_cols.tsv.gz").write_bytes(gzip.compress(b"col\nhash9_BC1\nhash9_BC2\nhash9_BC3\nhash9_BC4\nhash9_BC5\n"))
        (d223 / "GSE223071_rna_counts_rows.tsv.gz").write_bytes(gzip.compress(("row\n" + "\n".join(vocab_genes) + "\n").encode()))
        hdr223 = "barcode,orig.ident,TRA_chain_full,sample_name,lab_proc_date,hash,cell_type,patient_number,response,time_point,r1,r2,r3,r4,r5,r6,r7"
        meta223 = "\n".join([
            hdr223,
            "hash9_BC1,samp_hash9,TRAV10,samp_hash9,2021-01-05,hash9,NKT17,Pt5,Non-Responder,Pre-Infusion,0,0,0,0,0,0,0",
            "hash9_BC2,samp_hash9,TRAV10,EXTRA1,EXTRA2,samp_hash9,2021-01-05,hash9,Hist-high,Pt5,Non-Responder,Pre-Infusion,0,0,0,0,0,0,0",
            "hash9_BC3,samp_hash9,TRAV10,samp_hash9,2021-01-05,hash9,Hist-high,2021-01-05,hash9,NA,0,0,0,0,0,0,0",
            "hash9_BC4,samp_hash9_post,TRAV10,samp_hash9,2021-01-05,hash9,NKT17,Pt5,Non-Responder,Post-Infusion,0,0,0,0,0,0,0",
            "hash9_BC5,samp_hash9_rk,TRAV10,samp_hash9,2021-01-05,hash9,NKT17,Pt5,Non-Responder,Repeated_Killing,0,0,0,0,0,0,0",
        ]) + "\n"
        (d223 / "GSE223071_processed_metadata.csv.gz").write_bytes(gzip.compress(meta223.encode()))

        # 5x. #258 clinical timepoint unlocks: GSE283144 (AphNB->pre, P2248->late_post)
        d283 = raw_root / "GSE283144"
        d283.mkdir(parents=True)
        _write_mtx_triplet(d283, "GSE283144_AphNB_", _counts(2), ["AP1-1", "AP2-1"], vocab_genes)
        _write_mtx_triplet(d283, "GSE283144_P2248_", _counts(2), ["LP1-1", "LP2-1"], vocab_genes)

        # 5y. #256/#257 perturbation unlocks: GSE143417 (sample11_ prefix + multi-KI comma guard) & GSE179767 (shallow HTO UMI=2-3)
        d143 = raw_root / "GSE143417"
        d143.mkdir(parents=True)
        _write_mtx_triplet(d143, "GSM4259039_1_Donor1_Stim_1_GEX_", _counts(4), ["sample11_AAACCCACACTGTGTA", "sample11_AAACCCACAAATCAAG", "sample11_AAACCCAAGTCCGCCA", "sample11_AAACCCAAGCCAAGTG"], vocab_genes)
        tcr143 = "sample_cellBC\tki.gene\n1_Donor1_Stim_1_AAACCCACACTGTGTA\tTGFbR2dn\n1_Donor1_Stim_1_AAACCCACAAATCAAG\tPD1ICOS,TCF-1(TCF7)\n1_Donor1_Stim_1_AAACCCAAGTCCGCCA\tmCherry\n1_Donor1_Stim_1_AAACCCAAGCCAAGTG\ttNGFR\n"
        (d143 / "GSM4259040_1_Donor1_Stim_1_TCR.tsv.gz").write_bytes(gzip.compress(tcr143.encode()))

        d179 = raw_root / "GSE179767"
        d179.mkdir(parents=True)
        g179 = vocab_genes + ["HASH_SAMPLE_1", "HASH_SAMPLE_2", "HASH_SAMPLE_3", "HASH_SAMPLE_4"]
        ft179 = ["Gene Expression"] * n_g + ["Antibody Capture"] * 4
        h179 = np.array([[2.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 4.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        _write_mtx_triplet(d179, "GSE179767_", np.hstack([_counts(5), h179]), [f"CP{i}-1" for i in range(5)], g179, ftypes=ft179)

        # 5q. Catch #12: GSE255850 (Batch 4 Hashtag1->109, Batch 2 TotalSeq-C0252 (CH2)->199, Batch 12 NA multi-UPN->UNASSIGNED!)
        d255 = raw_root / "GSE255850"
        d255.mkdir(parents=True)
        g255 = vocab_genes + ["TotalSeqC0251-Hashtag1", "TotalSeq-C0252 (CH2)"]
        ft255 = ["Gene Expression"] * n_g + ["Antibody Capture", "Antibody Capture"]
        h_b4 = np.array([[50.0, 1.0], [40.0, 0.0]], dtype=np.float32)
        h_b2 = np.array([[1.0, 50.0], [0.0, 45.0]], dtype=np.float32)
        h_na = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        _write_mtx_triplet(d255, "GSM8081667_IL13OP_F02588-GEX_F02589-FB_", np.hstack([_counts(2), h_b4]), ["H1-1", "H2-1"], g255, ftypes=ft255)
        _write_mtx_triplet(d255, "GSM8081668_IL13OP_F02397-GEX_F02398-FB_", np.hstack([_counts(2), h_b2]), ["H3-1", "H4-1"], g255, ftypes=ft255)
        _write_mtx_triplet(d255, "GSM8081671_IL13OP_F03253-GEX_F03255-FB_", np.hstack([_counts(2), h_na]), ["H5-1", "H6-1"], g255, ftypes=ft255)
        add255 = (
            "\ufeffUPN,Manufacture,Batch,CellHashing_Ab,GEX_FB_Library,TCR_library\n"
            "109,Tcm,4,TotalSeqC0251-Hashtag1,F02588-GEX_F02589-FB_Batch4,F02621\n"
            "199,Tcm,2,TotalSeq-C0252 (CH2),F02397-GEX_F02398-FB_Batch2,F03976\n"
            "117,Tcm,12,NA,F03253-GEX_F03255-FB_Batch12,F03257\n"
            "160,Tcm,12,NA,F03253-GEX_F03255-FB_Batch12,F03257\n"
        )
        (d255 / "GSE255850_13384_NatGenet_additional_metadata.csv.gz").write_bytes(gzip.compress(add255.encode()))

        # 5r. Blocker #2: GSE310399 (headerless 3-column *_hashing_assignment.tsv.gz inside RAW.tar)
        d310 = raw_root / "GSE310399"
        d310.mkdir(parents=True)
        bcs310 = [f"AAACCAAAGACTTA{c}{d}-1" for c, d in (("C", "G"), ("A", "T"), ("G", "C"), ("T", "A"), ("C", "A"), ("G", "T"))]
        h5_310 = td / "GSM9295444_CAR5p_BCMA_GEX_rna.h5"
        _write_10x_h5(h5_310, _counts(6), bcs310, vocab_genes)
        hash310 = td / "GSM9295445_CAR5p_BCMA_hashing_assignment.tsv.gz"
        hash_rows = [
            f"{bcs310[i]}\tHTO{(i % 2) + 1}\t{'BCMA_B4_I59_nonint_1399' if i < 3 else 'BCMA_ABECMA'}"
            for i in range(6)
        ]
        hash310.write_bytes(gzip.compress(("\n".join(hash_rows) + "\n").encode()))
        with tarfile.open(d310 / "GSE310399_RAW.tar", "w") as tf:
            tf.add(h5_310, arcname=h5_310.name)
            tf.add(hash310, arcname=hash310.name)

        # 5s. Blocker #3: GSE192998 (barcode suffix -1 = SNIP_CAR, -2 = NT_CTRL Const-TIL)
        d192 = raw_root / "GSE192998"
        d192.mkdir(parents=True)
        bcs192 = ["AAACCCAAGTGATGGC-1", "AAACCCACACCAGGTC-1", "AAACCCACAGAGTAAT-2", "AAACCCACATTCTCCG-2"]
        m192 = _counts(4).astype(int)
        lines192 = [",".join(bcs192)] + [f"{g}," + ",".join(str(v) for v in m192[:, gi]) for gi, g in enumerate(vocab_genes)]
        (d192 / "GSE192998_single_cell_TIL_counts.csv.gz").write_bytes(gzip.compress(("\n".join(lines192) + "\n").encode()))

        # 5t. Blocker #5a: GSE249316 (-1_1_1 Seurat barcode suffix join -> CAR_Status & CB_CellType_l1)
        d249 = raw_root / "GSE249316"
        d249.mkdir(parents=True)
        bcs249 = [f"AAACCTGAGACCCAC{i}-1" for i in range(10)]
        _write_mtx_triplet(d249, "GSM7933939_scCB000166_", _counts(10), bcs249, vocab_genes)
        m249_rows = ['"","orig.ident","CAR_Status","CB_CellType_l1"'] + [
            f'"{b}_1_1","scCB000166","{"CAR+" if i < 5 else "CAR-"}","{"NK Cells" if i < 5 else "T Cells"}"'
            for i, b in enumerate(bcs249)
        ]
        (d249 / "GSE249316_cell_metadata.txt.gz").write_bytes(gzip.compress(("\n".join(m249_rows) + "\n").encode()))

        # 5u. Blocker #5b: GSE216286 (donorAssign_mgatk.tsv.gz with barcode_lib + donor_assign)
        d216 = raw_root / "GSE216286"
        d216.mkdir(parents=True)
        bcs216 = [f"AAACCTGAGACCTTT{i}-1" for i in range(6)]
        _write_10x_h5(d216 / "GSM6665988_Z1_filtered_feature_bc_matrix.h5", _counts(6), bcs216, vocab_genes)
        da216 = ["barcode_lib\tlibrary\tstim\tcar\tdonor_assign\tdonor_pct\tdonor_total_reads"] + [
            f"{b}\t1\tunstim\tBBZ\t{'d2' if i < 3 else 'd3'}\t0.99\t200" for i, b in enumerate(bcs216)
        ]
        (d216 / "GSM6665988_Z1_donorAssign_mgatk.tsv.gz").write_bytes(gzip.compress(("\n".join(da216) + "\n").encode()))

        # 5v. Blocker #5c: GSE294601 (barcode_geo + sample_geo -> CAR_flow_pos / CAR_flow_neg / CD3_flow_pos)
        d294 = raw_root / "GSE294601"
        d294.mkdir(parents=True)
        bcs294 = [f"AAACCTGAGTGTTGA{i}-1" for i in range(6)]
        df294 = pd.DataFrame(_counts(6).astype(int).T, index=pd.Index(vocab_genes, name="Gene"), columns=bcs294)
        (d294 / "GSM8912319_AML_2856_CLEAR1_EOP_RNA_counts.csv.gz").write_bytes(gzip.compress(df294.to_csv().encode()))
        sgs294 = ["CLEAR1_EOP_CAR_flow_pos", "CLEAR1_EOP_CAR_flow_pos", "CLEAR1_EOP_CAR_flow_neg", "CLEAR1_EOP_CAR_flow_neg", "CLEAR1_EOP_CD3_flow_pos", "CLEAR1_EOP_CD3_flow_pos"]
        csa294 = ["barcode_geo,library_geo,sample_geo"] + [f"{b},AML_2856_CLEAR1_EOP,{sg}" for b, sg in zip(bcs294, sgs294)]
        (d294 / "GSM8912320_AML_2856_CLEAR1_EOP_cell_sample_assign.csv.gz").write_bytes(gzip.compress(("\n".join(csa294) + "\n").encode()))

        # 5w. Catch #13: GSE261235 (hashed multi-UPN -FB pool + unhashed single-UPN -CAR library in .xlsx)
        d261 = raw_root / "GSE261235"
        d261.mkdir(parents=True)
        g261 = vocab_genes + ["TotalSeqC0251_Hashtag1", "TotalSeqC0252_Hashtag2"]
        ft261 = ["Gene Expression"] * n_g + ["Antibody Capture", "Antibody Capture"]
        h261 = np.array([[50.0, 0.0], [0.0, 50.0], [0.0, 0.0]], dtype=np.float32)
        _write_mtx_triplet(d261, "GSM8138389_F04855-GEX_F04901-CAR_F04856-FB_", np.hstack([_counts(3), h261]), ["Q1-1", "Q2-1", "Q3-1"], g261, ftypes=ft261)
        _write_mtx_triplet(d261, "GSM8138369_F04857-GEX_F04902-CAR_", _counts(2), ["Q4-1", "Q5-1"], vocab_genes)
        _make_synthetic_xlsx(
            d261 / "GSE261235_Supplemental_metadata.xlsx",
            rows=[
                ["Library Name", "Title", "Organism", "Tissue", "Diagnosis", "Antibody"],
                ["F04855-GEX_F04856-FB", "CSF, UPN-514, Cycle 1 Day 1, GEX+FB", "Homo sapiens", "CSF", "Ependymoma", "TotalSeqC0251_Hashtag1"],
                ["F04855-GEX_F04856-FB", "CSF, UPN-515, Cycle 1 Day 1, GEX+FB", "Homo sapiens", "CSF", "DIPG", "TotalSeqC0252_Hashtag2"],
                ["F04857-GEX_F04902-CAR", "CSF, UPN-514, Cycle 11 Day 1, GEX+CAR", "Homo sapiens", "CSF", "Ependymoma", ""],
            ],
        )

        # Blocker #1 check: load_v3_1_catalogs raises on missing explicit path & CLI rejects missing cohort from catalog!
        missing_raised = False
        try:
            harm_mod.load_v3_1_catalogs([td / "nonexistent_catalog.json"])
        except FileNotFoundError:
            missing_raised = True
        assert missing_raised, "Blocker #1: missing explicit --catalogs failed to raise FileNotFoundError"
        # Also verify fallback discovery via output_dir.parent / 'catalogs'
        alt_base = td / "alt_v3_1"
        (alt_base / "catalogs").mkdir(parents=True)
        for fn in ("catalog_v3_new_clinical.json", "catalog_v3_new_perturb.json"):
            shutil.copy(SCRIPT_DIR.parent / "v3_catalogs" / fn, alt_base / "catalogs" / fn)
        cat_loaded = harm_mod.load_v3_1_catalogs([], output_dir=alt_base / "processed")
        assert len(cat_loaded) >= 53 and cat_loaded["GSE310399"]["_catalog_kind"] == "perturb"

        # Run full CLI harmonizer with --workers 2
        cmd = [
            sys.executable, str(SCRIPT_DIR / "02_harmonize_v3_1_new54.py"),
            "--workers", "2",
            "--raw-root", str(raw_root),
            "--v2-processed-dir", str(v2_dir),
            "--gene-vocab-json", str(vocab_json),
            "--output-dir", str(out_dir),
            "--tmp-dir", str(td / "tmp"),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

        # Assert manifest, symlinks, quarantine receipt, and clinical dump!
        manifest = json.loads((out_dir / "v3_1_harmonization_manifest.json").read_text())
        dump = json.loads((out_dir / "v3_1_clinical_patient_id_dump.json").read_text())
        assert manifest["counts"]["n_failed"] == 0
        assert manifest["counts"]["n_v2_symlinks"] == 1 and (out_dir / "GSE210079.h5ad").is_symlink()
        assert manifest["counts"]["n_quarantined"] == 1 and manifest["quarantined_cohorts"][0]["cohort_id"] == "GSE314616"
        assert not (out_dir / "GSE314616.h5ad").exists()

        # Verify forensic assertions across written .h5ad files
        a345 = ad.read_h5ad(out_dir / "GSE345979.h5ad")
        assert a345.n_obs == 7 and set(a345.obs["car_target"]) == {"CD19", "BCMA"}
        a266 = ad.read_h5ad(out_dir / "GSE266486.h5ad")
        assert set(a266.obs["disease"]) == {"B_ALL"} and set(a266.obs["costim_domain"]) == {"4-1BBz"} and set(a266.obs["loco_group"]) == {"kaminski_blood2024_ball"}
        assert set(a266.obs["timepoint_group"]) == {"infusion", "early_post", "unknown"}
        a306 = ad.read_h5ad(out_dir / "GSE306092.h5ad")
        assert bool(a306.obs["is_ex_vivo"].all()) and bool(a306.obs["exclude_from_baseline_mil"].all()) and set(a306.obs["compartment_type"]) == {"ex_vivo_spheroid"}
        assert set(a306.obs["patient_id"]) == {"GSE306092__FL1", "GSE306092__DLBCL6"}, f"Blocker #4 GSE306092 pids={set(a306.obs['patient_id'])}"
        assert set(a306.obs["sample_id"]) == {"GSE306092__FL1_LN2_matrix", "GSE306092__DLBCL6_LN1_matrix"}
        a296 = ad.read_h5ad(out_dir / "GSE296419.h5ad")
        assert int(a296.obs["exclude_from_baseline_mil"].sum()) == 6 and a296.n_obs == 18
        assert "unknown" not in set(a296.obs["timepoint_group"]) and set(a296.obs["timepoint_group"]) == {"pre", "early_post", "d28", "infusion", "late_post"}
        assert "GSE296419__None" not in set(a296.obs["sample_id"]) and set(a296.obs["compartment_type"]) == {"CSF", "IP", "Tumor_Biopsy"}
        a309 = ad.read_h5ad(out_dir / "GSE309375.h5ad")
        assert a309.n_obs == 6 and set(a309.obs["patient_id"]) == {"GSE309375__APH7", "GSE309375__BM1"} and set(a309.obs["timepoint_group"]) == {"pre"} and set(a309.obs["compartment_type"]) == {"PBMC", "BMMC"}
        a322 = ad.read_h5ad(out_dir / "GSE322796.h5ad")
        assert int(a322.obs["is_healthy_donor"].sum()) == 3 and int(a322.obs["exclude_from_baseline_mil"].sum()) == 3
        a217 = ad.read_h5ad(out_dir / "GSE217245.h5ad")
        assert set(a217.obs["modality"]) == {"Bispecific_TCE", "CAR_T"} and int(a217.obs["exclude_from_baseline_mil"].sum()) == 3 and "GSE226335" in set(a217.obs["overlap_v2_cohort"])
        a324 = ad.read_h5ad(out_dir / "GSE324824.h5ad")
        assert a324.n_obs == 20 and set(a324.obs["patient_id"]) == {"GSE324824__MS3", "GSE324824__MS4"} and set(a324.obs["timepoint_group"]) == {"pre", "early_post", "late_post"} and set(a324.obs["compartment_type"]) == {"CSF", "PBMC"}
        a295 = ad.read_h5ad(out_dir / "GSE295634.h5ad")
        assert a295.n_obs == 3 and set(a295.obs["patient_id"]) == {"GSE295634__Patient_03"} and set(a295.obs["decitabine_arm"]) == {"clinical_standard"}
        a278 = ad.read_h5ad(out_dir / "GSE278612.h5ad")
        assert set(a278.obs["perturbation_name"]) == {"NT_CTRL", "ITK"} and set(a278.obs["perturbation_bucket"]) == {"crispr_lof"}
        a218 = ad.read_h5ad(out_dir / "GSE218985.h5ad")
        assert set(a218.obs["perturbation_bucket"]) == {"crispr_lof", "crispr_gof"} and set(a218.obs["perturbation_type"]) == {"crispr_i", "crispr_a", "control"}
        if has_r_rds:
            a297 = ad.read_h5ad(out_dir / "GSE297676.h5ad")
            assert set(a297.obs["loco_group"]) == {"moffitt_jitc2025_yu"} and set(a297.obs["patient_id"]) == {"GSE297676__CAR42", "GSE297676__CAR122"}
            assert set(a297.obs["costim_domain"]) == {"CD28z", "4-1BBz"} and "GSE297676" in dump
            a311 = ad.read_h5ad(out_dir / "GSE311890.h5ad")
            assert a311.n_obs == 3 and set(a311.obs["patient_id"]) == {"GSE311890__Patient_21"} and "GSE311890" in dump
        a244 = ad.read_h5ad(out_dir / "GSE244180.h5ad")
        assert set(a244.obs["perturbation_name"]) == {"NT_CTRL", "Iberdomide"} and set(a244.obs["perturbation_bucket"]) == {"cytokine_drug"}
        a223 = ad.read_h5ad(out_dir / "GSE223071.h5ad")
        assert set(a223.obs["patient_id"]) == {"GSE223071__Pt5"} and set(a223.obs["clinical_response"]) == {"NR"} and set(a223.obs["timepoint_group"]) == {"infusion", "early_post", "in_vitro"}
        a255 = ad.read_h5ad(out_dir / "GSE255850.h5ad")
        assert set(a255.obs["patient_id"]) == {"GSE255850__109", "GSE255850__199", "GSE255850__UNASSIGNED"} and set(a255.obs["timepoint_group"]) == {"infusion"} and set(a255.obs["compartment_type"]) == {"IP"}
        assert "GSE255850__160" not in set(a255.obs["patient_id"]) and "GSE255850__117" not in set(a255.obs["patient_id"])
        a283 = ad.read_h5ad(out_dir / "GSE283144.h5ad")
        assert set(a283.obs["timepoint_group"]) == {"pre", "late_post"} and "PBMC" in set(a283.obs["compartment_type"])
        a143 = ad.read_h5ad(out_dir / "GSE143417.h5ad")
        assert set(a143.obs["perturbation_name"]) == {"TGFbR2dn", "NT_CTRL", "UNKNOWN"} and (a143.obs["perturbation_name"] == "NT_CTRL").sum() == 2 and (a143.obs["perturbation_name"] == "TGFbR2dn").sum() == 1
        a179 = ad.read_h5ad(out_dir / "GSE179767.h5ad")
        assert set(a179.obs["perturbation_name"]) == {"NT_CTRL", "Var1", "Var3", "UNKNOWN"} and (a179.obs["perturbation_name"] != "UNKNOWN").sum() == 4
        a279 = ad.read_h5ad(out_dir / "GSE279945.h5ad")
        assert a279.n_obs == 6 and set(a279.obs["smiles"]) == {"", "CC", "CN"}
        a310 = ad.read_h5ad(out_dir / "GSE310399.h5ad")
        assert not bool(a310.obs["is_clinical"].any()) and set(a310.obs["perturbation_name"]) == {"BCMA_B4_I59_nonint_1399", "NT_CTRL"} and set(a310.obs["perturbation_bucket"]) == {"car_construct"}
        a192 = ad.read_h5ad(out_dir / "GSE192998.h5ad")
        assert not bool(a192.obs["is_clinical"].any()) and set(a192.obs["perturbation_name"]) == {"SNIP_CAR", "NT_CTRL"} and set(a192.obs["perturbation_type"]) == {"car_construct", "control"} and set(a192.obs["perturbation_bucket"]) == {"car_construct"} and set(a192.obs["perturbation_dose_or_construct"]) == {"SNIP_TIL"}
        a249 = ad.read_h5ad(out_dir / "GSE249316.h5ad")
        assert (a249.obs["car_positive"] == "pos").sum() == 5 and (a249.obs["car_positive"] == "neg").sum() == 5 and "NK_CAR_NK" in set(a249.obs["cell_type_coarse"])
        a216 = ad.read_h5ad(out_dir / "GSE216286.h5ad")
        assert set(a216.obs["patient_id"]) == {"GSE216286__d2", "GSE216286__d3"} and not bool(a216.obs["is_clinical"].any())
        a294 = ad.read_h5ad(out_dir / "GSE294601.h5ad")
        assert set(a294.obs["patient_id"]) == {"GSE294601__CLEAR1"} and set(a294.obs["car_positive"]) == {"pos", "neg", "unknown"} and (a294.obs["car_positive"] == "pos").sum() == 2 and (a294.obs["car_positive"] == "neg").sum() == 2
        a261 = ad.read_h5ad(out_dir / "GSE261235.h5ad")
        assert set(a261.obs["patient_id"]) == {"GSE261235__UPN-514", "GSE261235__UPN-515", "GSE261235__UNASSIGNED"}
        assert (a261.obs["patient_id"] == "GSE261235__UPN-514").sum() == 3 and (a261.obs["patient_id"] == "GSE261235__UPN-515").sum() == 1 and (a261.obs["patient_id"] == "GSE261235__UNASSIGNED").sum() == 1
        assert "GSE266486" in dump and "GSE217245" in dump and "GSE261235" in dump and "GSE294601" in dump and "GSE314616" not in dump

        # Blocker #1 CLI check: unknown cohort dir missing from catalogs MUST fail loudly (nonzero exit)
        (raw_root / "GSE999999").mkdir()
        bad_res = subprocess.run(cmd + ["--cohort", "GSE999999", "--skip-v2-symlinks"], capture_output=True, text=True)
        assert bad_res.returncode != 0 and "missing from loaded v3.1 catalogs" in bad_res.stderr, f"Expected catalog fail-loud, got rc={bad_res.returncode}: {bad_res.stderr}"
        shutil.rmtree(raw_root / "GSE999999")

        # Test --resume skips cleanly without error
        res2 = subprocess.run(cmd + ["--resume"], capture_output=True, text=True)
        assert res2.returncode == 0, f"Resume failed: {res2.stderr}"
    print(f"[TEST] PASS: full synthetic end-to-end suite (Rscript_paired_RDS={has_r_rds})")


def main() -> int:
    test_core_stdlib_and_specs()
    try:
        import anndata  # noqa: F401
        import h5py  # noqa: F401
        import pandas  # noqa: F401
    except ImportError as exc:
        print(f"[TEST] Skipping full AnnData/HDF5 suite in this interpreter (missing {exc}); run in server .venv for full suite.")
        return 0
    test_full_pipeline_synthetic()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
