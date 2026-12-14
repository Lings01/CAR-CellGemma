#!/usr/bin/env python3
"""CAR-CellGemma v3.1 Cohort Registry, Forensic Overrides & Specialized Format Decoders.

Covers ALL 54 newly uploaded human cohorts (24 clinical + 30 perturbation -> 53 WTA + 1 confirmed
targeted-panel quarantine GSE314616) from:
  - scratch/v3_catalogs/catalog_v3_new_clinical.json
  - scratch/v3_catalogs/catalog_v3_new_perturb.json
plus all 49 verified v1/v2 cohorts reused read-only via symlinks (102 WTA cohorts total).

Every GSM lookup, file filter, and forensic catch reflects live server audit (#229/#231) and
verbatim NCBI GEO SOFT verification. Zero external Excel dependencies (stdlib zipfile + ElementTree).
"""

from __future__ import annotations

import gzip
import io
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCHEMA_VERSION_V3_1 = "3.1.0"

# Confirmed targeted-panel / non-WTA quarantines (live verified #229/#231):
# - GSE314616: BD Targeted Multiplex Rhapsody Pipeline v1.9.1 (~477 genes, NOT WTA).
V3_1_QUARANTINED_COHORTS: dict[str, str] = {
    "GSE314616": "confirmed_bd_rhapsody_targeted_panel_477_genes_not_wta",
}

# Authoritative held-out test_loco cohorts across v1/v2 + v3.1 (0% training exposure!)
V2_CLINICAL_TEST_LOCO: frozenset[str] = frozenset(
    {"GSE210079", "GSE197268", "GSE290722", "GSE235760", "GSE253352", "GSE304878"}
)
V3_1_NEW_CLINICAL_TEST_LOCO: frozenset[str] = frozenset(
    {
        "GSE255850",  # City of Hope IL13Ra2 GBM (coh_il13ra2_cns)
        "GSE261235",  # City of Hope Pediatric IL13Ra2 CNS (coh_il13ra2_cns)
        "GSE223071",  # BCM GD2 IL-15 CAR-NKT Neuroblastoma
        "GSE345979",  # Allogene cema-cel & ALLO-715 allogeneic CAR-T
        "GSE294601",  # MSKCC CD371-IL18 AML
        "GSE324824",  # UKE Hamburg CD19 MS PBMC+CSF
        "GSE246490",  # MGH axi-cel + anakinra (mgh_broad_cd19_haradhvala)
        "GSE306092",  # Marcoux Glofitamab CD20xCD3 PDLS ex vivo
        "GSE314616",  # Quarantined (targeted 477-gene panel); retained in LOCO set defensively
    }
)
ALL_CLINICAL_TEST_LOCO_V3_1: frozenset[str] = V2_CLINICAL_TEST_LOCO | V3_1_NEW_CLINICAL_TEST_LOCO

V2_PERTURB_TEST_LOCO: frozenset[str] = frozenset(
    {"GSE302504", "GSE309443", "GSE259352", "GSE289395", "GSE263256", "GSE153056", "GSE161195"}
)
V3_1_NEW_PERTURB_TEST_LOCO: frozenset[str] = frozenset(
    {
        # crispr_gof (3)
        "GSE309799",  # Nature 2026 OR7A10 CAR-NK
        "GSE339293",  # AstraZeneca BCMA UEC anti-senescence
        "GSE249316",  # Caribou CB-012 allo B2M-HLA-E KI
        # car_construct (3)
        "GSE351007",  # CD3z ITAM diversity
        "GSE305987",  # B7-H3 tonic signaling code
        "GSE192998",  # Protease SNIP CAR TIL
        # cytokine_drug (5)
        "GSE244180",  # Harvard Iberdomide CELMoD
        "GSE195814",  # UPenn in vivo CART19 + Venetoclax
        "GSE354023",  # Mainz Menin-i VTP-50469 T & NK WTA
        "GSE349791",  # UPenn Day-44 intermittent huCART19
        "GSE274905",  # Dini 45-drug HGSOC pharmacotranscriptomics
        # crispr_lof (1)
        "GSE272886",  # Yale in vivo NR4A1+SOCS3 DKO vs SKO GBM CAR-T
    }
)
ALL_PERTURB_TEST_LOCO_V3_1: frozenset[str] = V2_PERTURB_TEST_LOCO | V3_1_NEW_PERTURB_TEST_LOCO
ALL_TEST_LOCO_V3_1: frozenset[str] = ALL_CLINICAL_TEST_LOCO_V3_1 | ALL_PERTURB_TEST_LOCO_V3_1

# Authoritative loco_group map across all 54 new cohorts (zero cross-version train/test center leaks!)
V3_1_LOCO_GROUP_MAP: dict[str, str] = {
    # 24 new clinical cohorts (including #229/#231 forensic updates)
    "GSE255850": "coh_il13ra2_cns",
    "GSE261235": "coh_il13ra2_cns",
    "GSE296419": "upenn_egfr_il13ra2_gbm",
    "GSE223071": "bcm_gd2_carnkt_nct03294954",
    "GSE224915": "mdacc_rezvani_carnk",
    "GSE345979": "allogene_cema_allo715",
    "GSE294601": "mskcc_cd371_il18_aml",
    "GSE324824": "uke_hamburg_ms_cd19",
    "GSE297676": "moffitt_jitc2025_yu",  # #231 live barcode check proved Moffitt independent of DFCI GSE273170
    "GSE309375": "upenn_ctl019_all",
    "GSE288357": "wuerzburg_bcma_bm_atlas",
    "GSE295634": "plagh_decitabine_cd19_nhl",
    "GSE246490": "mgh_broad_cd19_haradhvala",
    "GSE266486": "kaminski_blood2024_ball",  # #229: pediatric/YA B-ALL tisa-cel (NCT03369353)
    "GSE217245": "calgary_bcma_gprc5d",
    "GSE306092": "marcoux_glofit_bnhl_tce",
    "GSE314616": "corrado_blina_ball_tce",
    "GSE301286": "calgary_bcma_gprc5d",
    "GSE322796": "kethidi_ciltacel_enterocolitis",
    "GSE309403": "ho_ciltacel_cirae_csf",
    "GSE275947": "herzberg_apheresis_bnhl",
    "GSE283144": "braun_ciltacel_talquetamab",
    "GSE311890": "paruzzo_9yr_cd19_persistence",
    "GSE298012": "atanackovic_bcma_csf",
}

# Forensic clinical catalog overrides from #229/#231 (applied strictly on top of catalog JSON)
V3_1_CLINICAL_METADATA_OVERRIDES: dict[str, dict[str, Any]] = {
    "GSE266486": {
        "disease": "B_ALL",
        "product_name": "tisa-cel",
        "costim_domain": "4-1BBz",
        "construct_or_product": "tisa-cel_4-1BBz",
        "loco_group": "kaminski_blood2024_ball",
    },
    "GSE297676": {
        "loco_group": "moffitt_jitc2025_yu",
    },
    "GSE306092": {
        "default_compartment": "ex_vivo_PDLS",
        "is_ex_vivo_spheroid": True,
    },
    "GSE296419": {
        "exclude_baseline_pre_sample_regex": r"(?:^|[_\-])P1D0(?:$|[_\-])",
    },
}

# Built-in per-cohort file exclusion regexes (live verified against v3_1_raw_audit.json)
V3_1_FILE_EXCLUDE_REGEX: dict[str, str] = {
    # Clinical cohorts
    "GSE223071": r"cite_counts",                                        # Skip ADT CITE counts; keep rna_counts + processed_metadata
    "GSE255850": r"(?:\.rds(\.gz)?$|contig_annotations)",               # Keep 20 GEX+FB MEX triplets; skip TCR contig CSVs
    "GSE261235": r"(?:\.rds(\.gz)?$|contig_annotations)",               # Keep 20 GEX+CAR/FB MEX triplets; skip TCR contig CSVs
    "GSE296419": r"(?:\.rds(\.gz)?$|ffpe|bulk|contig_annotations)",     # Keep 65 CellBender .h5; skip VDJ contig CSVs
    "GSE275947": r"(?:contig_annotations|clonotypes|vdj)",              # Keep 12 feature_bc_matrix.h5
    "GSE297676": r"GSE297676_RAW\.tar$",                                # Dedicated paired rawcount.rds + meta.rds loader
    "GSE288357": r"(?:scanpy_obj\.h5ad|Seurat_obj\.RDS)$",              # Load combined_count_matrix.RDS only
    "GSE283144": r"GSE283144_RAW\.tar$",                                # RAW.tar has VDJ CSVs only; top-level 4 MTX triplets hold GEX
    "GSE345979": r"GSE345979_RAW\.tar$",                                # RAW.tar has VDJ/feature_ref CSVs only; top-level 4 MTX triplets hold GEX
    "GSE294601": r"_ADT_counts\.csv\.gz$",                              # Dedicated loader reads *_RNA_counts.csv.gz + *_cell_sample_assign.csv.gz
    "GSE295634": r"(?:contig_annotations|methylKit|methylation)",       # Keep 11 Patient_01..11 MTX triplets; skip TCR + methylation
    "GSE309375": r"(?:samplesheet|barcode\.sampleassignment|_exp\.csv\.gz$)",  # Keep 16 clinical .h5 (7 top-level + 9 RAW.tar); skip 48 bulk UOCB CSVs
    "GSE217245": r"(?:contig_annotations|clonotypes|vdj)",              # Keep 18 MTX triplets + 9 .h5 = 27 GEX samples
    # Perturbation cohorts
    "GSE252998": r"(?:\.mtx\.gz$|\.tsv\.gz$|raw_feature_bc_matrix\.h5$)",  # Keep strictly 9 *_filtered_feature_bc_matrix.h5 (no MTX/raw duplicates!)
    "GSE234347": r"(?:^|[_\-/])raw\.h5$|_raw_feature_bc_matrix",        # Keep strictly 8 *_filtered.h5
    "GSE272886": r"(?:spliced|unspliced)\.mtx(?:\.gz)?$",               # Keep strictly 4 *_matrix.mtx.gz
    "GSE192998": r"DESeq|TPM|bulk",                                     # Keep strictly single_cell_TIL_counts.csv.gz
    "GSE349791": r"(?:contig_annotations|clonotypes|vdj|tcr)",          # Keep strictly 6 GEX .h5 files
    "GSE354023": r"\.rds(\.gz)?$",                                      # Keep strictly 16 SampleTag MEX triplets inside RAW.tar
    "GSE193736": r"(?:ADT_counts|TCR_counts|ORF_screen_counts|bulk)",   # Dedicated OverCITE-seq loader reads GEX + ORF + HTO inside RAW.tar
}

# Built-in per-cohort file inclusion regexes (applied to extracted/candidate matrix paths)
V3_1_FILE_INCLUDE_REGEX: dict[str, str] = {
    "GSE311890": r"seurat_9p_TCR_harmony\.rds$",  # Integrated peak + 9.3yr PBMC Seurat object (README confirmed; skips subset RDS & raw zips)
}

# Cohorts where BOTH top-level files AND RAW.tar must be scanned together
V3_1_LOAD_BOTH_TOPLEVEL_AND_TAR: frozenset[str] = frozenset({"GSE309375"})

# Cohorts whose CRISPR/ORF perturbations are gain-of-function / knock-in / ORF-OE
V3_1_GOF_COHORTS: frozenset[str] = frozenset(
    {
        "GSE193736",  # orf_oe (33 ORFs vs tNGFR)
        "GSE143417",  # crispr_ki (36 TRAC PoKI constructs vs tNGFR)
        "GSE252998",  # crispr_ki (IL-15, IL-21, IL-15/21 vs mock)
        "GSE298054",  # crispr_ki (CISH-KO/IL-15-KI vs LV CAR-NK)
        "GSE309799",  # orf_oe (OR7A10 vs OR7A10_stop)
        "GSE339293",  # crispr_ki (BCMA_UEC vs std CD8+ BCMA CAR-T)
        "GSE249316",  # crispr_ki (B2M-HLA-E KI vs CAR-KI B2M-KO)
    }
)

# Dual-polarity cohorts (contains BOTH CRISPRa GOF and CRISPRi LOF arms!)
V3_1_DUAL_POLARITY_COHORTS: frozenset[str] = frozenset({"GSE218985"})

# Known single-milestone v3.1 clinical cohorts
V3_1_DEFAULT_TIMEPOINT: dict[str, str] = {
    "GSE297676": "infusion",
    "GSE255850": "infusion",
    "GSE309375": "pre",
    "GSE275947": "pre",
    "GSE314616": "pre",
    "GSE288357": "late_post",
    "GSE322796": "late_post",
    "GSE309403": "early_post",
    "GSE298012": "early_post",
    "GSE345979": "infusion",
    "GSE295634": "infusion",
}

# Exact verified NCBI GEO SOFT GSM lookup maps:
# cohort_id -> {gsm_id: {"pert": ..., "ptype": ..., "arm": ..., "donor": ..., "timepoint": ..., "patient": ...}}
V3_1_EXACT_GSM_MAP: dict[str, dict[str, dict[str, str]]] = {
    "GSE252998": {
        "GSM8012207": {"pert": "NT_CTRL", "ptype": "control", "arm": "iCART_d14", "donor": "iCART"},
        "GSM8012208": {"pert": "IL15", "ptype": "crispr_ki", "arm": "iCART_d14", "donor": "iCART"},
        "GSM8012209": {"pert": "IL21", "ptype": "crispr_ki", "arm": "iCART_d14", "donor": "iCART"},
        "GSM8012210": {"pert": "IL15+IL21", "ptype": "crispr_ki", "arm": "iCART_d14", "donor": "iCART"},
        "GSM8012211": {"pert": "IL15+IL21", "ptype": "crispr_ki", "arm": "iCART_d21", "donor": "iCART"},
        "GSM8012212": {"pert": "NT_CTRL", "ptype": "control", "arm": "primary_CD8_d14", "donor": "primary_CD8"},
        "GSM8012213": {"pert": "NT_CTRL", "ptype": "control", "arm": "primary_CD8_d21", "donor": "primary_CD8"},
        "GSM8012214": {"pert": "IL15+IL21", "ptype": "crispr_ki", "arm": "primary_CD8_d14", "donor": "primary_CD8"},
        "GSM8012215": {"pert": "IL15+IL21", "ptype": "crispr_ki", "arm": "primary_CD8_d21", "donor": "primary_CD8"},
    },
    "GSE216286": {
        "GSM6665988": {"pert": "NT_CTRL", "ptype": "control", "arm": "Unstim"},
        "GSM6665989": {"pert": "NT_CTRL", "ptype": "control", "arm": "Stim"},
        "GSM6665990": {"pert": "ZAP70_LINK_CAR", "ptype": "car_construct", "arm": "Unstim"},
        "GSM6665991": {"pert": "ZAP70_LINK_CAR", "ptype": "car_construct", "arm": "Stim"},
    },
    "GSE313971": {
        "GSM9378667": {"pert": "NT_CTRL", "ptype": "control", "arm": "Rest", "donor": "TR1"},
        "GSM9378668": {"pert": "CD22_HA-SL", "ptype": "car_construct", "arm": "Rest", "donor": "TR1"},
        "GSM9378669": {"pert": "CD22_HA-LL", "ptype": "car_construct", "arm": "Rest", "donor": "TR1"},
        "GSM9378670": {"pert": "NT_CTRL", "ptype": "control", "arm": "CD22_Stim", "donor": "TR1"},
        "GSM9378671": {"pert": "CD22_HA-SL", "ptype": "car_construct", "arm": "CD22_Stim", "donor": "TR1"},
        "GSM9378672": {"pert": "CD22_HA-LL", "ptype": "car_construct", "arm": "CD22_Stim", "donor": "TR1"},
        "GSM9378673": {"pert": "NT_CTRL", "ptype": "control", "arm": "Rest", "donor": "TR2"},
        "GSM9378674": {"pert": "CD22_HA-SL", "ptype": "car_construct", "arm": "Rest", "donor": "TR2"},
        "GSM9378675": {"pert": "CD22_HA-LL", "ptype": "car_construct", "arm": "Rest", "donor": "TR2"},
        "GSM9378676": {"pert": "NT_CTRL", "ptype": "control", "arm": "CD22_Stim", "donor": "TR2"},
        "GSM9378677": {"pert": "CD22_HA-SL", "ptype": "car_construct", "arm": "CD22_Stim", "donor": "TR2"},
        "GSM9378678": {"pert": "CD22_HA-LL", "ptype": "car_construct", "arm": "CD22_Stim", "donor": "TR2"},
    },
    "GSE349791": {
        "GSM10101544": {"pert": "NT_CTRL", "ptype": "control", "arm": "huCART19", "donor": "ND650"},
        "GSM10101546": {"pert": "IntermittentStim_D44_CD8", "ptype": "chronic_stim", "arm": "huCART19", "donor": "ND650"},
        "GSM10101548": {"pert": "IntermittentStim_D44_DNT", "ptype": "chronic_stim", "arm": "huCART19", "donor": "ND650"},
        "GSM10101550": {"pert": "NT_CTRL", "ptype": "control", "arm": "huCART19", "donor": "ND676"},
        "GSM10101552": {"pert": "IntermittentStim_D44_CD8", "ptype": "chronic_stim", "arm": "huCART19", "donor": "ND676"},
        "GSM10101554": {"pert": "IntermittentStim_D44_DNT", "ptype": "chronic_stim", "arm": "huCART19", "donor": "ND676"},
    },
    "GSE272886": {
        "GSM8414089": {"pert": "NR4A1+SOCS3", "ptype": "crispr_combo", "arm": "U87_GBM_TIL", "donor": "B0"},
        "GSM8414090": {"pert": "NR4A1", "ptype": "crispr_ko", "arm": "U87_GBM_TIL", "donor": "B0"},
        "GSM8414091": {"pert": "SOCS3", "ptype": "crispr_ko", "arm": "U87_GBM_TIL", "donor": "B0"},
        "GSM8414092": {"pert": "NT_CTRL", "ptype": "control", "arm": "U87_GBM_TIL", "donor": "B0"},
    },
    "GSE249316": {
        "GSM7933938": {"pert": "NT_CTRL", "ptype": "control", "arm": "pre_pNK", "donor": "pNK"},
        "GSM7933939": {"pert": "B2M-HLA-E_KI", "ptype": "crispr_ki", "arm": "pre_infusion", "donor": "Lot1"},
        "GSM7933940": {"pert": "B2M-HLA-E_KI", "ptype": "crispr_ki", "arm": "pre_infusion", "donor": "Lot2"},
        "GSM7933941": {"pert": "NT_CTRL", "ptype": "control", "arm": "post_noNK", "donor": "Lot1"},
        "GSM7933942": {"pert": "NT_CTRL", "ptype": "control", "arm": "post_noNK", "donor": "Lot1"},
        "GSM7933943": {"pert": "NT_CTRL", "ptype": "control", "arm": "post_pNK", "donor": "Lot1"},
        "GSM7933944": {"pert": "NT_CTRL", "ptype": "control", "arm": "post_pNK", "donor": "Lot1"},
        "GSM7933945": {"pert": "NT_CTRL", "ptype": "control", "arm": "post_pNK", "donor": "Lot1"},
        "GSM7933946": {"pert": "B2M-HLA-E_KI", "ptype": "crispr_ki", "arm": "post_noNK", "donor": "Lot1"},
        "GSM7933947": {"pert": "B2M-HLA-E_KI", "ptype": "crispr_ki", "arm": "post_noNK", "donor": "Lot1"},
        "GSM7933948": {"pert": "B2M-HLA-E_KI", "ptype": "crispr_ki", "arm": "post_pNK", "donor": "Lot1"},
        "GSM7933949": {"pert": "B2M-HLA-E_KI", "ptype": "crispr_ki", "arm": "post_pNK", "donor": "Lot1"},
        "GSM7933950": {"pert": "B2M-HLA-E_KI", "ptype": "crispr_ki", "arm": "post_pNK", "donor": "Lot1"},
        "GSM7933951": {"pert": "B2M-HLA-E_KI", "ptype": "crispr_ki", "arm": "post_noNK", "donor": "Lot2"},
        "GSM7933952": {"pert": "B2M-HLA-E_KI", "ptype": "crispr_ki", "arm": "post_noNK", "donor": "Lot2"},
        "GSM7933953": {"pert": "B2M-HLA-E_KI", "ptype": "crispr_ki", "arm": "post_pNK", "donor": "Lot2"},
        "GSM7933954": {"pert": "B2M-HLA-E_KI", "ptype": "crispr_ki", "arm": "post_pNK", "donor": "Lot2"},
        "GSM7933955": {"pert": "B2M-HLA-E_KI", "ptype": "crispr_ki", "arm": "post_pNK", "donor": "Lot2"},
    },
    "GSE288434": {
        "GSM8767695": {"pert": "NT_CTRL", "ptype": "control", "arm": "CART19_mfg", "donor": "D01"},
        "GSM8767696": {"pert": "NT_CTRL", "ptype": "control", "arm": "CART19_mfg", "donor": "D02"},
        "GSM8767697": {"pert": "NT_CTRL", "ptype": "control", "arm": "CART19_mfg", "donor": "D03"},
        "GSM8767698": {"pert": "Venetoclax", "ptype": "drug", "arm": "CART19_mfg", "donor": "D01"},
        "GSM8767699": {"pert": "Venetoclax", "ptype": "drug", "arm": "CART19_mfg", "donor": "D02"},
        "GSM8767700": {"pert": "Venetoclax", "ptype": "drug", "arm": "CART19_mfg", "donor": "D03"},
    },
    "GSE309799": {
        "GSM9282394": {"pert": "OR7A10", "ptype": "orf_oe", "arm": "HT29_d3", "donor": "B0"},
        "GSM9282395": {"pert": "NT_CTRL", "ptype": "control", "arm": "HT29_d3", "donor": "B0"},
    },
    "GSE298054": {
        "GSM9006032": {"pert": "NT_CTRL", "ptype": "control", "arm": "in_vitro", "donor": "Rep1"},
        "GSM9006033": {"pert": "NT_CTRL", "ptype": "control", "arm": "in_vitro", "donor": "Rep2"},
        "GSM9006034": {"pert": "NT_CTRL", "ptype": "control", "arm": "in_vitro", "donor": "Rep3"},
        "GSM9006035": {"pert": "CISH_KO_IL15_KI", "ptype": "crispr_ki", "arm": "in_vitro", "donor": "Rep1"},
        "GSM9006036": {"pert": "CISH_KO_IL15_KI", "ptype": "crispr_ki", "arm": "in_vitro", "donor": "Rep2"},
        "GSM9006037": {"pert": "CISH_KO_IL15_KI", "ptype": "crispr_ki", "arm": "in_vitro", "donor": "Rep3"},
    },
    "GSE195814": {
        "GSM5851314": {"pert": "NT_CTRL", "ptype": "control", "arm": "OCILy18_wk2", "donor": "B0"},
        "GSM5851315": {"pert": "Venetoclax", "ptype": "drug", "arm": "OCILy18_wk2", "donor": "B0"},
    },
    "GSE305987": {
        "GSM9191278": {"pert": "NT_CTRL", "ptype": "control", "arm": "Day12_IP", "donor": "B0"},
        "GSM9191279": {"pert": "B7H3_376.96_CAR", "ptype": "car_construct", "arm": "Day12_IP", "donor": "B0"},
        "GSM9191280": {"pert": "B7H3_MGA271_CAR", "ptype": "car_construct", "arm": "Day12_IP", "donor": "B0"},
        "GSM9191281": {"pert": "B7H3_Hu8H9_CAR", "ptype": "car_construct", "arm": "Day12_IP", "donor": "B0"},
    },
    "GSE351007": {
        "GSM10125625": {"pert": "NT_CTRL", "ptype": "control", "arm": "Day30_in_vivo", "donor": "B0"},
        "GSM10125626": {"pert": "CD3z_ITAM_A", "ptype": "car_construct", "arm": "Day30_in_vivo", "donor": "B0"},
        "GSM10125627": {"pert": "CD3z_ITAM_B", "ptype": "car_construct", "arm": "Day30_in_vivo", "donor": "B0"},
        "GSM10125628": {"pert": "CD3z_ITAM_C", "ptype": "car_construct", "arm": "Day30_in_vivo", "donor": "B0"},
    },
    "GSE278612": {
        "GSM8551251": {"pert": "NT_CTRL", "ptype": "control", "arm": "CD19_CART", "donor": "B0"},
        "GSM8551252": {"pert": "ITK", "ptype": "crispr_ko", "arm": "CD19_CART", "donor": "B0"},
    },
    "GSE218985": {
        "GSM6761464": {"ptype": "crispr_i", "arm": "CRISPRi", "donor": "D1"},
        "GSM6761465": {"ptype": "crispr_i", "arm": "CRISPRi", "donor": "D2"},
        "GSM6761466": {"ptype": "crispr_i", "arm": "CRISPRi", "donor": "D3"},
        "GSM6761467": {"ptype": "crispr_a", "arm": "CRISPRa", "donor": "D1"},
        "GSM6761468": {"ptype": "crispr_a", "arm": "CRISPRa", "donor": "D2"},
        "GSM6761469": {"ptype": "crispr_a", "arm": "CRISPRa", "donor": "D3"},
    },
    "GSE301286": {
        "GSM9080083": {"patient": "MM-10", "timepoint": "pre"},
        "GSM9080084": {"patient": "MM-10", "timepoint": "relapse"},
        "GSM9080085": {"patient": "MM-20", "timepoint": "pre"},
        "GSM9080086": {"patient": "MM-20", "timepoint": "relapse"},
    },
    "GSE217245": {
        "GSM6709993": {"patient": "PT2", "timepoint": "pre"},
        "GSM6709995": {"patient": "PT2", "timepoint": "late_post"},
        "GSM6709997": {"patient": "PT3", "timepoint": "pre"},
        "GSM6709999": {"patient": "PT3", "timepoint": "late_post"},
        "GSM6710001": {"patient": "PT6", "timepoint": "pre"},
        "GSM6710003": {"patient": "PT6", "timepoint": "late_post"},
        "GSM6710005": {"patient": "PT7", "timepoint": "pre"},
        "GSM6710007": {"patient": "PT7", "timepoint": "late_post"},
        "GSM6710009": {"patient": "PT15", "timepoint": "pre"},
        "GSM6710011": {"patient": "PT15", "timepoint": "relapse"},
        "GSM6710013": {"patient": "PT16", "timepoint": "pre"},
        "GSM6710015": {"patient": "PT16", "timepoint": "late_post"},
        "GSM6710017": {"patient": "PT17", "timepoint": "pre"},
        "GSM6710019": {"patient": "PT17", "timepoint": "relapse"},
        "GSM6710021": {"patient": "PT18", "timepoint": "pre"},
        "GSM6710023": {"patient": "PT18", "timepoint": "late_post"},
        "GSM6710025": {"patient": "PT19", "timepoint": "pre"},
        "GSM6710027": {"patient": "PT19", "timepoint": "relapse"},
        "GSM6710029": {"patient": "CART_1", "timepoint": "pre"},
        "GSM6710030": {"patient": "CART_2", "timepoint": "pre"},
        "GSM6710031": {"patient": "CART_3", "timepoint": "pre"},
        "GSM6710032": {"patient": "CART_4", "timepoint": "pre"},
        "GSM6710033": {"patient": "CART_5", "timepoint": "pre"},
        "GSM6710034": {"patient": "CART_6", "timepoint": "pre"},
        "GSM6710035": {"patient": "CART_7", "timepoint": "pre"},
        "GSM6710036": {"patient": "CART_8", "timepoint": "pre"},
        "GSM6710037": {"patient": "CART_9", "timepoint": "pre"},
    },
}

# Exact GEO SOFT SampleTag -> (lineage, donor, pert, ptype) for GSE354023
GSE354023_TAG_MAP: dict[tuple[str, int], dict[str, str]] = {
    ("NK", 1): {"donor": "DonorA", "pert": "NT_CTRL", "ptype": "control", "arm": "NK"},
    ("NK", 2): {"donor": "DonorA", "pert": "VTP-50469", "ptype": "drug", "arm": "NK"},
    ("NK", 3): {"donor": "DonorB", "pert": "NT_CTRL", "ptype": "control", "arm": "NK"},
    ("NK", 4): {"donor": "DonorB", "pert": "VTP-50469", "ptype": "drug", "arm": "NK"},
    ("NK", 5): {"donor": "DonorC", "pert": "NT_CTRL", "ptype": "control", "arm": "NK"},
    ("NK", 6): {"donor": "DonorC", "pert": "VTP-50469", "ptype": "drug", "arm": "NK"},
    ("NK", 7): {"donor": "DonorE", "pert": "NT_CTRL", "ptype": "control", "arm": "NK"},
    ("NK", 8): {"donor": "DonorE", "pert": "VTP-50469", "ptype": "drug", "arm": "NK"},
    ("T", 5): {"donor": "DonorA", "pert": "NT_CTRL", "ptype": "control", "arm": "T"},
    ("T", 6): {"donor": "DonorA", "pert": "VTP-50469", "ptype": "drug", "arm": "T"},
    ("T", 7): {"donor": "DonorB", "pert": "NT_CTRL", "ptype": "control", "arm": "T"},
    ("T", 8): {"donor": "DonorB", "pert": "VTP-50469", "ptype": "drug", "arm": "T"},
    ("T", 9): {"donor": "DonorC", "pert": "NT_CTRL", "ptype": "control", "arm": "T"},
    ("T", 10): {"donor": "DonorC", "pert": "VTP-50469", "ptype": "drug", "arm": "T"},
    ("T", 11): {"donor": "DonorE", "pert": "NT_CTRL", "ptype": "control", "arm": "T"},
    ("T", 12): {"donor": "DonorE", "pert": "VTP-50469", "ptype": "drug", "arm": "T"},
}

# Exact GSE179767 CARPOOL HTO tag -> construct map (verified from features.tsv.gz + sample_metadata.txt.gz)
GSE179767_HTO_MAP: dict[str, tuple[str, str]] = {
    "HASH_SAMPLE_1": ("NT_CTRL", "control"),
    "BC1": ("NT_CTRL", "control"),
    "HASH_SAMPLE_2": ("BBz", "car_construct"),
    "BC2": ("BBz", "car_construct"),
    "HASH_SAMPLE_3": ("Var1", "car_construct"),
    "BC3": ("Var1", "car_construct"),
    "HASH_SAMPLE_4": ("Var3", "car_construct"),
    "BC4": ("Var3", "car_construct"),
}

# Known v3.1 CAR construct reference/control tokens (promoted to control if no mock/UTD exists)
V3_1_CAR_CONSTRUCT_CONTROLS: dict[str, tuple[str, ...]] = {
    "GSE216286": ("BBZ", "41BBZ", "4-1BBZ", "CD19BBZ"),
    "GSE228127": ("FGFR4-28HTM-BBZ", "FGFR4_28HTM_BBZ", "CAR_1", "CAR1"),
    "GSE234347": ("CAR-T", "CART", "CAR_T", "WT_CAR", "39A"),
    "GSE310399": ("BCMA_ABECMA", "ABECMA", "IDE-CEL", "CD22_M971", "M971", "WT"),
    "GSE313971": ("SA-SL", "SASL", "SA_SL"),
    "GSE179767": ("UNTRANSDUCED_UNSTIMULATED", "UNTRANSDUCED", "UTD"),
    "GSE289201": ("TRUNCATED", "NONE", "EMPTY", "MOCK"),
    "GSE351007": ("ITAM_WT", "WT", "CD3Z_WT"),
    "GSE305987": ("CTRL", "CONTROL", "UTD", "CTRL_T"),
    "GSE192998": ("CONST-TIL", "CONST_TIL", "CONST", "CONSTITUTIVE"),
}

# Canonical control aliases added for v3.1 perturbation screens
V3_1_EXTRA_CONTROL_TOKENS: frozenset[str] = frozenset(
    {
        "TNGFR", "OR7A10_STOP", "OR7A10STOP", "STOP", "GTC", "NT-KO", "NT_KO", "NTKO",
        "LV_CAR", "LV", "MOCK_CART", "CONST-TIL", "CONST_TIL", "CONST",
        "TRUNCATED", "NONE", "CONT", "CAR_KI_B2M_KO", "B2M_KO", "STD_BCMA_CART",
        "ITAM_WT", "SA-SL", "BBZ", "BCMA_ABECMA", "CD22_M971", "DAY0", "D0", "BASELINE", "PRE",
    }
)


def maybe_double_gzip_bytes(path: Path) -> bytes:
    """Reads bytes from a plain, single-gzipped, or double-gzipped file (handles GSE345979_Cema_cel_Lot1_AP!)."""
    raw = path.read_bytes()
    depth = 0
    while len(raw) >= 2 and raw[:2] == b"\x1f\x8b" and depth < 4:
        raw = gzip.decompress(raw)
        depth += 1
    return raw


def maybe_double_gzip_open(path: Path, mode: str = "rt", encoding: str = "utf-8"):
    """Returns a readable text or binary stream automatically unwrapping 0, 1, or 2+ gzip layers."""
    data = maybe_double_gzip_bytes(path)
    if "b" in mode:
        return io.BytesIO(data)
    return io.StringIO(data.decode(encoding, errors="replace"))


def read_xlsx_stdlib(xlsx_path: Path, sheet_index: int = 0) -> pd.DataFrame:
    """Reads an Excel .xlsx sheet using ONLY Python stdlib (zipfile + xml.etree.ElementTree), zero openpyxl dep."""
    ns_main = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        names = set(zf.namelist())
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall("m:si", ns_main):
                txt = "".join(t.text or "" for t in si.findall(".//m:t", ns_main))
                shared_strings.append(txt)

        sheet_files = sorted(
            n for n in names if re.match(r"^xl/worksheets/sheet\d+\.xml$", n)
        )
        if not sheet_files:
            return pd.DataFrame()
        sheet_xml = sheet_files[min(sheet_index, len(sheet_files) - 1)]
        root = ET.fromstring(zf.read(sheet_xml))

        def _col_ref_to_idx(ref: str) -> int:
            letters = re.sub(r"[^A-Z]", "", ref.upper())
            idx = 0
            for ch in letters:
                idx = idx * 26 + (ord(ch) - ord("A") + 1)
            return max(0, idx - 1)

        rows_data: list[dict[int, str]] = []
        max_col = 0
        for row_el in root.findall(".//m:sheetData/m:row", ns_main):
            row_map: dict[int, str] = {}
            for c_el in row_el.findall("m:c", ns_main):
                c_ref = c_el.attrib.get("r", "")
                c_idx = _col_ref_to_idx(c_ref) if c_ref else len(row_map)
                c_type = c_el.attrib.get("t", "")
                v_el = c_el.find("m:v", ns_main)
                is_el = c_el.find("m:is", ns_main)
                val = ""
                if c_type == "s" and v_el is not None and v_el.text is not None:
                    si_i = int(v_el.text)
                    val = shared_strings[si_i] if 0 <= si_i < len(shared_strings) else ""
                elif c_type == "inlineStr" and is_el is not None:
                    val = "".join(t.text or "" for t in is_el.findall(".//m:t", ns_main))
                elif v_el is not None and v_el.text is not None:
                    val = v_el.text
                row_map[c_idx] = val.strip()
                if c_idx > max_col:
                    max_col = c_idx
            if any(v != "" for v in row_map.values()):
                rows_data.append(row_map)

        if not rows_data:
            return pd.DataFrame()
        header = [rows_data[0].get(c, f"col_{c}") or f"col_{c}" for c in range(max_col + 1)]
        body = [[rm.get(c, "") for c in range(max_col + 1)] for rm in rows_data[1:]]
        return pd.DataFrame(body, columns=header)


def demux_count_matrix_to_calls(
    count_mat: np.ndarray,
    feature_labels: list[str],
    min_umi: float = 3.0,
    min_frac: float = 0.70,
    min_ratio_top2: float = 2.0,
) -> list[str]:
    """Vectorized singlet caller for CRISPR Guide Capture, ORF counts, or HTO matrices (cells x features)."""
    n_cells, n_feat = count_mat.shape
    if n_cells == 0 or n_feat == 0:
        return ["UNKNOWN"] * n_cells
    if n_feat == 1:
        v = count_mat[:, 0]
        return [feature_labels[0] if v[i] >= min_umi else "UNKNOWN" for i in range(n_cells)]

    tot = count_mat.sum(axis=1)
    order = np.argsort(-count_mat, axis=1)
    rows = np.arange(n_cells)
    top1 = count_mat[rows, order[:, 0]]
    top2 = count_mat[rows, order[:, 1]]
    frac = top1 / np.maximum(tot, 1e-6)
    ok = (top1 >= min_umi) & (frac >= min_frac) & (top1 >= min_ratio_top2 * np.maximum(top2, 1.0))
    multi = (top1 >= min_umi) & (~ok) & (top2 >= min_umi)
    out: list[str] = []
    for i in range(n_cells):
        if ok[i]:
            out.append(str(feature_labels[int(order[i, 0])]))
        elif multi[i]:
            out.append("MULTI_GUIDE")
        else:
            out.append("UNKNOWN")
    return out


def extract_gsm_id(text: str) -> str:
    m = re.search(r"(GSM\d+)", str(text), re.IGNORECASE)
    return m.group(1).upper() if m else ""


def infer_v3_1_sample_perturbation(sample_name: str, cohort_id: str, cat_ptype: str) -> tuple[str, str, str]:
    """Returns (perturbation_name, perturbation_type_override_or_empty, stim_arm_or_empty) for v3.1 sample-level cohorts."""
    raw = str(sample_name).strip()
    gsm = extract_gsm_id(raw)

    # 0. Exact GSE354023 SampleTag lookup (verified verbatim from GEO SOFT)
    if cohort_id == "GSE354023":
        raw_low = raw.lower()
        lineage = "NK" if ("nk" in raw_low or gsm == "GSM10186867") else ("T" if ("tcell" in raw_low or gsm == "GSM10186868") else "")
        m_st = re.search(r"sampletag0*(\d+)|tag0*(\d+)", raw_low)
        if lineage and m_st:
            tag_num = int(m_st.group(1) or m_st.group(2))
            info = GSE354023_TAG_MAP.get((lineage, tag_num))
            if info:
                return info["pert"], info["ptype"], f"{info['arm']}__{info['donor']}"

    # 1. Exact GSM lookup for coded-filename cohorts (verified verbatim from GEO SOFT)
    if cohort_id in V3_1_EXACT_GSM_MAP and gsm in V3_1_EXACT_GSM_MAP[cohort_id]:
        rec = V3_1_EXACT_GSM_MAP[cohort_id][gsm]
        if "pert" in rec or "ptype" in rec:
            return rec.get("pert", ""), rec.get("ptype", ""), rec.get("arm", "")

    s = re.sub(r"^GSM\d+[_\-]", "", raw, flags=re.IGNORECASE)
    tok = re.sub(r"[_\-\.]+", " ", s).strip()
    low = tok.lower()
    raw_low = raw.lower()

    # 2. Filename pattern fallbacks (handles cohorts with descriptive filenames)
    if cohort_id == "GSE339293":
        arm = "Stimulated" if re.search(r"\bstim", low) else ("Resting" if re.search(r"\brest", low) else "default")
        if "uec" in low:
            return "BCMA_UEC", "crispr_ki", arm
        if "car" in low or "cd8" in low or "ctrl" in low or "std" in low:
            return "NT_CTRL", "control", arm

    elif cohort_id == "GSE228127":
        if "biciscar" in low and ("28z" in low or "biciscar_5" in raw_low or "car_5" in raw_low):
            return "FGFR4-28HTM-28z_CD276-8HTM-BBz_BiCisCAR", "car_construct", "RMS_TIL"
        if "biciscar" in low or "biciscar_4" in raw_low:
            return "FGFR4-28HTM-BBz_CD276-8HTM-BBz_BiCisCAR", "car_construct", "RMS_TIL"
        if "fgfr4" in low and "28z" in low:
            return "FGFR4-28HTM-28z", "car_construct", "RMS_TIL"
        if "cd276" in low and "fgfr4" not in low:
            return "CD276-8HTM-BBz", "car_construct", "RMS_TIL"
        if "fgfr4" in low and "bbz" in low:
            return "NT_CTRL", "control", "RMS_TIL"

    elif cohort_id == "GSE234347":
        arm = "BM" if re.search(r"\b(bm|marrow)\b", low) else ("SP" if re.search(r"\b(sp|spleen)\b", low) else "default")
        if re.search(r"3cct|39d", low):
            return "CAR-3CCT", "car_construct", arm
        if re.search(r"2cct|39c", low):
            return "CAR-2CCT", "car_construct", arm
        if re.search(r"1cct|39b", low):
            return "CAR-1CCT", "car_construct", arm
        if re.search(r"39a|wt|ctrl|\bcar\s*t\b", low):
            return "NT_CTRL", "control", arm

    elif cohort_id == "GSE301717":
        if "mezi" in low:
            return "Mezigdomide", "drug", "MM_Tact"
        if "dmso" in low or "ctrl" in low or "veh" in low:
            return "NT_CTRL", "control", "MM_Tact"

    elif cohort_id == "GSE241457":
        if re.search(r"\b(cont|ctrl|control|wt|mock)\b", low):
            return "NT_CTRL", "control", "HER2_CART"
        if re.search(r"\b(ko|tko|nr4a)\b", low):
            return "NR4A1+NR4A2+NR4A3", "crispr_ko", "HER2_CART"

    return "", "", ""


def infer_v3_1_donor_from_sample(sample_name: str, cohort_id: str) -> str:
    """Extracts clean donor/patient ID for v3.1 cohorts with cohort-specific naming conventions."""
    raw = str(sample_name).strip()
    gsm = extract_gsm_id(raw)

    if cohort_id == "GSE354023":
        raw_low = raw.lower()
        lineage = "NK" if ("nk" in raw_low or gsm == "GSM10186867") else ("T" if ("tcell" in raw_low or gsm == "GSM10186868") else "")
        m_st = re.search(r"sampletag0*(\d+)|tag0*(\d+)", raw_low)
        if lineage and m_st:
            info = GSE354023_TAG_MAP.get((lineage, int(m_st.group(1) or m_st.group(2))))
            if info:
                return info["donor"]

    if cohort_id in V3_1_EXACT_GSM_MAP and gsm in V3_1_EXACT_GSM_MAP[cohort_id]:
        rec = V3_1_EXACT_GSM_MAP[cohort_id][gsm]
        if rec.get("patient"):
            return rec["patient"]
        if rec.get("donor"):
            return rec["donor"]

    s = re.sub(r"^GSM\d+[_\-]", "", raw, flags=re.IGNORECASE)
    if cohort_id == "GSE339293":
        m = re.search(r"donor[_\-]?(\d+)", s, re.IGNORECASE)
        if m:
            return f"Donor_{m.group(1)}"
    elif cohort_id == "GSE301717":
        m = re.search(r"\b(MM\d+)\b", s, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    elif cohort_id == "GSE143417":
        m = re.search(r"donor[_\-]?(\d+)", s, re.IGNORECASE)
        if m:
            return f"Donor{m.group(1)}"
    elif cohort_id == "GSE217245":
        m = re.search(r"\b(PT\d+|CART[_\-]?\d+)\b", s, re.IGNORECASE)
        if m:
            return m.group(1).upper().replace("-", "_")
    elif cohort_id == "GSE275947":
        m = re.search(r"\b(CF\d+|TC\d+)\b", s, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    elif cohort_id == "GSE309403":
        m = re.search(r"(251|439|470|492|P\d+)", s, re.IGNORECASE)
        if m:
            return f"P{m.group(1).lstrip('Pp')}"
    elif cohort_id == "GSE296419":
        m = re.search(r"(?:^|[_\-])(P\d+)(?:D\d+|[_\-]|$)", s, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    elif cohort_id == "GSE295634":
        m = re.search(r"(Patient[_\-]?\d+)", s, re.IGNORECASE)
        if m:
            return m.group(1).replace("-", "_")
    elif cohort_id == "GSE298012":
        m = re.search(r"(VB\d+)", s, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    elif cohort_id == "GSE322796":
        m = re.search(r"^([A-Za-z]+\d+)", s)
        if m:
            return m.group(1).upper()
    elif cohort_id == "GSE306092":
        m = re.search(r"^((?:t?FL|DLBCL)\d+)", s, re.IGNORECASE)
        if m:
            return m.group(1)
    elif cohort_id == "GSE283144":
        return "P1"
    elif cohort_id == "GSE345979":
        if "allo715" in s.lower():
            return "ALLO715"
        m = re.search(r"(Cema_cel_Lot\d+)", s, re.IGNORECASE)
        if m:
            return m.group(1)
    elif cohort_id == "GSE309375":
        m = re.search(r"(APH\d+|BM\d+)", s, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    return ""


def normalize_v3_1_perturbation_name(raw_pn: str, cohort_id: str) -> str:
    """Cohort-specific perturbation name normalizer for v3.1 cohorts (before generic HGNC canonicalization)."""
    s = str(raw_pn).strip()
    if not s:
        return "UNKNOWN"
    u = s.upper()
    if cohort_id == "GSE193736":
        if "TNGFR" in u or "NGFR" in u or "CTRL" in u:
            return "NT_CTRL"
        s = re.sub(r"[_\-](?:ORF|V\d+|\d+)$", "", s, flags=re.IGNORECASE).strip()
        return s
    if cohort_id == "GSE143417":
        if "," in s:
            return "UNKNOWN"
        if "TNGFR" in u or "NGFR" in u or u in ("GFP", "MCHERRY"):
            return "NT_CTRL"
        if u in ("NONE", "UNASSIGNED", "DOUBLETS", "DOUBLET", "NA", "NAN"):
            return "UNKNOWN"
        return s
    if cohort_id == "GSE289201":
        if "&" in s:
            # Co-transduced dual-lentivirus cells -> reject as MULTI_GUIDE so single-construct pairs stay pure
            return "UNKNOWN"
        if u in ("TRUNCATED", "NONE", "EMPTY", "MOCK"):
            return "NT_CTRL"
        return s
    if cohort_id == "GSE249316":
        if re.search(r"HLA[_\-]?E|CB[_\-]?012", u):
            return "B2M-HLA-E_KI"
        if re.search(r"B2M[_\-]?KO|CTRL|CONTROL|CAR[_\s]?KI", u):
            return "NT_CTRL"
        return s
    if cohort_id == "GSE244180":
        if re.search(r"IBER", u):
            return "Iberdomide"
        if u in ("DMSO", "NT", "VEH", "VEHICLE", "CTRL", "CONTROL"):
            return "NT_CTRL"
        return s
    if cohort_id == "GSE279945":
        if u in ("DMSO", "DIMETHYL SULFOXIDE", "VEHICLE", "CTRL"):
            return "NT_CTRL"
        return s
    if cohort_id == "GSE274905":
        if "DMSO" in u or u in ("CTRL", "CONTROL", "VEHICLE"):
            return "NT_CTRL"
        return s
    if cohort_id == "GSE192998":
        if "CONST" in u:
            return "NT_CTRL"
        if "SNIP" in u:
            return "SNIP_CAR"
        return s
    if cohort_id == "GSE179767":
        if u in GSE179767_HTO_MAP:
            return GSE179767_HTO_MAP[u][0]
        if "UNTRANSDUCED" in u or "UTD" in u:
            return "NT_CTRL"
        return s
    if cohort_id == "GSE310399":
        if "ABECMA" in u or "M971" in u or u in ("WT", "CTRL", "CONTROL"):
            return "NT_CTRL"
        if u in ("DOUBLET", "NEGATIVE", "UNASSIGNED", "UNKNOWN", "NA"):
            return "UNKNOWN"
        return s
    if cohort_id == "GSE216286":
        if "BBZ" in u:
            return "NT_CTRL"
        if "ZAP70" in u or "LINK" in u:
            return "ZAP70_LINK_CAR"
        return s
    return s
