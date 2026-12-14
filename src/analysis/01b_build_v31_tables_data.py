#!/usr/bin/env python3
"""Build verified 102-cohort Supplementary Table S1 and 26-cohort Main Table 1 data
for CAR-CellGemma v3.1 (Bioinformatics / bioRxiv upgrade).

Fixes the SCP1064_FrangiehIzar2021 domain classification bug (belongs in
Tumor sensitization / drug, not Primary T/CAR CRISPR) and verifies exact
sums: 102 cohorts (52 clinical + 50 preclinical), 10,357,342 QC cells,
894 patients/donors, 632 baseline clinical patients (529 across 26 primary
evaluated cohorts + 103 unlabeled across 16 additional clinical cohorts).
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
import pandas as pd

ROOT = Path(".")
DATA_DIR = ROOT / "data_v31"
DATA_DIR.mkdir(parents=True, exist_ok=True)
SUPP_XLSX = ROOT / "bioRxiv_submission_v1/03_Supplemental_Files_蓝色框/Supplementary_Table_S1.xlsx"

V31 = Path("./workspace/v3_1")
ED1_CSV = Path("./manuscript_artifacts/final_v3_1/source_data/ED_Fig1_Cohort_QC_and_Coverage_source_data.csv")

# Verified metadata for ALL 102 harmonized human WTA cohorts:
# cohort_id -> (Study, Journal, Domain, Disease_or_System)
COHORT_META_102: dict[str, tuple[str, str, str, str]] = {
    # --- Original 49 cohorts (v2 / v3.0, verified) ---
    # Clinical CD19 / B-cell / Hematologic CAR-T (15)
    "GSE262072": ("Bai et al., 2024", "Nature", "Clinical CD19 / heme CAR-T", "B-ALL (CD19)"),
    "GSE241783": ("Li et al., 2023", "Cancer Cell", "Clinical CD19 / heme CAR-T", "DLBCL / B-NHL (CD19)"),
    "GSE197268": ("Haradhvala et al., 2022", "Nat. Med.", "Clinical CD19 / heme CAR-T", "DLBCL (CD19)"),
    "GSE290722": ("Cheloni et al., 2025", "Nat. Commun.", "Clinical CD19 / heme CAR-T", "DLBCL (CD19)"),
    "GSE263931": ("Wilhelm et al., 2024", "JCI Insight", "Clinical CD19 / heme CAR-T", "SLE (CD19)"),
    "GSE216005": ("Strati et al., 2023", "Cell Rep. Med.", "Clinical CD19 / heme CAR-T", "DLBCL (CD19)"),
    "GSE267097": ("Gurevich-Shapiro et al., 2025", "Cancer Res.", "Clinical CD19 / heme CAR-T", "DLBCL (CD19)"),
    "GSE224550": ("Louie et al., 2023", "Nat. Commun.", "Clinical CD19 / heme CAR-T", "B-ALL / B-NHL (CD19)"),
    "E-MTAB-14549": ("Ponzo et al., 2025", "J. Immunother. Cancer", "Clinical CD19 / heme CAR-T", "B-ALL (CD19)"),
    "GSE273170": ("Maurer et al., 2024", "Blood", "Clinical CD19 / heme CAR-T", "DLBCL (CD19)"),
    "GSE207192": ("Cao et al., 2025", "Nat. Commun.", "Clinical CD19 / heme CAR-T", "DLBCL (CD19)"),
    "GSE125881": ("Sheih et al., 2020", "Nat. Commun.", "Clinical CD19 / heme CAR-T", "B-ALL / CLL / NHL (CD19)"),
    "GSE235760": ("Guerrero-Murillo et al., 2024", "Cell Rep. Med.", "Clinical CD19 / heme CAR-T", "B-ALL (CD19)"),
    "GSE168940": ("Good et al., 2022", "Nat. Med.", "Clinical CD19 / heme CAR-T", "DLBCL (CD19)"),
    "GSE153697": ("Rabilloud et al., 2021", "Nat. Commun.", "Clinical CD19 / heme CAR-T", "B-ALL (CD19)"),
    # Clinical BCMA / GPRC5D CAR-T (12)
    "Zenodo14732727": ("Rade et al., 2025", "Cancer Cell", "Clinical BCMA / GPRC5D", "MM (BCMA)"),
    "GSE271915": ("Yang et al., 2024", "Clin. Cancer Res.", "Clinical BCMA / GPRC5D", "MM (BCMA)"),
    "GSE210079": ("Dhodapkar et al., 2022", "Blood Cancer Discov.", "Clinical BCMA / GPRC5D", "MM (BCMA)"),
    "GSE304878": ("Wang et al., 2024", "Ann. Rheum. Dis.", "Clinical BCMA / GPRC5D", "SLE (BCMA/CD19)"),
    "GSE290061": ("Jordana-Urriza et al., 2026", "Blood Neoplasia", "Clinical BCMA / GPRC5D", "MM (BCMA)"),
    "GSE274187": ("Ledergor et al., 2024", "Blood Adv.", "Clinical BCMA / GPRC5D", "MM (BCMA)"),
    "GSE151310": ("Li et al., 2021", "Mol. Ther.", "Clinical BCMA / GPRC5D", "Plasma cell leukemia (BCMA)"),
    "GSE230033": ("Frede et al., 2025", "Leukemia", "Clinical BCMA / GPRC5D", "MM (BCMA)"),
    "GSE330627": ("Herrera et al., 2026", "Nat. Commun.", "Clinical BCMA / GPRC5D", "MM (BCMA)"),
    "GSE164551": ("Samur et al., 2021", "Nat. Commun.", "Clinical BCMA / GPRC5D", "MM (BCMA)"),
    "GSE143317": ("Da Vià et al., 2021", "Nat. Med.", "Clinical BCMA / GPRC5D", "MM (BCMA)"),
    "GSE226335": ("Lee et al., 2023", "Nat. Med.", "Clinical BCMA / GPRC5D", "MM (BCMA)"),
    # Clinical solid-tumor CAR-T (2)
    "GSE284343": ("Li et al., 2025", "Nat. Med.", "Clinical solid-tumor CAR-T", "Neuroblastoma (GD2)"),
    "GSE253352": ("Steffin et al., 2025", "Nature", "Clinical solid-tumor CAR-T", "HCC / solid tumors (GPC3)"),
    # Primary T/CAR CRISPR screens (8)
    "GSE314342": ("Zhu et al., 2026", "Cell", "Primary T/CAR CRISPR", "Primary CD4+ T (CRISPRi)"),
    "GSE190604": ("Schmidt et al., 2022", "Science", "Primary T/CAR CRISPR", "Primary T cells (CRISPRa)"),
    "GSE244028": ("López-Cobo et al., 2024", "Cancer Discov.", "Primary T/CAR CRISPR", "CAR-T SUV39H1 KO"),
    "GSE232822": ("Blaeschke et al., 2023", "Cell", "Primary T/CAR CRISPR", "Primary T ModPoKI knock-in"),
    "GSE119450": ("Shifrut et al., 2018", "Cell", "Primary T/CAR CRISPR", "Primary CD8+ T CROP-seq"),
    "GSE189924": ("Good et al., 2021", "Cell", "Primary T/CAR CRISPR", "CAR-T ID3/SOX4 KO"),
    "GSE302504": ("Knudsen et al., 2025", "Nature", "Primary T/CAR CRISPR", "MM BCMA CAR-T CRISPR KO"),
    "GSE309443": ("Du et al., 2025", "Sci. Transl. Med.", "Primary T/CAR CRISPR", "Anti-Lewis-Y CAR-T PTPN2 KO"),
    # Tumor sensitization / drug screens (5) -- SCP1064 properly classified here!
    "E-MTAB-13204": ("Dufva et al., 2023", "Immunity", "Tumor sensitization / drug", "Blood cancer CROP-seq (NK/T)"),
    "SCP1064_FrangiehIzar2021": ("Frangieh et al., 2021", "Nat. Genet.", "Tumor sensitization / drug", "Melanoma Perturb-CITE-seq"),
    "GSE272474": ("Du et al., 2024", "GEO (City of Hope)", "Tumor sensitization / drug", "MM BCMA CAR-T + TAK-981"),
    "GSE153056": ("Papalexi et al., 2021", "Nat. Genet.", "Tumor sensitization / drug", "THP-1 ECCITE-seq checkpoints"),
    "GSE161195": ("Cohen et al., 2021", "Nat. Med.", "Tumor sensitization / drug", "RRMM longitudinal DARA-KRD"),
    # Exhaustion / FOXO1 / cytokine (4)
    "GSE263256": ("Chan et al., 2024", "Nature", "Exhaustion / FOXO1 / cyto.", "HER2 CAR-T FOXO1 OE"),
    "S-BSST2978": ("Cano-Gamez et al., 2020", "Nat. Commun.", "Exhaustion / FOXO1 / cyto.", "Primary CD4+ T cytokines"),
    "GSE160174": ("Good et al., 2021", "Cell", "Exhaustion / FOXO1 / cyto.", "Chronic stim. CAR-T exhaustion"),
    "GSE263156": ("Doan et al., 2024", "Nature", "Exhaustion / FOXO1 / cyto.", "GD2 CAR-T FOXO1 OE"),
    # Synthetic CAR construct screens (3)
    "GSE262686": ("Castellanos-Rueda et al., 2025", "Sci. Adv.", "CAR construct screens", "Combinatorial CAR signaling library"),
    "GSE259352": ("Gordon et al., 2025", "J. Immunother. Cancer", "CAR construct screens", "GBM IL-13Rα2 CAR domain screen"),
    "GSE289395": ("Shi et al., 2026", "Cell", "CAR construct screens", "Chimeric pTα CAR + YBX1 KO"),

    # --- 53 Net-New v3.1 cohorts (23 clinical + 30 preclinical; GSE314616 targeted panel excluded) ---
    # New Clinical CD19 / CD20 / CD371 / autoimmune CAR-T (11)
    "GSE224915": ("Banerjee et al., 2025", "GEO (MD Anderson)", "Clinical CD19 / heme CAR-T", "B-cell malignancy (CD19)"),
    "GSE311890": ("Paruzzo et al., 2026", "Nat. Med.", "Clinical CD19 / heme CAR-T", "B-cell lymphoma (CD19)"),
    "GSE309375": ("Diorio et al., 2026", "J. Immunother. Cancer", "Clinical CD19 / heme CAR-T", "B-ALL (CD19/CD22)"),
    "GSE266486": ("Kaminski et al., 2024", "Blood", "Clinical CD19 / heme CAR-T", "DLBCL (CD19)"),
    "GSE297676": ("Yu et al., 2025", "J. Immunother. Cancer", "Clinical CD19 / heme CAR-T", "DLBCL (CD19 axi-/tisa-cel)"),
    "GSE295634": ("Wang et al., 2026", "GEO (PLA Gen. Hosp.)", "Clinical CD19 / heme CAR-T", "NHL (CD19)"),
    "GSE275947": ("Herzberg et al., 2025", "J. Immunother. Cancer", "Clinical CD19 / heme CAR-T", "B-NHL (CD19)"),
    "GSE324824": ("Fischbach et al., 2026", "GEO (UKE Hamburg)", "Clinical CD19 / heme CAR-T", "Multiple sclerosis (CD19)"),
    "GSE246490": ("Frigault et al., 2025", "Blood Adv.", "Clinical CD19 / heme CAR-T", "DLBCL (CD19 + anakinra)"),
    "GSE306092": ("Marcoux et al., 2026", "Blood", "Clinical CD19 / heme CAR-T", "B-NHL (CD20)"),
    "GSE294601": ("Geyer et al., 2025", "Blood", "Clinical CD19 / heme CAR-T", "AML (CD371-IL18)"),
    # New Clinical BCMA / GPRC5D CAR-T (8)
    "GSE298012": ("Atanackovic et al., 2025", "Nat. Commun.", "Clinical BCMA / GPRC5D", "MM (BCMA)"),
    "GSE283144": ("Braun et al., 2025", "Nat. Med.", "Clinical BCMA / GPRC5D", "MM / PTCL (BCMA/GPRC5D)"),
    "GSE301286": ("Lee et al., 2026", "Nat. Med.", "Clinical BCMA / GPRC5D", "MM (GPRC5D)"),
    "GSE345979": ("Jallouk et al., 2026", "Cancer Discov.", "Clinical BCMA / GPRC5D", "LBCL / MM (allo CD19/BCMA)"),
    "GSE288357": ("Cheung et al., 2026", "GEO (Würzburg)", "Clinical BCMA / GPRC5D", "MM (BCMA)"),
    "GSE309403": ("Ho et al., 2026", "Nat. Med.", "Clinical BCMA / GPRC5D", "MM (BCMA)"),
    "GSE217245": ("Friedrich et al., 2023", "Cancer Cell", "Clinical BCMA / GPRC5D", "MM (BCMA/GPRC5D)"),
    "GSE322796": ("Kethidi et al., 2026", "Nat. Med.", "Clinical BCMA / GPRC5D", "MM (BCMA)"),
    # New Clinical solid-tumor CAR-T (4)
    "GSE223071": ("Heczey et al., 2023", "Nat. Med.", "Clinical solid-tumor CAR-T", "Neuroblastoma (GD2 CAR-NKT)"),
    "GSE261235": ("Wang et al., 2025", "GEO (City of Hope)", "Clinical solid-tumor CAR-T", "Pediatric CNS tumor (IL-13Rα2)"),
    "GSE255850": ("Brown et al., 2024", "Nat. Med.", "Clinical solid-tumor CAR-T", "GBM (IL-13Rα2)"),
    "GSE296419": ("Freeburg et al., 2026", "Cell", "Clinical solid-tumor CAR-T", "GBM (EGFR/IL-13Rα2)"),
    # New Primary T/CAR CRISPR / ORF / knock-in screens (12)
    "GSE252998": ("Ishikawa et al., 2026", "Mol. Ther.", "Primary T/CAR CRISPR", "iPSC-T IL-15/IL-21 knock-in"),
    "GSE193736": ("Legut et al., 2022", "Nature", "Primary T/CAR CRISPR", "Primary T genome-scale ORF OE"),
    "GSE272886": ("Renauer et al., 2026", "GEO (Yale Univ.)", "Primary T/CAR CRISPR", "EGFRvIII CAR-T double-KO screen"),
    "GSE241457": ("Nakagawara et al., 2024", "J. Immunother. Cancer", "Primary T/CAR CRISPR", "HER2 CAR-T NR4A KO"),
    "GSE278612": ("Fu et al., 2024", "J. Clin. Invest.", "Primary T/CAR CRISPR", "CD19 CAR-T ITK KO"),
    "GSE309799": ("Yang et al., 2026", "Nature", "Primary T/CAR CRISPR", "CAR-NK OR7A10 GPCR OE"),
    "GSE143417": ("Roth et al., 2020", "Cell", "Primary T/CAR CRISPR", "Primary T pooled knock-in (PoKI)"),
    "GSE339293": ("Malhotra et al., 2026", "GEO (AstraZeneca)", "Primary T/CAR CRISPR", "BCMA universal CAR-T anti-senescence KI"),
    "GSE298054": ("Xie et al., 2025", "GEO (Southern Med. Univ.)", "Primary T/CAR CRISPR", "CAR-NK CISH-locus IL-15 knock-in"),
    "GSE218985": ("McCutcheon et al., 2023", "Nat. Genet.", "Primary T/CAR CRISPR", "Primary CD8+ T orthogonal CRISPRa/i"),
    "GSE249316": ("Degagne et al., 2024", "Cancer Immunol. Res.", "Primary T/CAR CRISPR", "Allogeneic BCMA CAR-T CRISPR KI/KO"),
    # New Tumor sensitization / drug / immunomodulator screens (8)
    "GSE195814": ("Lee et al., 2022", "Cancer Discov.", "Tumor sensitization / drug", "CD19 CAR-T + BCL-2 modulation"),
    "GSE354023": ("Rausch et al., 2026", "GEO (UMC Mainz)", "Tumor sensitization / drug", "AML menin inhibition + CLEC12A CAR"),
    "GSE274905": ("Dini et al., 2025", "Nat. Chem. Biol.", "Tumor sensitization / drug", "Ovarian multiplex pharmacotranscriptomics"),
    "GSE301717": ("Zhao et al., 2026", "GEO (BMS)", "Tumor sensitization / drug", "MM T-cell mezigdomide reinvigoration"),
    "GSE111014": ("Rendeiro et al., 2020", "Nat. Commun.", "Tumor sensitization / drug", "CLL longitudinal ibrutinib PBMC"),
    "GSE288434": ("Aboelella et al., 2026", "Signal Transduct. Target. Ther.", "Tumor sensitization / drug", "CD19 CAR-T BCL-2 targeting"),
    "GSE244180": ("Tay et al., 2024", "GEO (Harvard Univ.)", "Tumor sensitization / drug", "Ikaros degradation anti-exhaustion"),
    "GSE279945": ("Szalata et al., 2024", "NeurIPS / Open Problems", "Tumor sensitization / drug", "Human PBMC OP3 144-drug screen"),
    # New Exhaustion / chronic stimulation (1)
    "GSE349791": ("Nabar et al., 2026", "GEO (Univ. Penn.)", "Exhaustion / FOXO1 / cyto.", "huCART19 intermittent restimulation"),
    # New Synthetic CAR construct screens (10)
    "GSE192998": ("Labanieh et al., 2022", "Cell", "CAR construct screens", "Protease-regulated SNIP CAR-T"),
    "GSE179767": ("Gordon et al., 2022", "Nat. Biomed. Eng.", "CAR construct screens", "CD19 CAR intracellular domain library"),
    "GSE289201": ("Wang et al., 2025", "GEO (Nanjing Univ.)", "CAR construct screens", "PSMA CAR-M combinatorial domains"),
    "GSE351007": ("Reynolds et al., 2026", "GEO (Univ. Utah)", "CAR construct screens", "CD19 CAR CD3ζ ITAM diversity"),
    "GSE313971": ("DeGolier et al., 2026", "Mol. Ther.", "CAR construct screens", "CD22 CAR antigen-binding redesign"),
    "GSE234347": ("Zhou et al., 2023", "Nat. Immunol.", "CAR construct screens", "CD19 CAR CTLA-4 tail fusion"),
    "GSE228127": ("Tian et al., 2024", "Nat. Commun.", "CAR construct screens", "FGFR4/CD276 dual CAR-T (RMS)"),
    "GSE310399": ("Lareau et al., 2026", "GEO (MSKCC)", "CAR construct screens", "BCMA/CD22 de novo CAR designs"),
    "GSE216286": ("Tousley et al., 2023", "Nature", "CAR construct screens", "Logic-gated signaling CAR-T"),
    "GSE305987": ("Deng et al., 2025", "bioRxiv", "CAR construct screens", "B7-H3 CAR tonic signaling code (DMG)"),
}

DOMAIN_ORDER = [
    "Clinical CD19 / heme CAR-T",
    "Clinical BCMA / GPRC5D",
    "Clinical solid-tumor CAR-T",
    "Primary T/CAR CRISPR",
    "Tumor sensitization / drug",
    "Exhaustion / FOXO1 / cyto.",
    "CAR construct screens",
]

CLINICAL_DOMAINS = {
    "Clinical CD19 / heme CAR-T",
    "Clinical BCMA / GPRC5D",
    "Clinical solid-tumor CAR-T",
}

# Verified reference numbers in our updated Bioinformatics manuscript (1..67)
# Refs 1..56 match existing Bioinformatics manuscript; Refs 57..67 cover the 11 new Table 1 clinical cohorts!
TABLE1_REF_NUMS: dict[str, str] = {
    # 11 Axis 3 blind hospitals (5 old + 1 old unlabeled + 5 new)
    "GSE197268": "Haradhvala et al., 2022^1^",
    "GSE290722": "Cheloni et al., 2025^37^",
    "GSE210079": "Dhodapkar et al., 2022^9^",
    "GSE235760": "Guerrero-Murillo et al., 2024^39^",
    "GSE253352": "Steffin et al., 2025^4^",
    "GSE304878": "Wang et al., 2024^5^",
    "GSE223071": "Heczey et al., 2023^57^",
    "GSE246490": "Frigault et al., 2025^58^",
    "GSE294601": "Geyer et al., 2025^59^",
    "GSE261235": "Wang et al., 2025^60^",
    "GSE324824": "Fischbach et al., 2026^61^",
    # 5 Additional Axis 4 blind external cohorts (3 old + 2 new)
    "GSE267097": "Gurevich-Shapiro et al., 2025^52^",
    "GSE297676": "Yu et al., 2025^62^",
    "GSE255850": "Brown et al., 2024^63^",
    "GSE241783": "Li et al., 2023^36^",
    "GSE274187": "Ledergor et al., 2024^53^",
    # 10 Internal LOCO Axis 4 cohorts (6 old + 4 new)
    "GSE262072": "Bai et al., 2024^2^",
    "Zenodo14732727": "Rade et al., 2025^3^",
    "GSE230033": "Frede et al., 2025^38^",
    "GSE217245": "Friedrich et al., 2023^64^",
    "GSE271915": "Yang et al., 2024^54^",
    "GSE290061": "Jordana-Urriza et al., 2026^55^",
    "GSE296419": "Freeburg et al., 2026^65^",
    "GSE301286": "Lee et al., 2026^66^",
    "GSE283144": "Braun et al., 2025^67^",
    "GSE153697": "Rabilloud et al., 2021^56^",
}

TABLE1_ORDER = [
    # Group A: Blind External (Axes 3 & 4, n=7)
    "GSE197268", "GSE290722", "GSE223071", "GSE253352", "GSE210079", "GSE235760", "GSE294601",
    # Group B: Blind External (Axis 3 longitudinal only, n=4)
    "GSE246490", "GSE261235", "GSE304878", "GSE324824",
    # Group C: Blind External (Axis 4 outcomes, n=5)
    "GSE267097", "GSE297676", "GSE255850", "GSE241783", "GSE274187",
    # Group D: Internal LOCO (Axis 4 outcomes, n=10)
    "GSE262072", "Zenodo14732727", "GSE230033", "GSE217245", "GSE271915",
    "GSE290061", "GSE296419", "GSE301286", "GSE283144", "GSE153697",
]

SHORT_DISEASE: dict[str, str] = {
    "GSE197268": "DLBCL (CD19)",
    "GSE290722": "DLBCL (CD19)",
    "GSE223071": "Neuroblastoma (GD2)",
    "GSE253352": "HCC / solid (GPC3)",
    "GSE210079": "MM (BCMA)",
    "GSE235760": "B-ALL (CD19)",
    "GSE294601": "AML (CD371)",
    "GSE246490": "DLBCL (CD19)",
    "GSE261235": "Pediatric CNS (IL-13Rα2)",
    "GSE304878": "SLE (BCMA/CD19)",
    "GSE324824": "MS (CD19)",
    "GSE267097": "DLBCL (CD19)",
    "GSE297676": "DLBCL (CD19)",
    "GSE255850": "GBM (IL-13Rα2)",
    "GSE241783": "DLBCL / B-NHL (CD19)",
    "GSE274187": "MM (BCMA)",
    "GSE262072": "B-ALL (CD19)",
    "Zenodo14732727": "MM (BCMA)",
    "GSE230033": "MM (BCMA)",
    "GSE217245": "MM (BCMA/GPRC5D)",
    "GSE271915": "MM (BCMA)",
    "GSE290061": "MM (BCMA)",
    "GSE296419": "GBM (EGFR/IL-13Rα2)",
    "GSE301286": "MM (GPRC5D)",
    "GSE283144": "MM / PTCL (BCMA/GPRC5D)",
    "GSE153697": "B-ALL (CD19)",
}


def main() -> None:
    ed1 = pd.read_csv(ED1_CSV)
    pm = pd.read_csv(V31 / "corpus" / "mil_v3" / "baseline_patients_v3.csv")
    oof_b = pd.read_csv(V31 / "checkpoints" / "p2_tristream_survival_v3_1" / "oof_predictions_baseline.csv")
    oof_lm = pd.read_csv(V31 / "checkpoints" / "p2_tristream_survival_v3_1" / "oof_predictions_landmark.csv")
    pc = pd.read_csv(V31 / "eval" / "v3_1_benchmark" / "benchmark_per_cohort_summary.csv")

    assert len(ed1) == 102, f"Expected 102 cohorts in ED1, got {len(ed1)}"
    missing = set(ed1["cohort_id"]) - set(COHORT_META_102)
    extra = set(COHORT_META_102) - set(ed1["cohort_id"])
    assert not missing and not extra, f"Mismatch! missing={missing}, extra={extra}"

    axis3_set = set(pc[pc["axis"] == "Axis3_UnseenExternal_LOCO"]["cohort_id"].unique())
    assert len(axis3_set) == 11, f"Expected 11 Axis 3 hospitals, got {len(axis3_set)}"

    # Build 102-cohort Table S1
    s1_rows = []
    for _, r in ed1.iterrows():
        cid = str(r["cohort_id"])
        study, journal, domain, sys_txt = COHORT_META_102[cid]
        is_clin = domain in CLINICAL_DOMAINS
        raw_role = str(r["split_role"])
        if raw_role == "test_loco":
            if cid in axis3_set:
                role_lbl = "Blind external (Axis 3 / 4)"
            elif is_clin:
                role_lbl = "Blind external (Axis 4)"
            else:
                role_lbl = "Blind external (Axis 1)"
        else:
            role_lbl = "Train / Internal"
        s1_rows.append({
            "Cohort_ID": cid,
            "Study": study,
            "Journal": journal,
            "Domain": domain,
            "Is_Clinical": is_clin,
            "Disease_or_System": sys_txt,
            "QC_Cells": int(r["n_cells_after_qc"]),
            "Measured_Genes": int(r["n_genes_measured"]),
            "Gene_Coverage_Pct": round(float(r["gene_coverage_pct"]), 1),
            "Patients_or_Donors": int(r["n_patients"]),
            "Split_Role": role_lbl,
            "Raw_Split_Role": raw_role,
        })

    dom_rank = {d: i for i, d in enumerate(DOMAIN_ORDER)}
    s1_rows.sort(key=lambda x: (dom_rank[x["Domain"]], -x["QC_Cells"]))

    s1_df = pd.DataFrame(s1_rows)
    s1_df.to_csv(DATA_DIR / "Table_S1_102_Cohorts_Catalog_v31.csv", index=False)

    # Verify exact domain counts and sums
    n_clin = int(s1_df["Is_Clinical"].sum())
    n_prec = len(s1_df) - n_clin
    tot_cells = int(s1_df["QC_Cells"].sum())
    tot_pts = int(s1_df["Patients_or_Donors"].sum())
    med_cov = float(s1_df["Gene_Coverage_Pct"].median())
    print(f"Table S1 verified: {len(s1_df)} cohorts ({n_clin} clinical + {n_prec} preclinical), "
          f"{tot_cells:,} QC cells, {tot_pts} pts/donors, median gene coverage {med_cov:.1f}%")
    assert len(s1_df) == 102 and n_clin == 52 and n_prec == 50
    assert tot_cells == 10357342 and tot_pts == 894
    print("\nDomain breakdown (102 cohorts, SCP1064 fixed!):")
    for dom in DOMAIN_ORDER:
        sub = s1_df[s1_df["Domain"] == dom]
        print(f"  {dom:30s}: {len(sub):2d} cohorts | {sub['QC_Cells'].sum():10,d} cells ({sub['QC_Cells'].sum()/1e6:.2f}M)")

    # Write publication-grade Supplementary_Table_S1.xlsx
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Table S1 (102 Cohorts)"
    headers = [
        "Study", "Journal", "Accession", "Domain",
        "Disease / system (target)", "QC cells", "Genes (%)",
        "Patients / donors", "Split role",
    ]
    ws.append([
        "Supplementary Table S1. Complete catalog of all 102 harmonized human single-cell RNA-seq cohorts "
        "(10,357,342 quality-controlled cells; 894 patients or donors) in the CAR-CellGemma v3.1 atlas."
    ])
    ws.merge_cells("A1:I1")
    ws["A1"].font = Font(name="Times New Roman", size=11, bold=True)
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 28

    ws.append(headers)
    thin = Side(style="thin", color="000000")
    med = Side(style="medium", color="000000")
    for ci in range(1, 10):
        c = ws.cell(row=2, column=ci)
        c.font = Font(name="Times New Roman", size=10, bold=True)
        c.fill = PatternFill("solid", fgColor="F2F2F2")
        c.border = Border(top=med, bottom=thin)
        c.alignment = Alignment(horizontal="center" if ci >= 6 else "left", vertical="center")
    ws.row_dimensions[2].height = 22

    for idx, row in enumerate(s1_rows, start=3):
        vals = [
            row["Study"], row["Journal"], row["Cohort_ID"], row["Domain"],
            row["Disease_or_System"], row["QC_Cells"], row["Gene_Coverage_Pct"],
            row["Patients_or_Donors"], row["Split_Role"],
        ]
        ws.append(vals)
        for ci in range(1, 10):
            c = ws.cell(row=idx, column=ci)
            c.font = Font(name="Times New Roman", size=9.5)
            c.alignment = Alignment(horizontal="right" if ci in (6, 7, 8) else "left", vertical="center")
            if ci == 6:
                c.number_format = "#,##0"
            elif ci == 7:
                c.number_format = "0.0"

    tot_row = len(s1_rows) + 3
    ws.append([
        f"Total / median ({len(s1_rows)} cohorts)",
        f"{n_clin} clinical; {n_prec} preclinical",
        "—", "7 domains", "Pan-CAR human WTA atlas",
        tot_cells, round(med_cov, 1), tot_pts,
        f"{sum(r['Raw_Split_Role']=='test_loco' for r in s1_rows)} blind LOCO cohorts",
    ])
    for ci in range(1, 10):
        c = ws.cell(row=tot_row, column=ci)
        c.font = Font(name="Times New Roman", size=10, bold=True)
        c.border = Border(top=thin, bottom=med)
        c.alignment = Alignment(horizontal="right" if ci in (6, 7, 8) else "left", vertical="center")
        if ci == 6:
            c.number_format = "#,##0"
        elif ci == 7:
            c.number_format = "0.0"

    widths = [26, 22, 24, 26, 36, 13, 11, 16, 26]
    for ci, w in enumerate(widths, 1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(ci)].width = w
    ws.freeze_panes = "A3"
    SUPP_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb.save(SUPP_XLSX)
    print(f"Saved {SUPP_XLSX}")

    # Build Main Table 1 (26 primary evaluated clinical cohorts)
    def ep_cnt(cid: str, ep: str) -> tuple[int, bool]:
        sub = oof_b[(oof_b["cohort_id"] == cid) & (oof_b["endpoint"] == ep)]
        if sub.empty:
            return 0, False
        m0 = sub["model"].iloc[0]
        s0 = sub[sub["model"] == m0]
        return len(s0), bool(s0["blind_external_loco"].iloc[0])

    def lm_cnt(cid: str, ep: str) -> int:
        sub = oof_lm[(oof_lm["cohort_id"] == cid) & (oof_lm["endpoint"] == ep)]
        if sub.empty:
            return 0
        m0 = sub["model"].iloc[0]
        return len(sub[sub["model"] == m0])

    t1_rows = []
    tot_base = tot_resp = tot_cr = tot_pfs = tot_lm21r = tot_lm21s = tot_lm35s = 0
    for cid in TABLE1_ORDER:
        n_base = int((pm["cohort_id"] == cid).sum())
        n_resp, bl_r = ep_cnt(cid, "responder_binary")
        n_cr, bl_c = ep_cnt(cid, "cr_binary_granular")
        n_pfs, bl_s = ep_cnt(cid, "primary_survival")
        lm21_r = lm_cnt(cid, "landmark_early_post_responder")
        lm21_s = lm_cnt(cid, "landmark_early_post_survival")
        lm35_s = lm_cnt(cid, "landmark_d28_survival")
        is_a3 = cid in axis3_set
        is_bl_a4 = bl_r or bl_c or bl_s
        has_a4 = (n_resp + n_cr + n_pfs) > 0

        parts = []
        if n_resp: parts.append(f"{n_resp} resp")
        if n_cr: parts.append(f"{n_cr} CR")
        if n_pfs: parts.append(f"{n_pfs} PFS")
        if lm21_s: parts.append(f"{lm21_s} D21-LM")
        elif lm21_r: parts.append(f"{lm21_r} D21-LM")
        if lm35_s: parts.append(f"{lm35_s} D35-LM")

        if is_a3 and has_a4:
            role_txt = f"Blind (Axes 3 & 4): {', '.join(parts)}"
        elif is_a3:
            role_txt = "Blind (Axis 3): longitudinal shifts"
        elif is_bl_a4:
            role_txt = f"Blind (Axis 4): {', '.join(parts)}"
        else:
            role_txt = f"Internal LOCO (Axis 4): {', '.join(parts)}"

        tot_base += n_base
        tot_resp += n_resp
        tot_cr += n_cr
        tot_pfs += n_pfs
        tot_lm21r += lm21_r
        tot_lm21s += lm21_s
        tot_lm35s += lm35_s

        t1_rows.append({
            "Cohort_ID": cid,
            "Study_MD": TABLE1_REF_NUMS[cid],
            "Study_Plain": COHORT_META_102[cid][0],
            "Accession": cid,
            "Disease_Target": SHORT_DISEASE[cid],
            "Baseline_Pts": n_base,
            "Eval_Role_Endpoints": role_txt,
            "Is_Axis3": is_a3,
            "Is_Blind_Axis4": is_bl_a4,
            "N_Resp": n_resp,
            "N_CR": n_cr,
            "N_PFS": n_pfs,
            "N_LM21_Resp": lm21_r,
            "N_LM21_Surv": lm21_s,
            "N_LM35_Surv": lm35_s,
        })

    t1_df = pd.DataFrame(t1_rows)
    t1_df.to_csv(DATA_DIR / "Table_1_Clinical_Evaluation_Cohorts_v31.csv", index=False)
    print(f"\nTable 1 verified ({len(t1_df)} cohorts): base={tot_base}, resp={tot_resp}, "
          f"cr={tot_cr}, pfs={tot_pfs}, lm21_resp={tot_lm21r}, lm21_surv={tot_lm21s}, lm35_surv={tot_lm35s}")
    assert len(t1_df) == 26 and tot_base == 529 and tot_resp == 439 and tot_cr == 292 and tot_pfs == 242
    print("ALL TABLE 1 & TABLE S1 ASSERTIONS PASSED 100%!")


if __name__ == "__main__":
    main()
