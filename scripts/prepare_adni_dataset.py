"""Utility script to compile and preprocess downloaded raw ADNI clinical tables and MRI inventory.

Merges:
  - DXSUM (Diagnostic summaries: CN / MCI / AD)
  - CDR (Clinical Dementia Rating: CDR-SB)
  - MMSE (Mini-Mental State Examination)
  - ADAS (ADAS-Cog13 / Total)
  - FAQ (Functional Activities Questionnaire)
  - PTDEMOG (Demographics: Age, Gender, Education)
  - Key MRI Inventory (T1w structural scan acquisition metadata)

Outputs standardized CSVs in data/:
  - data/adni_clinical_merged.csv
  - data/adni_multimodal_cohort.csv
"""

import argparse
import glob
import os
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd


def prepare_adni_dataset(
    tables_dir: str = r"C:\Users\3872p\Downloads\Tables_02Sep2026",
    mri_inventory_path: Optional[str] = r"C:\Users\3872p\Downloads\All_Subjects_Key_MRI_23Aug2026.csv",
    output_dir: str = "data",
) -> None:
    """Build unified clinical and multimodal cohort tables from downloaded ADNI tables."""
    os.makedirs(output_dir, exist_ok=True)
    print(f"[*] Scanning ADNI tables directory: {tables_dir}")

    def load(name: str) -> pd.DataFrame:
        """Read a table as <name>*.csv (LONI download) or <name>.rda (ADNIMERGE2 R package)."""
        csv = glob.glob(os.path.join(tables_dir, f"*{name}*.csv"))
        rda = os.path.join(tables_dir, f"{name}.rda")
        if csv:
            print(f"[+] Loading {name} from {os.path.basename(csv[0])}...")
            df = pd.read_csv(csv[0], low_memory=False)
        elif os.path.exists(rda):
            import pyreadr
            print(f"[+] Loading {name} from {name}.rda...")
            df = next(iter(pyreadr.read_r(rda).values()))
        else:
            raise FileNotFoundError(f"No table '{name}' (.csv or .rda) found in {tables_dir}")
        # One visit key across tables: VISCODE2 when present, with screening folded into baseline
        # (MMSE and CDR are recorded at 'sc', ADAS and FAQ at 'bl'). Real 'bl' rows sort first,
        # so drop_duplicates keeps them over the screening row.
        if "VISCODE2" in df.columns:
            df["VISCODE"] = df["VISCODE2"].where(df["VISCODE2"].notna(), df["VISCODE"])
        if "VISCODE" in df.columns:
            df = df.assign(_sc=df["VISCODE"].eq("sc")).sort_values("_sc", kind="stable").drop(columns="_sc")
            df["VISCODE"] = df["VISCODE"].replace({"sc": "bl"})
        return df

    # 1. Load Diagnoses (DXSUM): numeric codes 1/2/3 (LONI CSV) or text labels (ADNIMERGE2)
    dx_df = load("DXSUM")
    dx_cols = [c for c in ["PTID", "RID", "VISCODE", "EXAMDATE", "DIAGNOSIS"] if c in dx_df.columns]
    dx_df = dx_df[dx_cols].dropna(subset=["PTID", "DIAGNOSIS"]).drop_duplicates(subset=["PTID", "VISCODE"])
    dx_df["diagnosis_code"] = dx_df["DIAGNOSIS"].map({1: 0, 2: 1, 3: 2, "CN": 0, "MCI": 1, "Dementia": 2, "AD": 2})
    dx_df = dx_df.dropna(subset=["diagnosis_code"]).copy()
    dx_df["diagnosis_code"] = dx_df["diagnosis_code"].astype(int)
    dx_df["diagnosis_label"] = dx_df["diagnosis_code"].map({0: "CN", 1: "MCI", 2: "AD"})

    # 2. Load CDR
    cdr_df = load("CDR")
    cdr_cols = [c for c in ["PTID", "VISCODE", "CDRSB", "CDGLOBAL"] if c in cdr_df.columns]
    cdr_df = cdr_df[cdr_cols].drop_duplicates(subset=["PTID", "VISCODE"])

    # 3. Load MMSE
    mmse_df = load("MMSE")
    mmse_cols = [c for c in ["PTID", "VISCODE", "MMSCORE"] if c in mmse_df.columns]
    mmse_df = mmse_df[mmse_cols].drop_duplicates(subset=["PTID", "VISCODE"])

    # 4. Load ADAS
    adas_df = load("ADAS")
    adas_cols = [c for c in ["PTID", "VISCODE", "TOTAL13", "TOTSCORE"] if c in adas_df.columns]
    adas_df = adas_df[adas_cols].drop_duplicates(subset=["PTID", "VISCODE"])

    # 5. Load FAQ
    faq_df = load("FAQ")
    faq_cols = [c for c in ["PTID", "VISCODE", "FAQTOTAL"] if c in faq_df.columns]
    faq_df = faq_df[faq_cols].drop_duplicates(subset=["PTID", "VISCODE"])

    # 6. Load Demographics (PTDEMOG)
    demog_df = load("PTDEMOG")
    demog_cols = [c for c in ["PTID", "PTGENDER", "PTDOB", "PTDOBYY", "PTEDUCAT"] if c in demog_df.columns]
    demog_df = demog_df[demog_cols].drop_duplicates(subset=["PTID"])
    
    # Calculate birth year
    dob_yy = pd.to_datetime(demog_df["PTDOBYY"], errors="coerce").dt.year
    dob_alt = pd.to_datetime(demog_df["PTDOB"], format="%m/%Y", errors="coerce").dt.year
    demog_df["birth_year"] = dob_yy.fillna(dob_alt)

    # 7. Merge Clinical Assessment Records
    print("[*] Merging clinical records across assessment batteries...")
    clinical_merged = dx_df.merge(cdr_df, on=["PTID", "VISCODE"], how="left")
    clinical_merged = clinical_merged.merge(mmse_df, on=["PTID", "VISCODE"], how="left")
    clinical_merged = clinical_merged.merge(adas_df, on=["PTID", "VISCODE"], how="left")
    clinical_merged = clinical_merged.merge(faq_df, on=["PTID", "VISCODE"], how="left")
    clinical_merged = clinical_merged.merge(demog_df[["PTID", "PTGENDER", "birth_year", "PTEDUCAT"]], on="PTID", how="left")

    # Compute Age at Exam Date
    exam_year = pd.to_datetime(clinical_merged["EXAMDATE"], errors="coerce").dt.year
    clinical_merged["age"] = (exam_year - clinical_merged["birth_year"]).clip(lower=45, upper=100)

    # 7b. APOE e4 allele count (APOERES). Without it the pipeline fills apoe4 with 0 for everyone.
    try:
        apoe_df = load("APOERES")
    except FileNotFoundError:
        apoe_df = None
        print("[!] No APOERES table found: apoe4 will be missing")
    if apoe_df is not None:
        if {"APGEN1", "APGEN2"} <= set(apoe_df.columns):
            apoe_df["apoe4"] = (apoe_df["APGEN1"] == 4).astype(int) + (apoe_df["APGEN2"] == 4).astype(int)
        else:
            apoe_df["apoe4"] = apoe_df["GENOTYPE"].astype(str).str.count("4")
        key = "PTID" if "PTID" in apoe_df.columns else "RID"
        clinical_merged = clinical_merged.merge(apoe_df[[key, "apoe4"]].drop_duplicates(subset=[key]), on=key, how="left")

    # Standardize column naming for FedXAI Pipeline
    rename_dict = {
        "PTID": "subject_id",
        "VISCODE": "visit_code",
        "EXAMDATE": "exam_date",
        "MMSCORE": "mmse",
        "CDRSB": "cdr_sb",
        "TOTAL13": "adas_cog13",
        "FAQTOTAL": "faq",
        "PTGENDER": "gender_raw",
        "PTEDUCAT": "education_years",
    }
    clinical_merged.rename(columns=rename_dict, inplace=True)
    
    # Standardize gender: 1 (Male) -> 0, 2 (Female) -> 1
    clinical_merged["gender"] = clinical_merged["gender_raw"].map({1.0: 0, 2.0: 1, "Male": 0, "Female": 1}).fillna(0).astype(int)

    # Clean fallback for missing total13 -> use totscore if available
    if "TOTSCORE" in clinical_merged.columns:
        clinical_merged["adas_cog13"] = clinical_merged["adas_cog13"].fillna(clinical_merged["TOTSCORE"])

    # Output Clinical Merged CSV
    out_clinical_path = os.path.join(output_dir, "adni_clinical_merged.csv")
    clinical_merged.to_csv(out_clinical_path, index=False)
    print(f"[OK] Saved consolidated clinical dataset to {out_clinical_path} ({len(clinical_merged)} records)")

    # 8. Merge with MRI Scan Inventory if provided
    if mri_inventory_path and os.path.isfile(mri_inventory_path):
        print(f"[*] Merging with MRI inventory from {mri_inventory_path}...")
        mri_df = pd.read_csv(mri_inventory_path, low_memory=False)
        
        # Focus on structural T1w / MPRAGE scans
        t1_mri = mri_df[mri_df["series_type"].isin(["T1w", "derived"])].copy()
        
        # Link MRI records to clinical visits
        multimodal = t1_mri.merge(
            clinical_merged,
            on="subject_id",
            how="inner",
        )
        out_multimodal_path = os.path.join(output_dir, "adni_multimodal_cohort.csv")
        multimodal.to_csv(out_multimodal_path, index=False)
        print(f"[OK] Saved multimodal cohort table to {out_multimodal_path} ({len(multimodal)} paired scan-records)")

    print("\n--- ADNI Data Preparation Summary ---")
    print(f"Total Clinical Records: {len(clinical_merged)}")
    print(f"Unique Subjects: {clinical_merged['subject_id'].nunique()}")
    print(f"Diagnosis Counts:\n{clinical_merged['diagnosis_label'].value_counts().to_string()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compile raw ADNI tables into FedXAI dataset")
    parser.add_argument("--tables-dir", default=r"C:\Users\3872p\Downloads\Tables_02Sep2026")
    parser.add_argument("--mri-csv", default=r"C:\Users\3872p\Downloads\All_Subjects_Key_MRI_23Aug2026.csv")
    parser.add_argument("--output-dir", default="data")
    args = parser.parse_args()

    prepare_adni_dataset(args.tables_dir, args.mri_csv, args.output_dir)
