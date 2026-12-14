"""
FeTA 2.4 cohort preparation, image quality control (QC),
and gestational age (GA) distribution analysis across classes.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


TISSUE_LABELS = {
    1: "external_csf",
    2: "cortex",
    3: "white_matter",
    4: "ventricles",
    5: "cerebellum",
    6: "deep_grey_matter",
    7: "brainstem",
}


def resolve_bids_root(raw_dir: Path) -> Path:
    """Automatically locates the BIDS root containing participants.tsv (handles feta_2.4/feta_2.4)."""
    candidates = [
        raw_dir,
        raw_dir / "feta_2.4",
        raw_dir / "feta_2.4" / "feta_2.4",
    ]
    for candidate in candidates:
        if (candidate / "participants.tsv").exists():
            return candidate
    found = list(raw_dir.rglob("participants.tsv"))
    if found:
        return found[0].parent
    raise FileNotFoundError(f"Could not find participants.tsv inside: {raw_dir}")


def normalize_pathology(val: str) -> Optional[tuple[int, str]]:
    """Maps pathology strings to (label, class_name) or None for excluded pathologies."""
    if pd.isna(val):
        return None
    text = str(val).strip().lower()
    if any(k in text for k in ["neurotypical", "control", "healthy", "normal"]):
        return 0, "neurotypical"
    if any(k in text for k in ["spina bifida", "spina_bifida", "mmc", "myelomeningocele"]):
        return 1, "spina_bifida"
    return None


def infer_surgery_status(row: pd.Series, class_name: str, extra_map: dict[str, str]) -> str:
    """Determines surgery status (pre-surgery / post-surgery / not_applicable / unknown)."""
    if class_name == "neurotypical":
        return "not_applicable"

    sub_id = str(row["subject_id"]).strip()
    if sub_id in extra_map:
        return extra_map[sub_id]

    combined_text = " ".join(str(v).lower() for v in row.values if pd.notna(v))
    if re.search(r"\bpost[-_\s]?(op|surg|repair|natal|fetal)", combined_text):
        return "post-surgery"
    if re.search(r"\bpre[-_\s]?(op|surg|repair)", combined_text):
        return "pre-surgery"
    return "unknown"


def load_optional_surgery_metadata(bids_root: Path, override_csv: Optional[Path]) -> dict[str, str]:
    """
    Loads surgery status from an optional CSV (columns: subject_id, surgery_status)
    or scans supplementary tables inside documentation/.
    """
    mapping: dict[str, str] = {}

    doc_dir = bids_root / "documentation"
    if doc_dir.exists():
        for file_path in doc_dir.iterdir():
            if file_path.suffix.lower() in {".tsv", ".csv"}:
                sep = "\t" if file_path.suffix.lower() == ".tsv" else ","
                try:
                    df_doc = pd.read_csv(file_path, sep=sep)
                    id_cols = [c for c in df_doc.columns if "sub" in c.lower() or "participant" in c.lower()]
                    surg_cols = [c for c in df_doc.columns if "surg" in c.lower() or "op" in c.lower()]
                    if id_cols and surg_cols:
                        for _, r in df_doc.iterrows():
                            sid = str(r[id_cols[0]]).strip()
                            if not sid.startswith("sub-"):
                                sid = f"sub-{int(sid):03d}"
                            val = str(r[surg_cols[0]]).strip().lower()
                            if "post" in val:
                                mapping[sid] = "post-surgery"
                            elif "pre" in val:
                                mapping[sid] = "pre-surgery"
                except Exception:
                    continue

    if override_csv and override_csv.exists():
        df_ext = pd.read_csv(override_csv)
        for _, r in df_ext.iterrows():
            sid = str(r["subject_id"]).strip()
            mapping[sid] = str(r["surgery_status"]).strip().lower()

    return mapping


def find_subject_files(bids_root: Path, subject_id: str) -> tuple[Optional[Path], Optional[Path], str]:
    """Finds T2w and dseg NIfTI paths for a subject (supports both rec-mial and rec-irtk)."""
    anat_dir = bids_root / subject_id / "anat"
    if not anat_dir.exists():
        return None, None, "missing"

    t2w_matches = sorted(anat_dir.glob(f"{subject_id}_rec-*_T2w.nii.gz"))
    if not t2w_matches:
        t2w_matches = sorted(anat_dir.glob(f"{subject_id}*_T2w.nii.gz"))

    dseg_matches = sorted(anat_dir.glob(f"{subject_id}_rec-*_dseg.nii.gz"))
    if not dseg_matches:
        dseg_matches = sorted(anat_dir.glob(f"{subject_id}*_dseg.nii.gz"))

    t2w_path = t2w_matches[0] if t2w_matches else None
    dseg_path = dseg_matches[0] if dseg_matches else None

    rec_method = "unknown"
    if t2w_path:
        match = re.search(r"rec-([a-zA-Z0-9]+)", t2w_path.name)
        if match:
            rec_method = match.group(1)

    return t2w_path, dseg_path, rec_method


def check_image_quality(t2w_path: Optional[Path], dseg_path: Optional[Path]) -> dict:
    """Performs image and segmentation mask quality control."""
    if t2w_path is None or dseg_path is None:
        return {
            "qc_pass": False,
            "qc_notes": "Missing T2w or dseg file",
            "shape": None,
            "spacing_mm": None,
            "brain_vol_cm3": np.nan,
            "snr": np.nan,
            "present_labels": "",
        }

    notes = []
    t2w_img = nib.load(str(t2w_path))
    dseg_img = nib.load(str(dseg_path))

    t2w_data = np.asarray(t2w_img.get_fdata(), dtype=np.float32)
    dseg_data = np.asarray(dseg_img.get_fdata()).astype(np.int16)

    shape = tuple(int(x) for x in t2w_data.shape)
    spacing = tuple(round(float(x), 4) for x in t2w_img.header.get_zooms()[:3])

    if t2w_data.shape != dseg_data.shape:
        notes.append(f"Shape mismatch: T2w {t2w_data.shape} vs dseg {dseg_data.shape}")

    if not np.isfinite(t2w_data).all():
        notes.append("NaN/Inf values detected in T2w")

    brain_mask = dseg_data > 0
    bg_mask = ~brain_mask
    brain_voxels = int(brain_mask.sum())

    if brain_voxels == 0:
        notes.append("Empty brain mask (dseg == 0 everywhere)")
        return {
            "qc_pass": False,
            "qc_notes": "; ".join(notes),
            "shape": str(shape),
            "spacing_mm": str(spacing),
            "brain_vol_cm3": 0.0,
            "snr": np.nan,
            "present_labels": "",
        }

    voxel_vol_mm3 = float(np.prod(spacing))
    brain_vol_cm3 = round((brain_voxels * voxel_vol_mm3) / 1000.0, 2)

    unique_labels = sorted(int(x) for x in np.unique(dseg_data) if x > 0)
    missing_labels = set(TISSUE_LABELS.keys()) - set(unique_labels)
    if missing_labels:
        notes.append(f"Missing tissue labels: {sorted(missing_labels)}")

    brain_vals = t2w_data[brain_mask]
    bg_vals = t2w_data[bg_mask]
    bg_std = float(np.std(bg_vals)) if bg_vals.size > 0 else 0.0
    snr = round(float(np.mean(brain_vals) / (bg_std + 1e-8)), 2)

    if float(np.std(brain_vals)) < 1e-5:
        notes.append("Near-zero intensity variance inside brain mask")

    qc_pass = len([n for n in notes if "Missing tissue labels" not in n]) == 0
    return {
        "qc_pass": qc_pass,
        "qc_notes": "; ".join(notes) if notes else "OK",
        "shape": str(shape),
        "spacing_mm": str(spacing),
        "brain_vol_cm3": brain_vol_cm3,
        "snr": snr,
        "present_labels": ",".join(map(str, unique_labels)),
    }


def analyze_ga_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    """Runs statistical tests on gestational age (GA) and saves diagnostic QC plots."""
    nt_ga = df.loc[df["class_name"] == "neurotypical", "ga_weeks"].dropna()
    sb_ga = df.loc[df["class_name"] == "spina_bifida", "ga_weeks"].dropna()

    u_stat, u_pval = stats.mannwhitneyu(nt_ga, sb_ga, alternative="two-sided")
    t_stat, t_pval = stats.ttest_ind(nt_ga, sb_ga, equal_var=False)
    ks_stat, ks_pval = stats.ks_2samp(nt_ga, sb_ga)

    summary = {
        "counts_by_class": df["class_name"].value_counts().to_dict(),
        "counts_by_surgery": {str(k): int(v) for k, v in df.groupby(["class_name", "surgery_status"]).size().items()},
        "counts_by_rec": {str(k): int(v) for k, v in df.groupby(["class_name", "rec_method"]).size().items()},
        "ga_neurotypical": {
            "n": int(len(nt_ga)),
            "mean": round(float(nt_ga.mean()), 2),
            "std": round(float(nt_ga.std()), 2),
            "median": round(float(nt_ga.median()), 2),
            "iqr": round(float(nt_ga.quantile(0.75) - nt_ga.quantile(0.25)), 2),
            "min": round(float(nt_ga.min()), 2),
            "max": round(float(nt_ga.max()), 2),
        },
        "ga_spina_bifida": {
            "n": int(len(sb_ga)),
            "mean": round(float(sb_ga.mean()), 2),
            "std": round(float(sb_ga.std()), 2),
            "median": round(float(sb_ga.median()), 2),
            "iqr": round(float(sb_ga.quantile(0.75) - sb_ga.quantile(0.25)), 2),
            "min": round(float(sb_ga.min()), 2),
            "max": round(float(sb_ga.max()), 2),
        },
        "ga_statistical_tests": {
            "mann_whitney_u": {"stat": round(float(u_stat), 3), "p_value": round(float(u_pval), 5)},
            "welch_t_test": {"stat": round(float(t_stat), 3), "p_value": round(float(t_pval), 5)},
            "ks_2samp": {"stat": round(float(ks_stat), 3), "p_value": round(float(ks_pval), 5)},
        },
    }

    print("\n=== COHORT & GESTATIONAL AGE (GA) SUMMARY ===")
    print(json.dumps(summary, indent=2))

    with open(out_dir / "cohort_ga_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # 1. GA distribution by class and surgery status
    sns.boxplot(
        data=df,
        x="class_name",
        y="ga_weeks",
        hue="class_name",
        legend=False,
        ax=axes[0],
        palette={"neurotypical": "#4C72B0", "spina_bifida": "#DD8452"},
        width=0.45,
        fliersize=0,
    )
    sns.stripplot(
        data=df,
        x="class_name",
        y="ga_weeks",
        hue="surgery_status",
        dodge=True,
        jitter=0.18,
        size=7,
        alpha=0.85,
        ax=axes[0],
    )
    axes[0].set_title(f"GA Distribution by Class\n(Mann-Whitney p = {u_pval:.4f})")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Gestational Age [weeks]")
    axes[0].legend(title="Surgery Status", fontsize=8)

    # 2. Brain volume vs GA (biological sanity check & outlier detection)
    sns.scatterplot(
        data=df,
        x="ga_weeks",
        y="brain_vol_cm3",
        hue="class_name",
        style="rec_method",
        s=75,
        alpha=0.85,
        ax=axes[1],
        palette={"neurotypical": "#4C72B0", "spina_bifida": "#DD8452"},
    )
    axes[1].set_title("Total Brain Volume vs. GA")
    axes[1].set_xlabel("Gestational Age [weeks]")
    axes[1].set_ylabel("Brain Tissue Volume [cm³]")

    # 3. Approximate SNR by reconstruction method (mial vs irtk)
    sns.boxplot(
        data=df,
        x="rec_method",
        y="snr",
        hue="class_name",
        ax=axes[2],
        palette={"neurotypical": "#4C72B0", "spina_bifida": "#DD8452"},
    )
    axes[2].set_title("Brain SNR by Reconstruction Method")
    axes[2].set_xlabel("Reconstruction Method (rec-*)")
    axes[2].set_ylabel("Approximate SNR")

    plt.tight_layout()
    fig.savefig(out_dir / "qc_ga_distribution.png", dpi=200)
    plt.close(fig)


def build_cohort_table(
    raw_dir: Path,
    processed_dir: Path,
    outputs_dir: Path,
    surgery_csv: Optional[Path] = None,
) -> pd.DataFrame:
    bids_root = resolve_bids_root(raw_dir)
    print(f"Resolved BIDS root: {bids_root}")

    participants_path = bids_root / "participants.tsv"
    df_raw = pd.read_csv(participants_path, sep="\t")

    col_map = {c.lower().strip(): c for c in df_raw.columns}
    id_col = col_map.get("participant_id") or list(df_raw.columns)[0]
    path_col = next((c for k, c in col_map.items() if "pathol" in k or "diag" in k or "group" in k), None)
    ga_col = next((c for k, c in col_map.items() if "gestational" in k or k == "ga"), None)

    if path_col is None or ga_col is None:
        raise ValueError(f"Could not identify Pathology/GA columns in participants.tsv. Found: {list(df_raw.columns)}")

    extra_surgery_map = load_optional_surgery_metadata(bids_root, surgery_csv)

    records = []
    for _, row in df_raw.iterrows():
        parsed = normalize_pathology(row[path_col])
        if parsed is None:
            continue  # Exclude non-target pathologies (e.g. isolated ventriculomegaly, ACC)

        label, class_name = parsed
        subject_id = str(row[id_col]).strip()
        if not subject_id.startswith("sub-"):
            subject_id = f"sub-{int(subject_id):03d}"

        ga_weeks = float(str(row[ga_col]).replace(",", "."))
        surgery_status = infer_surgery_status(row, class_name, extra_surgery_map)
        t2w_path, dseg_path, rec_method = find_subject_files(bids_root, subject_id)
        qc = check_image_quality(t2w_path, dseg_path)

        records.append({
            "subject_id": subject_id,
            "label": label,
            "class_name": class_name,
            "ga_weeks": ga_weeks,
            "surgery_status": surgery_status,
            "rec_method": rec_method,
            "t2w_path": str(t2w_path) if t2w_path else "",
            "dseg_path": str(dseg_path) if dseg_path else "",
            **qc,
        })

    cohort_df = pd.DataFrame(records).sort_values("subject_id").reset_index(drop=True)

    n_nt = int((cohort_df["label"] == 0).sum())
    n_sb = int((cohort_df["label"] == 1).sum())
    print(f"Filtered cohort: total={len(cohort_df)} | neurotypical={n_nt} (expected 34) | spina_bifida={n_sb} (expected 36)")
    if (cohort_df["surgery_status"] == "unknown").any():
        n_unk = int((cohort_df["surgery_status"] == "unknown").sum())
        print(
            f"[WARNING] {n_unk} spina bifida subjects have surgery_status='unknown'. "
            "Pass --surgery_csv (columns: subject_id,surgery_status) from Payette et al. (2021) if available."
        )

    processed_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    out_csv = processed_dir / "cohort_table.csv"
    cohort_df.to_csv(out_csv, index=False)
    print(f"Saved cohort table: {out_csv}")

    analyze_ga_distribution(cohort_df, outputs_dir)
    return cohort_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 1: Build FeTA 2.4 cohort table and run QC.")
    parser.add_argument("--raw_dir", type=Path, default=Path("data/raw/feta_2.4"))
    parser.add_argument("--processed_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--outputs_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--surgery_csv", type=Path, default=None, help="Optional CSV: subject_id,surgery_status")
    args = parser.parse_args()

    build_cohort_table(args.raw_dir, args.processed_dir, args.outputs_dir, args.surgery_csv)