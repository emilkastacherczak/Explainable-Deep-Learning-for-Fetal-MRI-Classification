"""
Deterministic 3D preprocessing (128^3) for FeTA 2.4
and on-the-fly MONAI/PyTorch training augmentation pipeline.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from monai.data import DataLoader, Dataset
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapTransform,
    Orientationd,
    RandAdjustContrastd,
    RandAffined,
    RandFlipd,
    RandGaussianNoised,
    RandScaleIntensityd,
    RandShiftIntensityd,
    ResizeWithPadOrCropd,
    Spacingd,
)


class MaskAndBrainPercentileZScoreD(MapTransform):
    """
    1. Masks the T2w volume using the binary brain mask (dseg > 0).
    2. Computes the 0.5th and 99.5th percentiles strictly inside the brain mask.
    3. Clips intensities to [p0.5, p99.5] and applies Z-score normalization on brain voxels.
    4. Keeps all background voxels outside the brain strictly at 0.0.
    """

    def __init__(
        self,
        image_key: str = "image",
        seg_key: str = "seg",
        lower_pct: float = 0.5,
        upper_pct: float = 99.5,
    ) -> None:
        super().__init__(keys=[image_key, seg_key])
        self.image_key = image_key
        self.seg_key = seg_key
        self.lower_pct = lower_pct
        self.upper_pct = upper_pct

    def __call__(self, data: Dict) -> Dict:
        d = dict(data)
        img = d[self.image_key].astype(np.float32)
        seg = d[self.seg_key].astype(np.int16)

        brain_mask = seg > 0
        out = np.zeros_like(img, dtype=np.float32)

        if np.any(brain_mask):
            brain_vals = img[brain_mask]
            p_low, p_high = np.percentile(brain_vals, [self.lower_pct, self.upper_pct])
            clipped = np.clip(brain_vals, p_low, p_high)

            mean = float(np.mean(clipped))
            std = float(np.std(clipped))
            out[brain_mask] = (clipped - mean) / (std + 1e-8)

        d[self.image_key] = out
        d[self.seg_key] = seg
        return d


class ReapplyBrainMaskD(MapTransform):
    """Re-zeroes voxels outside the brain mask (seg == 0) after intensity augmentations."""

    def __init__(self, image_key: str = "image", seg_key: str = "seg") -> None:
        super().__init__(keys=[image_key, seg_key])
        self.image_key = image_key
        self.seg_key = seg_key

    def __call__(self, data: Dict) -> Dict:
        d = dict(data)
        mask = d[self.seg_key] > 0
        d[self.image_key] = d[self.image_key] * mask
        return d


def get_deterministic_preprocess_transforms(
    target_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    spatial_size: tuple[int, int, int] = (128, 128, 128),
) -> Compose:
    """
    Deterministic preprocessing pipeline (shared across train / val / test):
    - Reorient to canonical RAS+ coordinate space
    - Resample to isotropic 1.0 mm spacing (bilinear for T2w, nearest-neighbor for dseg)
    - Center crop or zero-pad to 128 x 128 x 128
    - Mask brain (dseg > 0) + clip 0.5-99.5th percentiles + Z-score within brain mask
    """
    return Compose(
        [
            LoadImaged(keys=["image", "seg"], image_only=True),
            EnsureChannelFirstd(keys=["image", "seg"]),
            Orientationd(keys=["image", "seg"], axcodes="RAS"),
            Spacingd(
                keys=["image", "seg"],
                pixdim=target_spacing,
                mode=("bilinear", "nearest"),
            ),
            ResizeWithPadOrCropd(
                keys=["image", "seg"],
                spatial_size=spatial_size,
                mode="constant",
                constant_values=0,
            ),
            MaskAndBrainPercentileZScoreD(
                image_key="image",
                seg_key="seg",
                lower_pct=0.5,
                upper_pct=99.5,
            ),
            EnsureTyped(keys=["image"], dtype=torch.float32),
            EnsureTyped(keys=["seg"], dtype=torch.int64),
        ]
    )


def get_train_augmentation_transforms() -> Compose:
    """
    On-the-fly training augmentations (NEVER applied to validation/test folds):
    - Left-right flip along sagittal axis (spatial_axis=0 in RAS)
    - Small 3D rotations (±15° ≈ 0.26 rad), ±5% scaling, and ±4 voxel translation
    - Intensity scaling, shifting, gamma contrast adjustment, and mild Gaussian noise
    - Re-application of the brain mask to keep background strictly 0.0
    """
    return Compose(
        [
            RandFlipd(keys=["image", "seg"], prob=0.5, spatial_axis=0),
            RandAffined(
                keys=["image", "seg"],
                prob=0.5,
                rotate_range=(0.26, 0.26, 0.26),  # ~ +/- 15 degrees
                scale_range=(0.05, 0.05, 0.05),   # +/- 5%
                translate_range=(4, 4, 4),        # +/- 4 voxels
                mode=("bilinear", "nearest"),
                padding_mode="zeros",
            ),
            RandScaleIntensityd(keys=["image"], factors=0.10, prob=0.5),
            RandShiftIntensityd(keys=["image"], offsets=0.10, prob=0.5),
            RandAdjustContrastd(keys=["image"], gamma=(0.85, 1.15), prob=0.3),
            RandGaussianNoised(keys=["image"], prob=0.2, mean=0.0, std=0.05),
            ReapplyBrainMaskD(image_key="image", seg_key="seg"),
            EnsureTyped(keys=["image"], dtype=torch.float32),
            EnsureTyped(keys=["seg"], dtype=torch.int64),
        ]
    )


def preprocess_and_save_dataset(
    cohort_csv: Path,
    out_vol_dir: Path,
    outputs_dir: Path,
) -> pd.DataFrame:
    """Preprocesses all QC-passed volumes in cohort_table.csv to 128^3 and saves them to disk."""
    df = pd.read_csv(cohort_csv)
    df = df[df["qc_pass"] == True].reset_index(drop=True)  # noqa: E712

    out_vol_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    pre_transforms = get_deterministic_preprocess_transforms()
    affine_1mm = np.diag([1.0, 1.0, 1.0, 1.0])

    preprocessed_rows: List[Dict] = []

    for idx, row in df.iterrows():
        sub_id = row["subject_id"]
        sample = pre_transforms({"image": row["t2w_path"], "seg": row["dseg_path"]})

        img_np = sample["image"].squeeze(0).numpy().astype(np.float32)  # (128, 128, 128)
        seg_np = sample["seg"].squeeze(0).numpy().astype(np.uint8)     # (128, 128, 128)

        brain_voxels = img_np[seg_np > 0]
        b_mean = float(brain_voxels.mean()) if brain_voxels.size > 0 else 0.0
        b_std = float(brain_voxels.std()) if brain_voxels.size > 0 else 0.0

        t2w_out_path = out_vol_dir / f"{sub_id}_T2w_128.nii.gz"
        dseg_out_path = out_vol_dir / f"{sub_id}_dseg_128.nii.gz"

        nib.save(nib.Nifti1Image(img_np, affine_1mm), str(t2w_out_path))
        nib.save(nib.Nifti1Image(seg_np, affine_1mm), str(dseg_out_path))

        row_dict = row.to_dict()
        row_dict["preprocessed_t2w_path"] = str(t2w_out_path)
        row_dict["preprocessed_dseg_path"] = str(dseg_out_path)
        row_dict["brain_z_mean"] = round(b_mean, 5)
        row_dict["brain_z_std"] = round(b_std, 5)
        preprocessed_rows.append(row_dict)

        if (idx + 1) % 10 == 0 or (idx + 1) == len(df):
            print(f"Preprocessed {idx + 1}/{len(df)} volumes -> shape {img_np.shape}")

    out_df = pd.DataFrame(preprocessed_rows)
    out_manifest = out_vol_dir.parent / "cohort_preprocessed.csv"
    out_df.to_csv(out_manifest, index=False)
    print(f"Saved preprocessed manifest: {out_manifest}")

    visualize_preprocessing_and_augmentation(out_df.iloc[0], outputs_dir)
    return out_df


def visualize_preprocessing_and_augmentation(sample_row: pd.Series, outputs_dir: Path) -> None:
    """Saves orthogonal views (axial, coronal, sagittal) before and after training augmentation."""
    loader = Compose(
        [
            LoadImaged(keys=["image", "seg"], image_only=True),
            EnsureChannelFirstd(keys=["image", "seg"]),
        ]
    )
    aug = get_train_augmentation_transforms()

    base = loader(
        {
            "image": sample_row["preprocessed_t2w_path"],
            "seg": sample_row["preprocessed_dseg_path"],
        }
    )
    augmented = aug(base)

    img_clean = base["image"].squeeze(0).numpy()
    seg_clean = base["seg"].squeeze(0).numpy()
    img_aug = augmented["image"].squeeze(0).numpy()

    cx, cy, cz = 64, 64, 64
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    slices_clean = [
        (img_clean[:, :, cz], seg_clean[:, :, cz], "Axial (Z=64) - Preprocessed"),
        (img_clean[:, cy, :], seg_clean[:, cy, :], "Coronal (Y=64) - Preprocessed"),
        (img_clean[cx, :, :], seg_clean[cx, :, :], "Sagittal (X=64) - Preprocessed"),
    ]
    slices_aug = [
        (img_aug[:, :, cz], "Axial (Z=64) - Augmented"),
        (img_aug[:, cy, :], "Coronal (Y=64) - Augmented"),
        (img_aug[cx, :, :], "Sagittal (X=64) - Augmented"),
    ]

    for col_idx, (sl_img, sl_seg, title) in enumerate(slices_clean):
        axes[0, col_idx].imshow(np.rot90(sl_img), cmap="gray", vmin=-2.5, vmax=2.5)
        axes[0, col_idx].imshow(
            np.ma.masked_where(np.rot90(sl_seg) == 0, np.rot90(sl_seg)),
            cmap="tab10",
            alpha=0.28,
        )
        axes[0, col_idx].set_title(title, fontsize=10)
        axes[0, col_idx].axis("off")

    for col_idx, (sl_img, title) in enumerate(slices_aug):
        axes[1, col_idx].imshow(np.rot90(sl_img), cmap="gray", vmin=-2.5, vmax=2.5)
        axes[1, col_idx].set_title(title, fontsize=10)
        axes[1, col_idx].axis("off")

    plt.suptitle(
        f"128³ Preprocessing & Augmentation Check: {sample_row['subject_id']} "
        f"({sample_row['class_name']}, GA={sample_row['ga_weeks']}w)",
        fontsize=12,
    )
    plt.tight_layout()
    fig.savefig(outputs_dir / "preprocessing_check.png", dpi=200)
    plt.close(fig)


def create_dataloaders_for_fold(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    batch_size: int = 4,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader]:
    """
    Cross-validation DataLoader helper for downstream 3D CNN training (Task 4):
    - train_loader: loads cached 128^3 volumes and applies random augmentations on the fly
    - val_loader: loads cached 128^3 volumes without augmentation
    """
    base_load = Compose(
        [
            LoadImaged(keys=["image", "seg"], image_only=True),
            EnsureChannelFirstd(keys=["image", "seg"]),
            EnsureTyped(keys=["image"], dtype=torch.float32),
            EnsureTyped(keys=["seg"], dtype=torch.int64),
        ]
    )
    train_transforms = Compose([base_load, get_train_augmentation_transforms()])

    train_records = [
        {
            "image": r["preprocessed_t2w_path"],
            "seg": r["preprocessed_dseg_path"],
            "label": int(r["label"]),
            "ga": float(r["ga_weeks"]),
            "subject_id": r["subject_id"],
        }
        for _, r in train_df.iterrows()
    ]
    val_records = [
        {
            "image": r["preprocessed_t2w_path"],
            "seg": r["preprocessed_dseg_path"],
            "label": int(r["label"]),
            "ga": float(r["ga_weeks"]),
            "subject_id": r["subject_id"],
        }
        for _, r in val_df.iterrows()
    ]

    train_ds = Dataset(data=train_records, transform=train_transforms)
    val_ds = Dataset(data=val_records, transform=base_load)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_loader, val_loader


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 2: 128^3 preprocessing and MONAI augmentations.")
    parser.add_argument("--cohort_csv", type=Path, default=Path("data/processed/cohort_table.csv"))
    parser.add_argument("--out_vol_dir", type=Path, default=Path("data/processed/volumes_128"))
    parser.add_argument("--outputs_dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    preprocess_and_save_dataset(args.cohort_csv, args.out_vol_dir, args.outputs_dir)