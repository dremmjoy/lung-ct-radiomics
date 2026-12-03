import os
import glob
import pydicom
import numpy as np
import pandas as pd
import SimpleITK as sitk
import matplotlib.pyplot as plt
from totalsegmentator.python_api import totalsegmentator
from radiomics import featureextractor

# ---------------- CONFIGURATION ----------------
DICOM_ROOT = "./data/TCGA-LUSC"       # Folder containing 8 patient subfolders
OUT_DIR = "./results"
PARAMS_YAML = "./pyradiomics_params.yaml"
LOBE_NAMES = [
    "lung_upper_lobe_left.nii.gz",
    "lung_lower_lobe_left.nii.gz",
    "lung_upper_lobe_right.nii.gz",
    "lung_middle_lobe_right.nii.gz",
    "lung_lower_lobe_right.nii.gz",
]
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(f"{OUT_DIR}/qc_overlays", exist_ok=True)
# -----------------------------------------------

def dicom_to_nifti(dicom_dir, out_nii_path):
    """Converts a DICOM series to NIfTI and extracts TCIA metadata."""
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(dicom_dir)
    reader.SetFileNames(dicom_names)
    image = reader.Execute()
    sitk.WriteImage(image, out_nii_path)

    # Read TCIA identifiers from first DICOM slice
    ds = pydicom.dcmread(dicom_names[0], stop_before_pixels=True)
    meta = {
        "PatientID": getattr(ds, "PatientID", os.path.basename(dicom_dir)),
        "StudyInstanceUID": getattr(ds, "StudyInstanceUID", "NA"),
        "SeriesInstanceUID": getattr(ds, "SeriesInstanceUID", "NA"),
        "SliceThickness_mm": float(getattr(ds, "SliceThickness", np.nan)),
        "PixelSpacing_mm": str(getattr(ds, "PixelSpacing", "NA")),
        "NumSlices": len(dicom_names),
    }
    return image, meta

def merge_lobes(lobe_dir, ref_image, out_mask_path):
    """Combines 5 lung lobes via logical OR and copies spatial metadata."""
    merged = None
    for fname in LOBE_NAMES:
        fpath = os.path.join(lobe_dir, fname)
        if os.path.exists(fpath):
            arr = sitk.GetArrayFromImage(sitk.ReadImage(fpath)) > 0
            merged = arr if merged is None else np.logical_or(merged, arr)
    mask_img = sitk.GetImageFromArray(merged.astype(np.uint8))
    mask_img.CopyInformation(ref_image)
    sitk.WriteImage(mask_img, out_mask_path)
    return mask_img

def compute_dice(mask1_img, mask2_img):
    a = sitk.GetArrayFromImage(mask1_img) > 0
    b = sitk.GetArrayFromImage(mask2_img) > 0
    return (2.0 * np.logical_and(a, b).sum()) / (a.sum() + b.sum() + 1e-8)

def save_qc_overlay(ct_img, fast_mask, std_mask, patient_id, out_png):
    """Saves central axial and coronal slice overlays for visual QC."""
    ct = sitk.GetArrayFromImage(ct_img)       # (Z, Y, X)
    m_fast = sitk.GetArrayFromImage(fast_mask) > 0
    m_std = sitk.GetArrayFromImage(std_mask) > 0

    z_mid = ct.shape[0] // 2
    y_mid = ct.shape[1] // 2

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    # Axial
    axes[0].imshow(np.clip(ct[z_mid], -1000, 400), cmap="gray")
    axes[0].contour(m_std[z_mid], colors="lime", linewidths=1.0, label="Standard")
    axes[0].contour(m_fast[z_mid], colors="red", linewidths=0.8, linestyles="--", label="Fast")
    axes[0].set_title(f"{patient_id} - Axial (z={z_mid})")
    axes[0].axis("off")

    # Coronal
    axes[1].imshow(np.clip(ct[:, y_mid, :], -1000, 400), cmap="gray", origin="lower")
    axes[1].contour(m_std[:, y_mid, :], colors="lime", linewidths=1.0)
    axes[1].contour(m_fast[:, y_mid, :], colors="red", linewidths=0.8, linestyles="--")
    axes[1].set_title(f"{patient_id} - Coronal (Green=Std, Red=Fast)")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()

# Initialize PyRadiomics extractor
extractor = featureextractor.RadiomicsFeatureExtractor(PARAMS_YAML)

tcia_records = []
qc_records = []
feature_rows = []

patient_dirs = sorted([d for d in glob.glob(f"{DICOM_ROOT}/*") if os.path.isdir(d)])

for pdir in patient_dirs:
    pid_folder = os.path.basename(pdir)
    work_dir = f"{OUT_DIR}/cases/{pid_folder}"
    os.makedirs(work_dir, exist_ok=True)

    ct_nii = f"{work_dir}/ct.nii.gz"
    ct_img, meta = dicom_to_nifti(pdir, ct_nii)
    pid = meta["PatientID"]
    tcia_records.append(meta)

    # 1. Fast mode (~3 mm)
    fast_dir = f"{work_dir}/seg_fast"
    totalsegmentator(ct_nii, fast_dir, fast=True, roi_subset=[n.replace(".nii.gz", "") for n in LOBE_NAMES])
    fast_mask_path = f"{work_dir}/whole_lung_fast.nii.gz"
    fast_mask = merge_lobes(fast_dir, ct_img, fast_mask_path)

    # 2. Standard mode (1.5 mm)
    std_dir = f"{work_dir}/seg_std"
    totalsegmentator(ct_nii, std_dir, fast=False, roi_subset=[n.replace(".nii.gz", "") for n in LOBE_NAMES])
    std_mask_path = f"{work_dir}/whole_lung_std.nii.gz"
    std_mask = merge_lobes(std_dir, ct_img, std_mask_path)

    # 3. Segmentation QC metrics & Visual Overlay
    dice = compute_dice(fast_mask, std_mask)
    save_qc_overlay(ct_img, fast_mask, std_mask, pid, f"{OUT_DIR}/qc_overlays/{pid}_qc.png")

    # 4. PyRadiomics Extraction (using Standard mask as primary; also check Fast Flatness)
    res_std = extractor.execute(ct_nii, std_mask_path)
    res_fast = extractor.execute(ct_nii, fast_mask_path)

    qc_records.append({
        "PatientID": pid,
        "Dice_Fast_vs_Std": round(dice, 4),
        "Volume_Fast_mm3": float(res_fast["original_shape_MeshVolume"]),
        "Volume_Std_mm3": float(res_std["original_shape_MeshVolume"]),
        "Flatness_Fast": float(res_fast["original_shape_Flatness"]),
        "Flatness_Std": float(res_std["original_shape_Flatness"]),
    })

    # Keep only the 107 standard features (drop diagnostics_*)
    row = {"PatientID": pid}
    for k, v in res_std.items():
        if k.startswith("original_"):
            row[k] = float(v)
    feature_rows.append(row)

pd.DataFrame(tcia_records).to_csv(f"{OUT_DIR}/tcia_cohort_ids.csv", index=False)
pd.DataFrame(qc_records).to_csv(f"{OUT_DIR}/table_seg_qc.csv", index=False)
pd.DataFrame(feature_rows).to_csv(f"{OUT_DIR}/features_matrix_107.csv", index=False)
print("Done! Saved TCIA IDs, Segmentation QC, Overlays, and 107-feature matrix.")