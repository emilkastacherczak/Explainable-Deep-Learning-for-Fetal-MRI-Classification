# Explainable Deep Learning for Fetal MRI Classification

Classifying fetal brain MRI scans as **neurotypical** or **spina bifida** with a 3D CNN, and checking **where the model looks** when it makes a prediction (built-in attention vs 3D Grad-CAM).

## Research questions

1. Can a 3D CNN tell neurotypical from spina bifida fetal brains on T2-weighted MRI?
2. Does an attention mechanism highlight the regions that drive the prediction, and do they match Grad-CAM?
3. Are those regions anatomically plausible, or does the model rely on confounders (gestational age, surgery status)?

## Approach

**Methods in the reference papers**  
- *Subbarao et al. (2025)* segment the ventricles with nnU-Net on FeTA, pick 2D slices around the deep grey matter, and classify ventriculomegaly severity with 2D ImageNet-pretrained CNNs (EfficientNet-B0 best, accuracy 0.87).
- *Asma-ull et al. (2026)* review 26 deep learning studies on fetal/infant brain age: mostly 2D CNNs/ResNets on small private datasets, with attention or Grad-CAM maps used only in a few.

**Our method**  

| Topic | Choice |
|-------|--------|
| Model | 3D ResNet-18, pretrained (MedicalNet / MONAI), fine-tuned on whole volumes |
| Explainability | Model with a built-in attention module vs plain model explained with 3D Grad-CAM |
| Confounders | Gestational age (GA) and surgery status |
| Compute | Local CPU / WSL2 (preprocessing & baselines) + Google Colab / Kaggle GPU (3D CNN training) |

**Pretrained model**  
The architecture comes from MONAI (`monai.networks.nets.resnet18`) and the weights from **MedicalNet** (Chen et al., *Med3D*, 2019), which was pretrained on 23 public 3D CT/MRI datasets and takes single-channel input.
- Weights: <https://github.com/Tencent/MedicalNet> or Hugging Face (`TencentMedicalNet/MedicalNet-Resnet18`)
- Loading: MONAI ≥ 1.3 can download them via `resnet18(pretrained=True, spatial_dims=3, n_input_channels=1, ...)`; otherwise load `resnet_18_23dataset.pth` manually.
- MedicalNet was not trained on fetal brains, so the whole network is fine-tuned. A randomly initialised 3D ResNet-18 serves as a comparison to show how much pretraining helps.

**Expected regions**  
Spina bifida almost always comes with the Chiari II malformation (small posterior fossa, cerebellum and brainstem pushed down, enlarged ventricles). A model that learned the real pathology should focus on the **cerebellum, brainstem and ventricles**.

## Getting the data

The project uses the **FeTA (Fetal Tissue Annotation) Challenge dataset (v2.4)** from Synapse.

1. Create an account at <https://www.synapse.org/>.
2. Open the FeTA dataset page: <https://www.synapse.org/#!Synapse:syn25649159/wiki/610007>
3. Under **"Download FeTA Challenge Dataset"**: join the **FeTA Dataset Users** team, accept the terms, and send the request.
4. After approval, download and extract the dataset into `data/raw/feta_2.4/`.

Actual FeTA 2.4 layout (with nested archive root and both `rec-mial` / `rec-irtk` reconstructions):

```text
data/raw/feta_2.4/feta_2.4/
├── code/
├── derivatives/
├── documentation/
├── participants.tsv                        # subject id, pathology, gestational age
├── sub-001/anat/
│   ├── sub-001_rec-mial_T2w.nii.gz         # T2w volume (rec-mial or rec-irtk)
│   ├── sub-001_rec-mial_T2w.json
│   ├── sub-001_rec-mial_dseg.nii.gz        # 7-tissue segmentation
│   └── sub-001_rec-mial_dseg.json
└── ...
```

Tissue labels: `1` external CSF, `2` cortex, `3` white matter, `4` ventricles, `5` cerebellum, `6` deep grey matter, `7` brainstem.

**Notes**
- **Do not commit the data** — the FeTA terms forbid redistribution. Ensure `data/` is listed in `.gitignore`.
- **Cohort:** uses only the **34 neurotypical** and **36 spina bifida** cases (pre- and post-surgery); other pathologies are excluded.
- Spina bifida subtype and surgery status may not appear directly in `participants.tsv` — `01_dataset_preparation.py` checks `documentation/` automatically and supports passing an external `--surgery_csv` (e.g. derived from Payette et al., *Sci. Data* 2021).

## Repository structure & usage

```text
Explainable-Deep-Learning-for-Fetal-MRI-Classification/
├── data/
│   ├── raw/feta_2.4/                       # raw Synapse download (git-ignored)
│   └── processed/                          # generated cohort tables & 128³ volumes (git-ignored)
│       ├── cohort_table.csv
│       ├── cohort_preprocessed.csv
│       └── volumes_128/
├── outputs/                                # QC figures, summaries & explainability maps
│   ├── cohort_ga_summary.json
│   ├── qc_ga_distribution.png
│   └── preprocessing_check.png
├── 01_dataset_preparation.py               # Task 1: cohort filtering, QC & GA confounder check
└── 02_preprocessing.py                     # Task 2: 128³ preprocessing & MONAI train augmentations
```

### Installation

```bash
pip install nibabel numpy pandas scipy matplotlib seaborn monai torch scikit-learn
```

*(Note for Windows users: if Windows Smart App Control blocks `torch` DLLs locally, run the pipeline inside WSL2/Linux)*

### Running completed pipeline steps

**1. Cohort preparation & quality control**
```bash
python 01_dataset_preparation.py --raw_dir data/raw/feta_2.4
```
- Resolves the BIDS root (`feta_2.4/feta_2.4/`), filters to **34 neurotypical** (`label=0`) and **36 spina bifida** (`label=1`) subjects, handles both `rec-mial` and `rec-irtk` files, checks image integrity/SNR/brain volume, runs Mann-Whitney U / Welch's t / KS tests on gestational age, and outputs `data/processed/cohort_table.csv` + `outputs/qc_ga_distribution.png`.

**2. 3D volume preprocessing (`128³`)**
```bash
python 02_preprocessing.py --cohort_csv data/processed/cohort_table.csv
```
- Normalizes file paths across Windows/Linux, reorients `T2w` and `dseg` to canonical **RAS+**, resamples to isotropic `1.0 × 1.0 × 1.0 mm³` (bilinear for `T2w`, nearest-neighbor for `dseg`), center-crops/zero-pads to `128 × 128 × 128`, masks background (`dseg == 0`), clips intensities to the `0.5–99.5th` percentiles within the brain mask, and applies brain-masked Z-score normalization.
- Saves standardized NIfTI volumes to `data/processed/volumes_128/`, writes `data/processed/cohort_preprocessed.csv` with cross-platform POSIX paths, and provides on-the-fly MONAI training augmentations (`RandFlipd`, `RandAffined`, intensity/contrast/noise jitter) for cross-validation.

## Plan

- [x] **1. Dataset preparation** — built `01_dataset_preparation.py` to generate the cohort table (`subject_id`, `label`, `ga_weeks`, `surgery_status`, `rec_method`), verify image/mask quality (SNR, brain volume, label completeness), and test GA distribution differences across classes.
- [x] **2. Preprocessing** — built `02_preprocessing.py` for RAS+ reorientation, `1.0 mm³` isotropic resampling, brain masking, `128³` crop/pad, brain-masked `0.5–99.5th` percentile clipping + Z-score normalization, and leak-free on-the-fly MONAI training augmentations.
- [ ] **3. Baselines** — logistic regression on GA alone (confounder check) and on 7-tissue volumes from `dseg` using shared stratified 5-fold CV splits.
- [ ] **4. Main model** — 3D ResNet-18 (MedicalNet pretrained vs random init) with and without a built-in attention module; stratified 5-fold cross-validation repeated with 3 seeds on identical folds.
- [ ] **5. Explainability** — attention maps and 3D Grad-CAM overlaid on MRI (axial, coronal, sagittal); quantify heatmap overlap with each of the 7 tissue labels and measure attention vs Grad-CAM agreement.
- [ ] **6. Evaluation** — sensitivity, specificity, F1, ROC-AUC, confusion matrices, and qualitative/quantitative comparison of heatmaps for correctly vs incorrectly classified cases.
- [ ] **7. Confounders and discussion** — compare against the GA-only baseline, stratify performance within GA ranges and by pre-/post-surgery status, and assess anatomical plausibility vs shortcut learning.

## Expected outcomes

- Reproducible classification pipeline
- Performance comparison: baselines vs 3D ResNet vs 3D ResNet + attention
- MRI visualisations of the regions behind the model's decisions
- Analysis of gestational age and surgery status as confounders

## References

1. Subbarao M. et al. *AI-Driven Clinical Decision Support System for Automated Ventriculomegaly Classification from Fetal Brain MRI.* J. Imaging 2025, 11, 444. — methodological reference for the pipeline.
2. Asma-ull H. et al. *Developmental Brain Age Estimation From MRI Data: A Systematic Review of Deep Learning Approaches and Open Datasets.* JMRI 2026, 63:650–671. — overview of fetal datasets, methods and their limitations.
3. Payette K. et al. *An automatic multi-tissue human fetal brain segmentation benchmark using the Fetal Tissue Annotation Dataset.* Sci. Data 2021, 8, 167.
4. Chen S., Ma K., Zheng Y. *Med3D: Transfer Learning for 3D Medical Image Analysis.* arXiv:1904.00625, 2019. — source of the MedicalNet pretrained weights.
5. Selvaraju R. R. et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.