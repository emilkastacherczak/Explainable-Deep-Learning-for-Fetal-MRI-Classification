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
- **Cohort:** uses only the **31 neurotypical** and **31 spina bifida** cases (pre- and post-surgery); other pathologies are excluded.
- Spina bifida subtype and surgery status may not appear directly in `data/raw/feta_2.4` — `01_data_preparation.py` checks `documentation/` automatically and supports passing an external `--surgery_csv` (e.g. derived from Payette et al., *Sci. Data* 2021).

## Repository structure & usage

```text
Explainable-Deep-Learning-for-Fetal-MRI-Classification/
├── data/
│   ├── raw/feta_2.4/                       # raw Synapse download (git-ignored)
│   └── processed/                          # generated cohort tables & 128³ volumes (git-ignored)
│       ├── cohort_table.csv
│       ├── cohort_preprocessed.csv
│       └── volumes_128/
├── outputs/                                # QC figures, predictions, training curves & explainability maps
│   ├── cohort_ga_summary.json
│   ├── qc_ga_distribution.png
│   ├── preprocessing_check.png
│   ├── predictions/                        # out-of-fold predictions of every model (03, 04)
│   ├── training_history/                   # learning curves of the CNNs (04)
│   ├── models/                             # trained CNN weights, ~130 MB each (git-ignored)
│   ├── explainability/                     # heatmaps (8³) + tissue overlap tables (05)
│   ├── evaluation_metrics.csv              # (06)
│   └── per_subject_predictions.csv         # (06)
├── 01_data_preparation.py                  # Task 1: cohort filtering, QC & GA confounder check
├── 02_preprocessing.py                     # Task 2: 128³ preprocessing & MONAI train augmentations
├── 03_baselines.ipynb                      # Task 3: CV folds + logistic-regression baselines
├── 04_train_cnn.ipynb                      # Task 4: 3D ResNet-18 training (GPU)
├── 05_explainability.ipynb                 # Task 5: attention maps & Grad-CAM
├── 06_evaluation.ipynb                     # Task 6: metrics, ROC, confusion matrices
├── cnn_model.py                            # model definition shared by 04 and 05
└── requirements.txt
```

### Installation

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins `torch<2.16` (torch 2.16 removed `torch.jit.interface`, which MONAI 1.6 still uses). **On Google Colab do not install `requirements.txt`**: it would replace Colab's GPU build of torch. The first cell of each notebook detects Colab, mounts Google Drive, changes to the project folder (adjust the path) and installs only `monai` and `huggingface_hub`.

*(Note for Windows users: if Windows Smart App Control blocks `torch` DLLs locally, run the pipeline inside WSL2/Linux)*

### Running completed pipeline steps

**1. Cohort preparation & quality control**
```bash
python 01_data_preparation.py --raw_dir data/raw/feta_2.4
```
- Resolves the BIDS root (`data/raw/feta_2.4`), filters to **31 neurotypical** (`label=0`) and **31 spina bifida** (`label=1`) subjects, handles both `rec-mial` and `rec-irtk` files, checks image integrity/SNR/brain volume, runs Mann-Whitney U / Welch's t / KS tests on gestational age, and outputs `data/processed/cohort_table.csv` + `outputs/qc_ga_distribution.png`.

**2. 3D volume preprocessing (`128³`)**
```bash
python 02_preprocessing.py --cohort_csv data/processed/cohort_table.csv
```
- Normalizes file paths across Windows/Linux, reorients `T2w` and `dseg` to canonical **RAS+**, resamples to isotropic `1.0 × 1.0 × 1.0 mm³` (bilinear for `T2w`, nearest-neighbor for `dseg`), crops to the brain bounding box and center-crops/zero-pads to `128 × 128 × 128`, masks background (`dseg == 0`), clips intensities to the `0.5–99.5th` percentiles within the brain mask, and applies brain-masked Z-score normalization.
- Saves standardized NIfTI volumes to `data/processed/volumes_128/`, writes `data/processed/cohort_preprocessed.csv` with cross-platform POSIX paths, and provides on-the-fly MONAI training augmentations (`RandFlipd`, `RandAffined`, intensity/contrast/noise jitter) for cross-validation.

**Steps 3–6 (Jupyter notebooks)**: run them in order from the project root (`jupyter notebook`, PyCharm or Colab: *Run all*). Each notebook saves its results to `data/processed/` or `outputs/` and shows them in the cell outputs, with short explanations and comments on the results.

**3. Baselines** (`03_baselines.ipynb`, CPU, < 1 min)
- Creates one stratified 5-fold split (by class and reconstruction method) in `data/processed/cv_folds.csv`; every later model uses these folds.
- Measures the 7 tissue volumes from the segmentations and fits logistic regression on gestational age alone (confounder check) and on the tissue volumes. Out-of-fold predictions -> `outputs/predictions/baseline_*.csv`.

**4. CNN training** (`04_train_cnn.ipynb`, GPU, ~45 min per version on a Colab T4)
- 3D ResNet-18 (`cnn_model.py`) in four versions: MedicalNet-pretrained or random initialisation, each with average pooling or a built-in attention pooling layer (`*_att`). One seed, 40 epochs, AdamW + cosine LR, augmentation from `02_preprocessing.py`, no early stopping (the held-out fold is the test set).
- Saves out-of-fold predictions, learning curves (`outputs/training_history/`) and the 5 fold models per version (`outputs/models/`). Finished folds are skipped, so an interrupted run can be restarted. `CONFIGS_TO_RUN` selects the versions.

**5. Explainability** (`05_explainability.ipynb`, CPU, ~4 min per version)
- Part A (needs `outputs/models/`): Grad-CAM for all versions and the attention maps of the `*_att` versions, each subject explained by the model of the fold where it was held out. Saves 8³ maps and per-subject tables to `outputs/explainability/`; skipped for versions whose results exist.
- Part B (needs only `outputs/explainability/`): enrichment of the heatmaps in each of the 7 tissues, attention vs Grad-CAM agreement (Spearman, top-10 % Dice) and axial/coronal/sagittal overlays (`show(participant_id, config)`).

**6. Evaluation** (`06_evaluation.ipynb`, CPU, < 1 min)
- ROC-AUC with bootstrap 95 % CI and per-fold spread, sensitivity, specificity, accuracy, F1, ROC curves and confusion matrices for all models on the same out-of-fold predictions.
- Saves `outputs/evaluation_metrics.csv` and `outputs/per_subject_predictions.csv` (prediction and correctness per subject with GA, reconstruction method and surgery status, the input for step 7).

## Plan

- [x] **1. Dataset preparation** — built `01_data_preparation.py` to generate the cohort table (`subject_id`, `label`, `ga_weeks`, `surgery_status`, `rec_method`), verify image/mask quality (SNR, brain volume, label completeness), and test GA distribution differences across classes.
- [x] **2. Preprocessing** — built `02_preprocessing.py` for RAS+ reorientation, `1.0 mm³` isotropic resampling, brain masking, `128³` crop/pad, brain-masked `0.5–99.5th` percentile clipping + Z-score normalization, and leak-free on-the-fly MONAI training augmentations.
- [x] **3. Baselines** — `03_baselines.ipynb`: logistic regression on GA alone (confounder check) and on 7-tissue volumes from `dseg` using shared stratified 5-fold CV splits.
- [x] **4. Main model** — `04_train_cnn.ipynb`: 3D ResNet-18 (MedicalNet pretrained vs random init) with and without a built-in attention module; stratified 5-fold cross-validation on identical folds, one seed per version (training time on Colab).
- [x] **5. Explainability** — `05_explainability.ipynb`: attention maps and 3D Grad-CAM overlaid on MRI (axial, coronal, sagittal); quantify heatmap overlap with each of the 7 tissue labels and measure attention vs Grad-CAM agreement.
- [x] **6. Evaluation** — `06_evaluation.ipynb` (metrics, ROC, confusion matrices, per-subject predictions) and `05_explainability.ipynb` (heatmaps of correctly vs incorrectly classified cases): sensitivity, specificity, F1, ROC-AUC, confusion matrices, and qualitative/quantitative comparison of heatmaps for correctly vs incorrectly classified cases.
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