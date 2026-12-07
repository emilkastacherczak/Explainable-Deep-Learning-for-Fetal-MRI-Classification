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
| Compute | Google Colab / Kaggle GPU |

**Pretrained model**  
The architecture comes from MONAI (`monai.networks.nets.resnet18`) and the weights from **MedicalNet** (Chen et al., *Med3D*, 2019), which was pretrained on 23 public 3D CT/MRI datasets and takes single-channel input.
- Weights: <https://github.com/Tencent/MedicalNet> or Hugging Face (`TencentMedicalNet/MedicalNet-Resnet18`)
- Loading: MONAI ≥ 1.3 can download them via `resnet18(pretrained=True, spatial_dims=3, n_input_channels=1, ...)`; otherwise load `resnet_18_23dataset.pth` manually.
- MedicalNet was not trained on fetal brains, so the whole network is fine-tuned. A randomly initialised 3D ResNet-18 serves as a comparison to show how much pretraining helps.



**Expected regions**  
Spina bifida almost always comes with the Chiari II malformation (small posterior fossa, cerebellum and brainstem pushed down, enlarged ventricles). A model that learned the real pathology should focus on the **cerebellum, brainstem and ventricles**.

## Getting the data

The project uses the **FeTA (Fetal Tissue Annotation) Challenge dataset** from Synapse.

1. Create an account at <https://www.synapse.org/>.
2. Open the FeTA dataset page: <https://www.synapse.org/#!Synapse:syn25649159/wiki/610007>
3. Under **"Download FeTA Challenge Dataset"**: join the **FeTA Dataset Users** team, accept the terms, and send the request.
4. After approval, download the data (web UI or `pip install synapseclient` + `synapse get -r <folder-id>`) into `data/raw/feta/`.

Expected layout:

```
data/raw/feta/
├── participants.tsv                  # subject id, pathology, gestational age
└── sub-001/anat/
    ├── sub-001_rec-mial_T2w.nii.gz   # T2w volume
    └── sub-001_rec-mial_dseg.nii.gz  # 7-tissue segmentation
```

Tissue labels: 1 external CSF, 2 cortex, 3 white matter, 4 ventricles, 5 cerebellum, 6 deep grey matter, 7 brainstem.

**Notes**
- **Do not commit the data** — the FeTA terms forbid redistribution. Add `data/` to `.gitignore`.
- **Cohort:** use only the **34 neurotypical** and **36 spina bifida** cases (pre- and post-surgery); exclude other pathologies.
- Spina bifida subtype and surgery status may not be in `participants.tsv` — find where the refined labels come from (e.g. Payette et al., *Sci. Data* 2021).

## Plan

1. **Dataset preparation** — build a cohort table (subject, label, GA, surgery status); check GA distribution per class and image quality.
2. **Preprocessing** — reorient, resample, mask the brain, crop/pad to 128³, clip intensities to the 0.5–99.5th percentile and z-score. Augment training data (flips, small rotations, intensity changes).
3. **Baselines** — logistic regression on GA alone (confounder check) and on tissue volumes from the segmentations (simple interpretable model).
4. **Main model** — 3D ResNet-18 with and without an attention module. Stratified 5-fold cross-validation, repeated with 3 seeds, same folds for all models.
5. **Explainability** — attention maps and 3D Grad-CAM overlaid on the MRI (axial, coronal, sagittal). Measure how much of each heatmap falls in each tissue label and how well attention and Grad-CAM agree.
6. **Evaluation** — sensitivity, specificity, F1, ROC-AUC, confusion matrices. Compare heatmaps of correctly and incorrectly classified cases.
7. **Confounders and discussion** — compare against the GA-only baseline, evaluate within GA ranges, and report results separately for pre- and post-surgery cases. Discuss whether the model finds plausible anatomy or shortcuts.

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
