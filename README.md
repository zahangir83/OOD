# Enhancing Clinical Classifier Robustness with Deep Representation Learning-Based Out- of-Distribution Detection on DNA Methylation Data 

Code for detecting **out-of-distribution (OOD) samples**, meaning tumors a classifier was never trained on, in deep-learning classifiers built on **DNA methylation (DNAm) array data**. The experiments use two tumor families as each other's "unseen" data:

- **Sarcoma** (65 classes)
- **Brain / CNS tumors** (91 classes, GEO "GSE91" reference set)

A classifier trained on one family is shown samples from the other (and from extra external cohorts). The question is whether those samples can be flagged as "not something I know" instead of being forced into the wrong known class.

The repository compares six OOD scoring approaches on features taken from the trained classifiers:

| Method | Idea | Where |
|---|---|---|
| **1D-Subspace (U1DSE)** | Per-class first singular vector of in-distribution features; OOD score = smallest angle between a sample and any class subspace | `testing_OOD_U1DSE_*.py` |
| **Mahalanobis distance** | Distance to class-conditional Gaussian fits of in-distribution features | `OOD_MD_*.ipynb`, `OOD_Mahalanobis_sccore_demo.ipynb`, `OOD_Robust_Mahalanobis_Detection.ipynb` |
| **SSD** | Self-supervised-style Mahalanobis scoring (normalized and unnormalized) | `OOD_SSD_MD/` |
| **k-Nearest Neighbors** | Mean distance to the *k* nearest in-distribution training features | `OOD_KNN_*.ipynb` |
| **Ridge-regression reconstruction** | Ridge model trained to reconstruct in-distribution features; OOD score = reconstruction error | `OOD_RR_*.ipynb` |
| **Kolmogorov–Smirnov tests** | Feature-wise (FW) and sample-wise (SW) KS statistics against the training distribution | `OOD_KS_*.ipynb` |

A Manhattan-distance variant is also included (`OOD_Robust_Manhattan_distance_CN91_IN_SARCOMA65_OUT.ipynb`).

---

## Pipeline

```
 DNAm beta values (Illumina 450K / EPIC / EPICv2)
        │
        ▼
 Select CpG probes (50K subset, or the full ~408K)
        │
        ▼
 Train a deep MLP classifier on the in-distribution family
   (models/dmlp.py: 20K → 10K → 5K → 1K → 500 → 200 → softmax)
        │
        ▼
 Extract penultimate-layer features (500-D or 200-D)
   → testing_DNAM_*_demo.py
        │
        ▼
 Score in-distribution vs OOD samples with each method
   → testing_OOD_U1DSE_*.py and the OOD_*.ipynb notebooks
        │
        ▼
 Evaluate: AUROC, AUPR, FPR@95%TPR, detection error;
 visualize with t-SNE / UMAP
   → Comparison_Across_OOD_methods_AUROC.ipynb
```

File-name tags show the setup:

- `SARC(IND)` / `SARCOMA65_IN`: sarcoma is in-distribution
- `BT(OOD)` / `BT91_OUT` / `GSE91_OUT` / `CN91_OUT`: brain tumors are out-of-distribution
- `50K` / `408K`: number of CpG probes used as input
- `_200` / `_500`: dimension of the extracted feature layer
- `StJudeDB`, `ClinicalDB`, `IFSDB`, `Wilms_DB`, `Eldomery`, `AlexDBs`: extra external test cohorts
- `EPIC` / `EPICv2`: array platform of the test samples

---

## Repository layout

```
.
├── testing_DNAM_*_demo.py          # Load a trained classifier, predict, and extract features
│                                   # for in-distribution and external cohorts
├── testing_OOD_U1DSE_*_demo.py     # 1D-subspace OOD detection + t-SNE/UMAP visualization
├── OOD_*_testing_evaluation_demo.py
├── OOD_FTS_testing_{NN,tSNE}_training_evaluation_demo.py
├── OOD_KNN_*.ipynb                 # k-NN distance OOD scoring
├── OOD_MD_*.ipynb                  # Mahalanobis distance OOD scoring
├── OOD_RR_*.ipynb                  # Ridge-regression reconstruction-error scoring
├── OOD_KS_*.ipynb                  # Kolmogorov–Smirnov based scoring (FW / SW)
├── OOD_Robust_*.ipynb              # Robust Mahalanobis / Manhattan variants
├── OOD_Mahalanobis_sccore_demo.ipynb  # Self-contained Mahalanobis demo on simulated data
├── Comparison_Across_OOD_methods_AUROC.ipynb  # Summary figures across methods
├── OOD_SSD_MD/                     # PyTorch SSD / Mahalanobis implementation
│   ├── main_MZA.py, model.py, loss.py, param.py, data_loader.py
│   ├── geom/                       # Hyperbolic geometry helpers (Poincaré, hyperboloid)
│   └── hierarchy/
├── models/                         # Keras/PyTorch model definitions (DNN, CNN, AE, R2U-Net, ...)
├── utils/                          # Data loading, metrics, and helper utilities
└── database/                       # Probe-index and label/case-ID .npy files (no methylation data)
```

---

## Requirements

No pinned requirements file is provided. The code was developed on Python 3.8–3.9 and imports the following:

- `numpy`, `pandas`, `scipy`, `scikit-learn`
- `tensorflow` / `keras`: classifier training and feature extraction
- `torch`: `OOD_SSD_MD/`
- `faiss` (`faiss-cpu`): `OOD_SSD_MD/`
- `umap-learn`, `matplotlib`, `seaborn`, `tqdm`
- Optional: `irlb` for faster truncated SVD in the 1D-subspace method (falls back to `numpy.linalg.svd`)

```bash
pip install numpy pandas scipy scikit-learn tensorflow torch faiss-cpu umap-learn matplotlib seaborn tqdm
```

Some modules under `utils/` and `models/` are general-purpose utilities from related projects (for example whole-slide image handling with `openslide` and `cv2`). The OOD workflow does not need them.

---

## Data

**Due to the size, Raw methylation data and trained models are not included but extracted features** `database/` only has probe-index and label/case-ID arrays (for example `probes_ids_50K.npy`, `case_ids.npy`, `y_ac_labels.npy`), which define the 50K probe subset and the sample splits.

The scripts expect a working layout like this:

```
experimental_logs/<project_name>/
├── train_test_set/         # y_train.npy, y_ac_*.npy, chip_id_*.npy, probe IDs
├── extracted_features_*/   # EF_train_<dim>.npy, EF_val_<dim>.npy, EF_test_<dim>.npy
├── trained_model/          # e.g. best_model_91classes_final.h5
└── testing/                # predictions and OOD outputs
```

Many scripts and notebooks have **hard-coded absolute paths** from the author's machine (for example `/Users/malom/...`, `/home/malom/stjude_projects/...`). Change these to your own paths before running.

---

## Quick start

### Try a method on simulated data (no real data needed)

`OOD_Mahalanobis_sccore_demo.ipynb`, `OOD_KS_test_demo.ipynb` and `OOD_KS_FW_SW_test_demo.ipynb` generate synthetic in-distribution and shifted OOD data. They run end to end and show the scoring and evaluation steps.

```bash
jupyter notebook OOD_Mahalanobis_sccore_demo.ipynb
```

### Run on your own extracted features

1. Train an in-distribution classifier (see `models/dmlp.py`) and save it as `.h5`.
2. Extract features for in-distribution and OOD samples with the matching `testing_DNAM_*_demo.py` script, after editing its paths.
3. Run an OOD scorer, for example the 1D-subspace method:

   ```bash
   python testing_OOD_U1DSE_SARCIND_BTOOD_2026_demo.py \
       --project_name DNMC_SARCOMA_65cls_IN_GSE_91cls_OUT_50K_probs
   ```

   You can also open any of the `OOD_KNN_*`, `OOD_MD_*`, `OOD_RR_*` or `OOD_KS_*` notebooks and point the data paths at your features.
4. Collect AUROC / FPR@95%TPR values and plot them with `Comparison_Across_OOD_methods_AUROC.ipynb`.

---

## Results

These are the values recorded in `Comparison_Across_OOD_methods_AUROC.ipynb`:

| Method | Sarcoma IN / Brain OUT<br>AUROC ↑ | FPR@95%TPR ↓ | Brain IN / Sarcoma OUT<br>AUROC ↑ | FPR@95%TPR ↓ |
|---|---|---|---|---|
| **1D-Subspace** | **0.9756** | **0.0693** | **0.9438** | **0.1993** |
| Mahalanobis | 0.8958 | 0.5504 | 0.8286 | 0.6062 |
| SSD (normalized) | 0.9179 | 0.7106 | 0.9216 | 0.3955 |
| KNN | 0.9603 | 0.1085 | 0.9132 | 0.4375 |
| Ridge Regression | 0.9163 | 0.4496 | 0.8200 | 0.4678 |

The 1D-subspace method scored best on both measures in both directions.

---

## Notes

- This is research code: the scripts are standalone experiment drivers, not an installable package.
- `urls.py` is a Django URL-routing stub from a separate ML web module. The OOD pipeline does not use it.
- Compiled files (`__pycache__/`, `*.pyc`) are committed and can be ignored.

## Citation

If you use this code, please cite the associated publication (to be added) or link to this repository.

## License

No license has been specified yet. Contact the author before reusing or redistributing the code.

## Contact

Md Zahangir Alom (malom@stjude.org)([@zahangir83](https://github.com/zahangir83))
