# Predicting Lung Cancer Survival Outcomes Using Machine Learning

**Rumana Khatun** · MS Data Science Capstone Project · Felician University · Advisor: Dr. Songmei Yu · December 2026

> ⚠️ **Educational prototype only.** The model and dashboard in this repository are not clinically validated and must not be used for medical decisions.

## Project overview

This project asks whether machine learning can classify lung cancer patients as **Long-Term** (survived at least 60 months) or **Short-Term** (died before 60 months) survivors. It was done in two phases:

| Phase | Dataset | What happened |
|---|---|---|
| **1 (Assignments 1–5)** | Kaggle "Lung Cancer Prediction" (23,658 patients) | Full workflow: preprocessing, EDA, feature engineering, PCA, six classifiers, tuning, SHAP. **Every model was at chance level** (macro-F1 0.48–0.51, AUC ≈ 0.50). A stage-versus-survival check showed ≈ 50% long-term survival in every stage, so the dataset has no detectable clinical signal and is likely synthetic. No Kaggle model was deployed. |
| **2 (Assignments 6–8)** | TCGA PanCancer Atlas Lung Adenocarcinoma (566 patients) | Censoring-aware 5-year label (224 labelled patients, 76% Short-Term), class-weighted models plus a SMOTENC experiment in leakage-safe pipelines, model selection by 5-fold CV, and a Streamlit dashboard. |

### Key results (TCGA, 45-patient holdout set)

| Model | Accuracy | Macro-F1 | Long-Term recall |
|---|---:|---:|---:|
| **Decision Tree (class-weighted, selected by CV)** | **0.733** | **0.675** | **0.636** |
| Random Forest + SMOTENC | 0.689 | 0.621 | 0.545 |
| K-Nearest Neighbors | 0.733 | 0.614 | 0.364 |
| Random Forest (class-weighted) | 0.689 | 0.602 | 0.455 |
| Logistic Regression (class-weighted) | 0.622 | 0.568 | 0.545 |

Long-Term share by stage in the labelled TCGA cohort: Stage I 39.0%, Stage II 15.3%, Stage III 8.2%, Stage IV 6.3% (Kaggle: ≈ 50% in every stage).

## Repository structure

```
lung-cancer-survival-ml/
├── README.md
├── requirements.txt
├── data/
│   ├── lung_cancer_data.csv              # Kaggle raw data (Phase 1)
│   ├── lung_cancer_cleaned.csv           # Kaggle data after Assignment 2 preprocessing
│   ├── cleaned_dataset_assignment3.csv   # Kaggle data + 5 engineered features (Assignment 3)
│   └── tcga_luad_pancan_clinical.csv     # TCGA LUAD PanCancer Atlas clinical data (Phase 2)
├── notebooks/
│   ├── 01_Data_Preprocessing_Kaggle.ipynb            # Assignment 2
│   ├── 02_EDA_and_Feature_Engineering_Kaggle.ipynb   # Assignment 3
│   ├── 03_Baseline_Models_Kaggle.ipynb               # Assignment 4
│   ├── 04_Advanced_Modeling_Kaggle.ipynb             # Assignment 5
│   └── 05_TCGA_Final_Model_and_Deployment.ipynb      # Assignments 6–8 (final)
├── src/
│   ├── app.py            # Streamlit dashboard
│   └── train_model.py    # Script version of the final TCGA model training
├── models/
│   └── lung_cancer_survival_pipeline.joblib   # Saved pipeline (preprocessing + Decision Tree)
├── results/
│   ├── kaggle_model_comparison.csv
│   ├── tcga_model_comparison.csv
│   └── figures/                               # Key figures used in the report and slides
├── reports/
│   ├── Final_Technical_Report.pdf
│   ├── Executive_Summary.pdf
│   ├── Reflection_Paper.pdf
│   ├── Final_Presentation_Slides.pptx
│   └── previous_assignments/                  # Assignment 1–6 reports
└── docs/
    └── dashboard_screenshots.pdf
```

## Installation

Requires **Python 3.11 or 3.12**.

```bash
# 1. Clone the repository
git clone https://github.com/Khatunr/lung-cancer-survival-ml.git
cd lung-cancer-survival-ml

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
pip install jupyter        # only needed to open the notebooks
```

> **Important:** the saved model was created with **scikit-learn 1.7.2**. Keep that exact version (it is pinned in `requirements.txt`); other versions can fail to load the `.joblib` file.

## How to run

**Notebooks** – open them from the `notebooks/` folder so the relative paths (`../data/...`) work:

```bash
cd notebooks
jupyter notebook
```

Run them in order (01 → 05). Notebooks 01–04 cover the Kaggle phase; notebook 05 is the final TCGA workflow.

**Retrain the final model (optional)** – from the repository root:

```bash
python src/train_model.py
```

This rebuilds the label, re-runs cross-validation, prints the holdout results and overwrites `models/lung_cancer_survival_pipeline.joblib`. Very small differences in cross-validation scores can occur between library versions.

**Dashboard** – from the repository root:

```bash
streamlit run src/app.py
```

The app opens at `http://localhost:8501` with three tabs: **Overview**, **Explore Cohort** and **Demo Prediction**.

## Deploying the dashboard (Streamlit Community Cloud)

1. Push this repository to your GitHub account (see below).
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and click **Create app**.
3. Choose the repository, branch `main`, and main file path `src/app.py`.
4. Under **Advanced settings**, choose Python 3.11 or 3.12, then click **Deploy**.
5. Copy the app URL into your Brightspace submission as the dashboard/deployment link.

## Repository

GitHub: https://github.com/Khatunr/lung-cancer-survival-ml

## Data sources

- **Kaggle:** Mammadov, R. (2025). *Lung Cancer Prediction* [Data set]. https://www.kaggle.com/datasets/rashadrmammadov/lung-cancer-prediction
- **TCGA:** TCGA PanCancer Atlas Lung Adenocarcinoma (`luad_tcga_pan_can_atlas_2018`), downloaded from cBioPortal (https://www.cbioportal.org). The data are de-identified and publicly available for research.

## Limitations

- Survival was converted to a binary 60-month label, so 281 censored patients were excluded; survival analysis (Kaplan–Meier, Cox regression) would use them.
- Small, imbalanced cohort (224 labelled patients, 53 Long-Term); a single holdout split; no external validation or probability calibration.
- Only six predictors; Radiation Therapy may be decided after diagnosis (possible temporal leakage).
- Limited fairness analysis because race and ethnicity were often missing.

See `reports/Final_Technical_Report.pdf` for the full discussion.
