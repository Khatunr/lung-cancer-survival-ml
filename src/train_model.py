"""
Reproduce the final TCGA model used by the dashboard.

This script is a plain-Python version of notebooks/05_TCGA_Final_Model_and_Deployment.ipynb
(Sections 2, 4, 5, 6, 8 and 9). It builds the censoring-aware 5-year label, trains the four
class-weighted baseline models, selects the best one by 5-fold training cross-validation
(macro-F1), reports holdout results and saves the full pipeline to models/.

Run from the repository root:
    python src/train_model.py
"""

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data" / "tcga_luad_pancan_clinical.csv"
MODEL_PATH = REPO_ROOT / "models" / "lung_cancer_survival_pipeline.joblib"
RESULTS_PATH = REPO_ROOT / "results" / "tcga_model_comparison_rerun.csv"

OS_COL = "Overall Survival (Months)"
STATUS_COL = "Overall Survival Status"
STAGE_COL = "Neoplasm Disease Stage American Joint Committee on Cancer Code"

FEATURES = ["Diagnosis Age", "Sex", "Radiation Therapy", "Mutation Count",
            "Fraction Genome Altered", "Stage_Simplified"]
NUMERIC = ["Diagnosis Age", "Mutation Count", "Fraction Genome Altered"]
CATEGORICAL = ["Sex", "Radiation Therapy", "Stage_Simplified"]


def make_label(row):
    """Long-Term: >= 60 months; Short-Term: died < 60 months; censored (alive < 60 months): NaN."""
    if row[OS_COL] >= 60:
        return "Long-Term"
    if "DECEASED" in str(row[STATUS_COL]).strip().upper():
        return "Short-Term"
    return np.nan


def simplify_stage(value):
    """Collapse AJCC sub-stages (e.g. 'STAGE IIIA') into Stage I-IV."""
    if pd.isna(value):
        return np.nan
    m = re.search(r"STAGE(IV|III|II|I)", str(value).upper().replace(" ", ""))
    return "Stage " + m.group(1) if m else np.nan


def build_preprocessor():
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])


def main():
    df = pd.read_csv(DATA_PATH)
    d = df.copy()
    d[OS_COL] = pd.to_numeric(d[OS_COL], errors="coerce")
    d = d.dropna(subset=[OS_COL, STATUS_COL]).copy()
    d["Survival_Group"] = d.apply(make_label, axis=1)
    print(f"Rows with survival data: {len(d)}; censored excluded: {int(d['Survival_Group'].isna().sum())}")
    model_df = d.dropna(subset=["Survival_Group"]).copy()
    model_df["Stage_Simplified"] = model_df[STAGE_COL].apply(simplify_stage)
    print("Labelled cohort:", model_df["Survival_Group"].value_counts().to_dict())

    X, y = model_df[FEATURES].copy(), model_df["Survival_Group"].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=5, class_weight="balanced_subsample",
                                                random_state=RANDOM_STATE),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted = [], {}
    for name, est in models.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", est)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring={"f1": "f1_macro", "acc": "accuracy"})
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        fitted[name] = pipe
        rows.append({"Model": name,
                     "CV Macro-F1 mean": scores["test_f1"].mean(), "CV Macro-F1 std": scores["test_f1"].std(),
                     "Test Accuracy": accuracy_score(y_test, pred),
                     "Test Macro-F1": f1_score(y_test, pred, average="macro", zero_division=0),
                     "Test Long-Term Recall": recall_score(y_test, pred, pos_label="Long-Term", zero_division=0)})

    table = pd.DataFrame(rows).sort_values("CV Macro-F1 mean", ascending=False)
    print(table.round(4).to_string(index=False))
    best = table.iloc[0]["Model"]
    print(f"\nSelected by training CV macro-F1: {best}")
    best_pred = fitted[best].predict(X_test)
    print(classification_report(y_test, best_pred, zero_division=0))
    print(confusion_matrix(y_test, best_pred, labels=["Short-Term", "Long-Term"]))

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    table.to_csv(RESULTS_PATH, index=False)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(fitted[best], MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
