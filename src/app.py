"""
Lung Cancer 5-Year Survival Dashboard (Streamlit)

Educational prototype for the capstone project
"Predicting Lung Cancer Survival Outcomes Using Machine Learning" (Rumana Khatun).
NOT for clinical decision-making.

Run from the repository root:
    streamlit run src/app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Lung Cancer Survival Dashboard",
    page_icon="🫁",
    layout="wide",
)

# ---------------------------------------------------------------------------
# File locations (relative to the repository, so the app runs on any computer
# and on Streamlit Community Cloud)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_CANDIDATES = [
    REPO_ROOT / "models" / "lung_cancer_survival_pipeline.joblib",
    REPO_ROOT / "notebooks" / "lung_cancer_survival_pipeline.joblib",  # if re-created by the notebook
]
DATA_PATH = REPO_ROOT / "data" / "tcga_luad_pancan_clinical.csv"

# Identifier columns are hidden in the cohort view to respect patient privacy
IDENTIFIER_COLUMNS = ["Study ID", "Patient ID", "Sample ID", "Other Patient ID"]

# The six inputs the saved pipeline expects (same names and order as training)
FEATURES = [
    "Diagnosis Age", "Sex", "Radiation Therapy",
    "Mutation Count", "Fraction Genome Altered", "Stage_Simplified",
]


@st.cache_resource
def load_model():
    for path in MODEL_CANDIDATES:
        if path.exists():
            return joblib.load(path)
    raise FileNotFoundError(
        "Model file not found. Expected models/lung_cancer_survival_pipeline.joblib"
    )


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    return data.drop(columns=[c for c in IDENTIFIER_COLUMNS if c in data.columns])


st.title("🫁 Lung Cancer 5-Year Survival Dashboard")
st.warning("Educational prototype only. Not for clinical decision-making.")

tab1, tab2, tab3 = st.tabs(["Overview", "Explore Cohort", "Demo Prediction"])

# ---------------------------------------------------------------------------
# TAB 1: Overview
# ---------------------------------------------------------------------------
with tab1:
    st.header("Project Overview")
    st.write(
        "This application demonstrates a machine learning workflow for "
        "lung cancer survival group classification."
    )
    st.write(
        "The model is an educational prototype and should not be used for medical decisions."
    )
    st.subheader("Important Limitations")
    st.write(
        """
    - Small dataset
    - Possible class imbalance
    - Limited external validation
    - Predictions are not clinical recommendations
    """
    )

# ---------------------------------------------------------------------------
# TAB 2: Explore Cohort
# ---------------------------------------------------------------------------
with tab2:
    st.header("Explore Patient Dataset")
    try:
        data = load_data()
        st.success("Dataset loaded successfully!")
        st.metric("Total Patients", len(data))
        st.caption("Identifier columns are hidden for privacy.")

        st.subheader("Dataset Preview")
        st.dataframe(data.head(20), use_container_width=True)

        st.subheader("Dataset Statistics")
        st.write(data.describe(include="all"))

        if "Diagnosis Age" in data.columns:
            st.subheader("Patient Age Distribution")
            st.bar_chart(data["Diagnosis Age"].dropna().value_counts().sort_index())
    except Exception as e:
        st.error(f"Dataset Error: {e}")

# ---------------------------------------------------------------------------
# TAB 3: Demo Prediction
# ---------------------------------------------------------------------------
with tab3:
    st.header("Demo Prediction")
    st.caption("Educational demonstration only. Not intended for patient care.")
    try:
        model = load_model()

        age = st.slider("Diagnosis Age", 18, 100, 65)
        sex = st.selectbox("Sex", ["Female", "Male"])
        radiation = st.selectbox("Radiation Therapy", ["No", "Yes"])
        mutation = st.number_input("Mutation Count", min_value=0, max_value=5000, value=100)
        fraction = st.number_input(
            "Fraction Genome Altered", min_value=0.0, max_value=1.0, value=0.25
        )
        stage = st.selectbox("AJCC Stage", ["Stage I", "Stage II", "Stage III", "Stage IV"])

        if st.button("Estimate Survival Group"):
            row = pd.DataFrame([{
                "Diagnosis Age": age,
                "Sex": sex,
                "Radiation Therapy": radiation,
                "Mutation Count": mutation,
                "Fraction Genome Altered": fraction,
                "Stage_Simplified": stage,
            }])[FEATURES]

            prediction = model.predict(row)[0]
            st.success(f"Model Output: {prediction}")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(row)[0]
                st.write({str(c): round(float(p), 3) for c, p in zip(model.classes_, probabilities)})
                st.caption(
                    "Probabilities are uncalibrated outputs of a small decision tree, "
                    "not a personal survival estimate."
                )
    except FileNotFoundError as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"Prediction Error: {e}")
