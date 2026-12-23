"""Streamlit app: heart disease risk from 13 clinical inputs."""
import json

import joblib
import pandas as pd
import streamlit as st

from heart import (CHOICES, FEATURES, FIGURES, LABELS, METRICS_PATH,
                   MODEL_PATH, load_data)

st.set_page_config(page_title="Heart Disease Prediction", layout="wide")

if not MODEL_PATH.exists():
    st.error("No trained model found. Run `python train.py` first.")
    st.stop()


@st.cache_resource
def get_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_data():
    return load_data()


model = get_model()
metrics = json.loads(METRICS_PATH.read_text())
df = get_data()

# min, max, default, step. Ranges cover the values seen in the dataset.
NUMBERS = {
    "age": (29, 77, 54, 1),
    "trestbps": (94, 200, 130, 1),
    "chol": (126, 564, 240, 1),
    "thalach": (71, 202, 150, 1),
    "oldpeak": (0.0, 6.2, 0.8, 0.1),
}


def field(col):
    if col in NUMBERS:
        lo, hi, default, step = NUMBERS[col]
        return st.number_input(LABELS[col], lo, hi, default, step, key=col)
    options = CHOICES[col]
    return st.selectbox(LABELS[col], list(options), format_func=options.get, key=col)


st.title("Heart Disease Prediction")
st.caption("Student project trained on 303 patients from the UCI Cleveland "
           "dataset. It is not a medical device: do not use it for diagnosis.")

predict_tab, models_tab, data_tab = st.tabs(["Predict", "Model comparison", "Data"])

with predict_tab:
    with st.form("patient"):
        values = {}
        for column, names in zip(st.columns(3), (FEATURES[:5], FEATURES[5:9], FEATURES[9:])):
            with column:
                for name in names:
                    values[name] = field(name)
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        row = pd.DataFrame([values], columns=FEATURES)
        risk = float(model["pipeline"].predict_proba(row)[0, 1])
        positive = risk >= 0.5
        left, right = st.columns(2)
        # Short values: long ones are cut off on phones.
        left.metric("Heart disease", "Likely" if positive else "Unlikely")
        right.metric("Model confidence", f"{max(risk, 1 - risk):.0%}")
        st.progress(risk, text=f"Estimated probability of heart disease: {risk:.0%}")
        st.caption(f"Model: {model['name']}. 50% or more counts as likely.")

with models_tab:
    st.write(f"**{metrics['selected']}** is used for predictions because it had the "
             f"best cross-validated ROC AUC on {metrics['n_train']} training patients. "
             f"The other {metrics['n_test']} patients were held out for the final test.")
    table = pd.DataFrame({
        name: {"CV ROC AUC": m["cv"]["roc_auc"], "CV accuracy": m["cv"]["accuracy"],
               "CV recall": m["cv"]["recall"], "Test ROC AUC": m["test"]["roc_auc"],
               "Test accuracy": m["test"]["accuracy"], "Test recall": m["test"]["recall"],
               "Test precision": m["test"]["precision"]}
        for name, m in metrics["models"].items()}).T
    st.dataframe(table.style.format("{:.1%}"))
    a, b = st.columns(2)
    a.image(str(FIGURES / "roc.png"), caption="ROC curves on the test patients")
    b.image(str(FIGURES / "confusion.png"), caption="Test results of the selected model")

with data_tab:
    a, b, c = st.columns(3)
    a.metric("Patients", len(df))
    b.metric("With heart disease", int(df["target"].sum()))
    c.metric("Clinical features", len(FEATURES))
    for name in ("distributions.png", "disease_rate_by_category.png", "correlation.png"):
        if (FIGURES / name).exists():
            st.image(str(FIGURES / name))
    st.dataframe(df)
