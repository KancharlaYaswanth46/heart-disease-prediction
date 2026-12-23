import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from heart import CHOICES, FEATURES, MODEL_PATH, load_data  # noqa: E402


def test_dataset_matches_uci():
    df = load_data()
    assert df.shape == (303, 14)
    assert df["target"].value_counts().to_dict() == {0: 164, 1: 139}


def test_app_choices_cover_every_code_in_the_data():
    df = load_data()
    for col, options in CHOICES.items():
        assert set(df[col].dropna().astype(int)) == set(options), col


def test_model_handles_missing_values():
    pipe = joblib.load(MODEL_PATH)["pipeline"]
    row = load_data()[FEATURES].iloc[[0]].copy()
    row[["ca", "thal"]] = float("nan")
    assert 0 <= pipe.predict_proba(row)[0, 1] <= 1


@pytest.fixture
def app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    return at


def test_app_prediction_matches_model(app):
    patient = dict(age=67, sex=1, cp=4, trestbps=160, chol=286, fbs=0, restecg=2,
                   thalach=108, exang=1, oldpeak=1.5, slope=2, ca=3, thal=3)
    for w in [*app.number_input, *app.selectbox]:
        w.set_value(patient[w.key])
    app.button[0].click().run()
    assert not app.exception
    pipe = joblib.load(MODEL_PATH)["pipeline"]
    risk = pipe.predict_proba(pd.DataFrame([patient], columns=FEATURES))[0, 1]
    shown = {m.label: m.value for m in app.metric}
    assert shown["Model confidence"] == f"{max(risk, 1 - risk):.0%}"
    assert shown["Prediction"] == ("Heart disease likely" if risk >= .5
                                   else "Heart disease unlikely")
