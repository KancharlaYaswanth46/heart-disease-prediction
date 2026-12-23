# Heart Disease Prediction System

Predicts whether a patient has heart disease from 13 clinical features, with a
Streamlit app for entering a patient and seeing the predicted probability.

**Live app:** https://heart-disease-uci-cleveland.streamlit.app

Student project. Not a medical device; do not use it for diagnosis.

## Run it

Needs Python 3.12. In PowerShell, from this folder:

    py -3.12 -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m streamlit run app.py

The trained model is included. To rebuild everything:

    .venv\Scripts\python eda.py
    .venv\Scripts\python train.py
    .venv\Scripts\python -m pytest

Versions are pinned because Windows Smart App Control blocked scikit-learn 1.10.0
on the development PC.

## Data

[UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease),
processed Cleveland file: 303 patients, 164 without and 139 with heart disease.
Six values are missing (`ca` 4, `thal` 2). UCI's 0-4 diagnosis is reduced to
0 = no disease, 1-4 = disease. Credit: Janosi, Steinbrunn, Pfisterer, Detrano.

## Method

- Stratified 80/20 split: 242 training patients, 61 test patients.
- Missing values imputed, numbers scaled with StandardScaler, unordered codes
  one-hot encoded. All of it is inside the pipeline, so it learns from training
  folds only.
- Each model tuned with 5-fold cross-validation repeated 3 times.
- The model is chosen by cross-validated ROC AUC. The test set plays no part.

## Results

| Model | CV ROC AUC | CV accuracy | CV recall | Test ROC AUC | Test accuracy | Test recall |
|---|---|---|---|---|---|---|
| **Logistic Regression (selected)** | 0.900 | 82.2% | 76.5% | 0.961 | 86.9% | 92.9% |
| Random Forest | 0.894 | 81.5% | 76.2% | 0.949 | 88.5% | 92.9% |
| XGBoost | 0.885 | 81.0% | 76.8% | 0.960 | 90.2% | 92.9% |

The three models are effectively tied: the CV AUC gaps (at most 0.015) are smaller
than the spread between folds (about 0.04), and on the test set each step in
accuracy is one patient. Test scores are higher than CV scores, so this split was
probably a favourable one; CV is the safer estimate for new patients.

## Limitations

Small, old, single-hospital dataset with about two thirds male patients. The
probabilities have not been checked for calibration.

## Files

`heart.py` data and feature definitions · `eda.py` charts · `train.py` training ·
`app.py` Streamlit app · `tests/` tests · `reports/` metrics and figures
