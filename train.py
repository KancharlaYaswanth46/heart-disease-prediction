"""Tune, compare and save the heart disease models.

The winner is chosen by cross-validated ROC AUC on the training split only.
The test split is scored once at the end and never influences the choice.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from heart import (CATEGORICAL, FEATURES, FIGURES, METRICS_PATH, MODEL_PATH,
                   NUMERIC, load_data)

SEED = 42
SCORING = ["roc_auc", "accuracy", "recall", "precision"]


def build(model):
    """Preprocessing lives in the pipeline, so it is fitted on training folds only."""
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"),
                              StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", model)])


CANDIDATES = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000),
        {"model__C": [0.03, 0.1, 0.3, 1, 3]}),
    "Random Forest": (
        RandomForestClassifier(n_estimators=200, random_state=SEED),
        {"model__max_depth": [4, None], "model__min_samples_leaf": [1, 3, 6]}),
    "XGBoost": (
        XGBClassifier(n_estimators=150, subsample=0.8, colsample_bytree=0.8,
                      eval_metric="logloss", random_state=SEED, n_jobs=1),
        {"model__max_depth": [2, 3, 4], "model__learning_rate": [0.03, 0.1]}),
}


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["target"], test_size=0.2, stratify=df["target"],
        random_state=SEED)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)

    results, fitted = {}, {}
    for name, (model, grid) in CANDIDATES.items():
        search = GridSearchCV(build(model), grid, cv=cv, scoring=SCORING,
                              refit="roc_auc", n_jobs=4).fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        r, i = search.cv_results_, search.best_index_
        prob = search.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        results[name] = {
            "params": {k.removeprefix("model__"): v
                       for k, v in search.best_params_.items()},
            "cv": {m: float(r[f"mean_test_{m}"][i]) for m in SCORING},
            "cv_auc_std": float(r["std_test_roc_auc"][i]),
            "test": {
                "roc_auc": float(roc_auc_score(y_test, prob)),
                "accuracy": float(accuracy_score(y_test, pred)),
                "recall": float(recall_score(y_test, pred)),
                "precision": float(precision_score(y_test, pred)),
                "f1": float(f1_score(y_test, pred)),
                "confusion": confusion_matrix(y_test, pred).tolist(),
            },
        }

    best = max(results, key=lambda n: results[n]["cv"]["roc_auc"])

    for p in (MODEL_PATH.parent, FIGURES):
        p.mkdir(parents=True, exist_ok=True)
    joblib.dump({"name": best, "pipeline": fitted[best]}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(
        {"selected": best, "n_train": len(X_train), "n_test": len(X_test),
         "models": results}, indent=2))

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, pipe in fitted.items():
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    fig.tight_layout()
    fig.savefig(FIGURES / "roc.png", dpi=130)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(
        fitted[best], X_test, y_test, ax=ax, cmap="Blues",
        display_labels=["No disease", "Disease"])
    ax.set_title(best)
    fig.tight_layout()
    fig.savefig(FIGURES / "confusion.png", dpi=130)

    print(f"{'Model':<21}{'CV AUC':>8}{'CV acc':>8}{'CV rec':>8}"
          f"{'Test AUC':>10}{'Test acc':>10}{'Test rec':>10}")
    for name, m in results.items():
        c, t = m["cv"], m["test"]
        print(f"{name:<21}{c['roc_auc']:>8.3f}{c['accuracy']:>8.3f}{c['recall']:>8.3f}"
              f"{t['roc_auc']:>10.3f}{t['accuracy']:>10.3f}{t['recall']:>10.3f}")
    print(f"Selected by CV AUC: {best}")


if __name__ == "__main__":
    main()
