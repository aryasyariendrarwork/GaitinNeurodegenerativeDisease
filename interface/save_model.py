"""
Train and save the final model for the interface.

Reproduces the team's final setup (expanded analysis, Carly's compare_models.py):
  - features: the 28 expanded gait features (mean, SD, median, IQR of left/right
    stride, swing and stance time and of double support time, in seconds),
    computed from the raw .ts files by features.py
  - participants: the 63 in data/processed/gait_features.csv without hunt20
    (faulty right-foot sensor), in that file's order
  - split: stratified 80/20 development/test, random_state=42
    (the same split as outputs/development_comparisons/participant_split.csv)
  - model: median imputation + StandardScaler + MLPClassifier(hidden_layer_sizes=(32, 16),
           activation="relu", solver="adam", alpha=0.001, max_iter=5000, random_state=42),
           identical to make_model(..., "mlp") in the expanded analysis

It then writes three files the app reads:
  model/model.joblib       the trained MLP pipeline (trained on the 50 development participants)
  model/model_info.json    held-out test results, plus CV and repeated-split context
  reference_ranges.json    healthy ranges from the development-set controls only

Usage (from inside the interface/ folder):
  python3 save_model.py --data-dir ~/Downloads/gait-in-neurodegenerative-disease-database-1.0.0
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_ORDER, compute_features, load_ts

HERE = Path(__file__).parent

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", required=True, help="folder with the raw PhysioNet .ts files")
parser.add_argument("--labels-csv", default=str(HERE.parent / "data" / "processed" / "gait_features.csv"),
                    help="team file giving participant order and disease labels")
args = parser.parse_args()

# ------------------------------------------------------------------ data ---
labels = pd.read_csv(args.labels_csv)
labels = labels.loc[labels["participant_id"] != "hunt20", ["participant_id", "disease"]].reset_index(drop=True)
rows = []
for pid in labels["participant_id"]:
    df, _ = load_ts((Path(args.data_dir).expanduser() / f"{pid}.ts").read_bytes())
    rows.append(compute_features(df))
X = pd.DataFrame(rows, columns=FEATURE_ORDER)
y = labels["disease"]
if not np.isfinite(X.to_numpy()).all():
    raise SystemExit("Features contain missing or infinite values.")
print(f"Participants used: {len(y)} ({int((y == 0).sum())} controls); {len(FEATURE_ORDER)} features")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)


def make_model():
    """Identical to make_model(columns, 'mlp') in the expanded analysis (numeric features only)."""
    preprocess = ColumnTransformer([("numeric", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), FEATURE_ORDER)], remainder="drop")
    return Pipeline([("preprocess", preprocess), ("classifier", MLPClassifier(
        hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
        alpha=0.001, max_iter=5000, random_state=42))])


# ----------------------------------------------------------------- model ---
model = make_model().fit(X_train, y_train)

# Held-out test set
prob = model.predict_proba(X_test)[:, 1]
pred = (prob >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
auc = roc_auc_score(y_test, prob)
rng = np.random.default_rng(42)
boot = []
yt = y_test.to_numpy()
for _ in range(2000):
    i = rng.integers(0, len(yt), len(yt))
    if len(np.unique(yt[i])) == 2:
        boot.append(roc_auc_score(yt[i], prob[i]))
lo, hi = np.percentile(boot, [2.5, 97.5])

# Context for the reliability card (does not change the model or the test result):
# (1) development CV as in the expanded analysis: 5-fold stratified CV, repeated
#     with partition seeds 42-46, AUROC of pooled out-of-fold predictions, averaged
cv_aucs = [roc_auc_score(y_train, cross_val_predict(
    make_model(), X_train, y_train, method="predict_proba",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=s))[:, 1]) for s in [42, 43, 44, 45, 46]]
# (2) the 80/20 procedure repeated over split seeds 42-46
rep_auc = []
for seed in [42, 43, 44, 45, 46]:
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.20, stratify=y, random_state=seed)
    rep_auc.append(roc_auc_score(yb, make_model().fit(Xa, ya).predict_proba(Xb)[:, 1]))

info = {
    "model_name": "Neural network (MLP, 28 expanded gait features)",
    "sensitivity_pct": round(100 * tp / (tp + fn)),
    "specificity_pct": round(100 * tn / (tn + fp)),
    "auroc": round(float(auc), 2),
    "auroc_ci": f"{lo:.2f}-{hi:.2f}",
    "auprc": round(float(average_precision_score(y_test, prob)), 2),
    "balanced_accuracy": round(float(balanced_accuracy_score(y_test, pred)), 2),
    "n_train": int(len(y_train)),
    "n_test": int(len(y_test)),
    "n_test_controls": int((y_test == 0).sum()),
    "threshold": 0.5,
    "participants": "63 (hunt20 excluded)",
    "test_participants": labels.loc[X_test.index, "participant_id"].tolist(),
    "cv_auroc": round(float(np.mean(cv_aucs)), 2),
    "cv_auroc_sd": round(float(np.std(cv_aucs, ddof=1)), 3),
    "repeated_split_auroc_mean": round(float(np.mean(rep_auc)), 2),
    "repeated_split_auroc_sd": round(float(np.std(rep_auc, ddof=1)), 2),
    "repeated_split_seeds": [42, 43, 44, 45, 46],
}

(HERE / "model").mkdir(exist_ok=True)
joblib.dump(model, HERE / "model" / "model.joblib")
with open(HERE / "model" / "model_info.json", "w") as f:
    json.dump(info, f, indent=2)

# ------------------------------------------- healthy reference ranges ------
# Chart axes cover the 2nd-98th percentile of all development participants
# (and the healthy range), so extreme outliers do not squash the scale.
controls = X_train[y_train == 0]
ref = {"_note": f"Healthy ranges from the {len(controls)} development-set controls "
                "(25th-75th percentile and median). Written by save_model.py."}
for k in FEATURE_ORDER:
    q25, q75 = controls[k].quantile(0.25), controls[k].quantile(0.75)
    lo_ax = min(X_train[k].quantile(0.02), q25)
    hi_ax = max(X_train[k].quantile(0.98), q75)
    pad = 0.05 * (hi_ax - lo_ax)
    ref[k] = {"q25": round(float(q25), 4), "q75": round(float(q75), 4),
              "median": round(float(controls[k].median()), 4),
              "axis_min": round(float(max(0.0, lo_ax - pad)), 4), "axis_max": round(float(hi_ax + pad), 4)}
with open(HERE / "reference_ranges.json", "w") as f:
    json.dump(ref, f, indent=2)

print(f"Train {info['n_train']} / test {info['n_test']} ({info['n_test_controls']} controls in test)")
print(f"TEST  AUROC {info['auroc']} (95% CI {info['auroc_ci']})  AUPRC {info['auprc']}  "
      f"sens {info['sensitivity_pct']}%  spec {info['specificity_pct']}%  bal.acc {info['balanced_accuracy']}")
print(f"Development CV AUROC: {info['cv_auroc']} ± {info['cv_auroc_sd']}  |  "
      f"AUROC over 5 splits: {info['repeated_split_auroc_mean']} ± {info['repeated_split_auroc_sd']}")
print("Saved model/model.joblib, model/model_info.json and reference_ranges.json")
