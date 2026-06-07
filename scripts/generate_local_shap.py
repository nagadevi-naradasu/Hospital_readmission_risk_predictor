from pathlib import Path
import sys
from pathlib import Path as P
ROOT = P(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from hospital_readmission.data import load_raw_data
from hospital_readmission.features import prepare_modeling_frame
from hospital_readmission.modeling import select_threshold
from hospital_readmission.config import RANDOM_STATE, TARGET_COLUMN

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

# Load artifact
model_path = Path("pipeline.pkl")
if not model_path.exists():
    raise SystemExit("pipeline.pkl not found; run train.py first")
model = joblib.load(model_path)

# Load and prepare data
raw = load_raw_data(None)
frame = prepare_modeling_frame(raw)

target = frame[TARGET_COLUMN]
features = frame.drop(columns=[TARGET_COLUMN])

from sklearn.model_selection import train_test_split
trainval_features, test_features, trainval_target, test_target = train_test_split(
    features,
    target,
    test_size=0.20,
    stratify=target,
    random_state=RANDOM_STATE,
)
train_features, validation_features, train_target, validation_target = train_test_split(
    trainval_features,
    trainval_target,
    test_size=0.20,
    stratify=trainval_target,
    random_state=RANDOM_STATE,
)

# Determine threshold from validation set
val_prob = model.predict_proba(validation_features)[:, 1]
threshold, curve = select_threshold(validation_target, val_prob)

# Get test predictions
test_prob = model.predict_proba(test_features)[:, 1]
test_pred = (test_prob >= threshold).astype(int)

outcome = pd.DataFrame({"y_true": test_target.values, "y_pred": test_pred, "prob": test_prob})

# Select indices for TP, FP, FN
try:
    tp_idx = int(outcome[(outcome.y_true == 1) & (outcome.y_pred == 1)].index[0])
except Exception:
    tp_idx = int(outcome[outcome.y_true == 1].sort_values("prob", ascending=False).index[0])
try:
    fp_idx = int(outcome[(outcome.y_true == 0) & (outcome.y_pred == 1)].index[0])
except Exception:
    fp_idx = int(outcome[outcome.y_pred == 1].sort_values("prob", ascending=False).index[0])
try:
    fn_idx = int(outcome[(outcome.y_true == 1) & (outcome.y_pred == 0)].index[0])
except Exception:
    fn_idx = int(outcome[outcome.y_true == 1].sort_values("prob", ascending=True).index[0])

# For SHAP we need a model function that returns probability for class 1
cols = test_features.columns
def predict_fn(X):
    # accept numpy arrays, lists, or other array-like; always return probabilities for class 1
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(np.asarray(X), columns=cols)
    return model.predict_proba(X)[:, 1]

# Background sample
background = test_features.sample(n=min(50, len(test_features)), random_state=RANDOM_STATE)

# Try TreeExplainer on underlying estimator if available
explainer = None
shap_values = None

# If model is CalibratedClassifierCV, try to get the underlying estimator
base_estimator = getattr(model, "base_estimator", None) or getattr(model, "estimator", None)
if base_estimator is None:
    # sometimes attribute is 'calibrated_classifiers_' - fallback to kernel explainer
    pass
else:
    try:
        # If base_estimator is a pipeline, extract final estimator
        if hasattr(base_estimator, "named_steps"):
            final = base_estimator.named_steps.get("model", base_estimator)
        else:
            final = base_estimator
        explainer = shap.TreeExplainer(final)
        shap_values = explainer.shap_values(background) if hasattr(explainer, "shap_values") else explainer(background)
    except Exception:
        explainer = None
        shap_values = None

if explainer is None:
    # KernelExplainer fallback using predict_fn; compute expected value on background
    explainer = shap.KernelExplainer(predict_fn, background.values)

# Helper to compute and save force plot
def save_force(idx, filename):
    output_path = OUT / filename
    try:
        # compute shap values for single instance
        if isinstance(explainer, shap.KernelExplainer):
            vals = explainer.shap_values(test_features.iloc[idx].values, nsamples=200)
            ev = explainer.expected_value
            # shap.force_plot expects (base_value, shap_values, features)
            fig = shap.force_plot(ev, vals, test_features.iloc[idx], matplotlib=True)
            fig.savefig(output_path, bbox_inches="tight", dpi=200)
            plt.close(fig)
        else:
            vals = explainer.shap_values(test_features.iloc[[idx]])
            # TreeExplainer returns list for multi-class; handle
            if isinstance(vals, list):
                vals = vals[1]
            base = explainer.expected_value if hasattr(explainer, "expected_value") else explainer.base_value
            fig = shap.force_plot(base, vals[0], test_features.iloc[idx], matplotlib=True)
            fig.savefig(output_path, bbox_inches="tight", dpi=200)
            plt.close(fig)
    except Exception as e:
        Path(output_path).write_text(f"shap_failed: {e}")

save_force(tp_idx, "shap_force_tp.png")
save_force(fp_idx, "shap_force_fp.png")
save_force(fn_idx, "shap_force_fn.png")

print("done")
