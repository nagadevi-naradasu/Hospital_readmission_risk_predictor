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
from hospital_readmission.config import RANDOM_STATE, TARGET_COLUMN

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

model_path = Path("pipeline.pkl")
if not model_path.exists():
    raise SystemExit("pipeline.pkl not found; run train.py first")
model = joblib.load(model_path)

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

# extract preprocessor and estimator from pipeline
if hasattr(model, 'base_estimator'):
    base = model.base_estimator
elif hasattr(model, 'estimator'):
    base = model.estimator
else:
    base = model

if hasattr(base, 'named_steps'):
    preprocessor = base.named_steps.get('preprocessor')
    estimator = base.named_steps.get('model') or base
else:
    # assume pipeline-like
    preprocessor = getattr(base, 'preprocessor', None)
    estimator = getattr(base, 'model', base)

if preprocessor is None:
    raise SystemExit('preprocessor not found in pipeline')

# transform
trans_train = preprocessor.transform(train_features)
trans_test = preprocessor.transform(test_features)
feature_names = preprocessor.get_feature_names_out()

# background sample
bg = trans_train if trans_train.shape[0] <= 200 else shap.sample(trans_train, 200, random_state=RANDOM_STATE)

# create explainer and compute shap values (disable additivity check)
# create explainer once and compute shap per-sample (faster)
explainer = shap.Explainer(estimator, bg, feature_names=feature_names)


# compute threshold from validation
val_prob = model.predict_proba(validation_features)[:,1]
from hospital_readmission.modeling import select_threshold
threshold, _ = select_threshold(validation_target, val_prob)

# select TP/FP/FN indices on test set
probs = model.predict_proba(test_features)[:,1]
preds = (probs >= threshold).astype(int)
out = pd.DataFrame({'y_true': test_target.values, 'y_pred': preds, 'prob': probs})

def pick_index(cond, fallback_sort_asc=False):
    try:
        return int(out[cond].index[0])
    except Exception:
        if fallback_sort_asc:
            return int(out[out.y_true==1].sort_values('prob', ascending=True).index[0])
        return int(out[out.y_true==1].sort_values('prob', ascending=False).index[0])

try:
    tp_i = pick_index((out.y_true==1)&(out.y_pred==1))
except Exception:
    tp_i = pick_index(out.y_true==1)
try:
    fp_i = pick_index((out.y_true==0)&(out.y_pred==1))
except Exception:
    fp_i = pick_index(out.y_pred==1)
try:
    fn_i = pick_index((out.y_true==1)&(out.y_pred==0), fallback_sort_asc=True)
except Exception:
    fn_i = pick_index(out.y_true==1)

# helper to save waterfall plot
def save_water(idx, fname):
    path = OUT / fname
    try:
        s = explainer(trans_test[idx], check_additivity=False)
        fig = shap.plots.waterfall(s, show=False)
        plt.savefig(path, bbox_inches='tight', dpi=200)
        plt.close()
    except Exception as e:
        Path(path).write_text(f'shap_failed:{e}')

save_water(tp_i, 'shap_force_tp.png')
save_water(fp_i, 'shap_force_fp.png')
save_water(fn_i, 'shap_force_fn.png')
print('done')
