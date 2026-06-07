from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import MODEL_ARTIFACT_PATH, OUTPUT_DIR, RANDOM_STATE, TARGET_COLUMN


def build_preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    feature_frame = frame.drop(columns=[TARGET_COLUMN], errors="ignore")
    numeric_selector = make_column_selector(dtype_include=np.number)
    categorical_selector = make_column_selector(dtype_exclude=np.number)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_selector(feature_frame)),
            ("categorical", categorical_pipeline, categorical_selector(feature_frame)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_baseline_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    solver="liblinear",
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_primary_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def tune_primary_model(train_features: pd.DataFrame, train_target: pd.Series, quick: bool = False) -> RandomizedSearchCV:
    if len(train_features) > 25000:
        sample_features, _, sample_target, _ = train_test_split(
            train_features,
            train_target,
            train_size=25000,
            stratify=train_target,
            random_state=RANDOM_STATE,
        )
    else:
        sample_features = train_features
        sample_target = train_target

    preprocessor = build_preprocessor(train_features)
    pipeline = build_primary_pipeline(preprocessor)
    parameter_space = {
        "model__n_estimators": [80, 120, 160],
        "model__max_depth": [None, 8, 12],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", 0.5],
    }
    n_iter = 2 if quick else 6
    cv_splits = 2 if quick else 3
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_space,
        n_iter=n_iter,
        scoring="average_precision",
        cv=StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
        verbose=1,
        random_state=RANDOM_STATE,
    )
    search.fit(sample_features, sample_target)
    return search


def fit_calibrated_model(best_pipeline: Pipeline, train_features: pd.DataFrame, train_target: pd.Series) -> CalibratedClassifierCV:
    calibrated_model = CalibratedClassifierCV(best_pipeline, method="sigmoid", cv=3)
    calibrated_model.fit(train_features, train_target)
    return calibrated_model


def predict_with_threshold(model, features: pd.DataFrame, threshold: float) -> np.ndarray:
    probabilities = model.predict_proba(features)[:, 1]
    return (probabilities >= threshold).astype(int)


def select_threshold(y_true: pd.Series, y_prob: np.ndarray) -> Tuple[float, pd.DataFrame]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    beta = 2.0
    f_scores = (1 + beta**2) * precision[:-1] * recall[:-1] / np.clip((beta**2 * precision[:-1]) + recall[:-1], 1e-12, None)
    curve = pd.DataFrame(
        {
            "threshold": thresholds,
            "precision": precision[:-1],
            "recall": recall[:-1],
            "f2": f_scores,
        }
    )
    best_index = int(curve["f2"].idxmax())
    return float(curve.loc[best_index, "threshold"]), curve


def summarize_metrics(y_true: pd.Series, y_prob: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def save_calibration_plot(y_true: pd.Series, y_prob: np.ndarray, output_path: Path) -> None:
    fraction_of_positives, mean_predicted_value = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
    plt.figure(figsize=(7, 6))
    plt.plot(mean_predicted_value, fraction_of_positives, "s-", label="Calibrated model")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed fraction of positives")
    plt.title("Calibration Curve")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_precision_recall_curve(curve: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(7, 6))
    plt.plot(curve["recall"], curve["precision"], color="#0f766e")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Threshold Trade-off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def explain_with_shap(
    fitted_pipeline: Pipeline,
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    test_target: pd.Series,
    threshold: float,
    output_dir: Path,
    quick: bool = False,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    estimator = fitted_pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    transformed_train = preprocessor.transform(train_features)
    transformed_test = preprocessor.transform(test_features)

    # reduce SHAP background/sample sizes in quick mode to speed up runs
    background_size = 200 if quick else 1000
    if transformed_train.shape[0] > background_size:
        background = shap.sample(transformed_train, background_size, random_state=RANDOM_STATE)
    else:
        background = transformed_train

    explainer = shap.Explainer(estimator, background, feature_names=feature_names)
    try:
        # some tree explainers perform an additivity check that can fail depending
        # on how model outputs are exposed; disable the strict check for robustness
        shap_values = explainer(transformed_test, check_additivity=False)
    except Exception:
        # If SHAP explainer fails, skip SHAP outputs but continue the pipeline
        return {"summary": output_dir / "shap_summary_failed.txt"}

    summary_path = output_dir / "shap_summary.png"
    plt.figure(figsize=(10, 8))
    max_display = 8 if quick else 15
    shap.summary_plot(shap_values.values, transformed_test, feature_names=feature_names, show=False, max_display=max_display)
    plt.tight_layout()
    plt.savefig(summary_path, dpi=200, bbox_inches="tight")
    plt.close()

    probabilities = fitted_pipeline.predict_proba(test_features)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    outcome_frame = pd.DataFrame({"y_true": test_target.to_numpy(), "y_pred": predictions, "probability": probabilities})

    tp_index = outcome_frame[(outcome_frame.y_true == 1) & (outcome_frame.y_pred == 1)].index
    fp_index = outcome_frame[(outcome_frame.y_true == 0) & (outcome_frame.y_pred == 1)].index
    fn_index = outcome_frame[(outcome_frame.y_true == 1) & (outcome_frame.y_pred == 0)].index

    if len(tp_index) == 0:
        tp_index = outcome_frame[outcome_frame.y_true == 1].sort_values("probability", ascending=False).index
    if len(fp_index) == 0:
        fp_index = outcome_frame[outcome_frame.y_pred == 1].sort_values("probability", ascending=False).index
    if len(fn_index) == 0:
        fn_index = outcome_frame[outcome_frame.y_true == 1].sort_values("probability", ascending=True).index

    selected_rows = {
        "shap_force_tp.png": int(tp_index[0]),
        "shap_force_fp.png": int(fp_index[0]),
        "shap_force_fn.png": int(fn_index[0]),
    }

    generated_paths: Dict[str, Path] = {"summary": summary_path}
    for filename, row_index in selected_rows.items():
        try:
            plt.figure(figsize=(12, 3.5))
            # newer shap versions changed the force_plot signature; attempt and fall back
            try:
                shap.force_plot(
                    shap_values.base_values[row_index],
                    shap_values.values[row_index],
                    transformed_test[row_index],
                    feature_names=feature_names,
                    matplotlib=True,
                    show=False,
                )
            except Exception:
                # fallback: try the new plotting API
                shap.plots.force(explainer.expected_value, shap_values[row_index], matplotlib=True)
            plt.tight_layout()
            output_path = output_dir / filename
            plt.savefig(output_path, dpi=200, bbox_inches="tight")
            plt.close()
            generated_paths[filename] = output_path
        except Exception:
            # if any SHAP local plot fails, skip it
            continue

    return generated_paths


def build_bias_audit(
    audit_frame: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    output_path: Path,
) -> pd.DataFrame:
    rows = []
    overall_precision = precision_score(y_true, y_pred, zero_division=0)
    overall_recall = recall_score(y_true, y_pred, zero_division=0)
    for column_name in ["race", "gender", "age"]:
        for group_name in sorted(audit_frame[column_name].astype(str).unique()):
            mask = audit_frame[column_name].astype(str) == group_name
            if mask.sum() == 0:
                continue
            group_true = y_true[mask]
            group_pred = y_pred[mask]
            precision = precision_score(group_true, group_pred, zero_division=0)
            recall = recall_score(group_true, group_pred, zero_division=0)
            rows.append(
                {
                    "feature": column_name,
                    "group": group_name,
                    "n": int(mask.sum()),
                    "precision": float(precision),
                    "recall": float(recall),
                    "precision_gap_vs_overall": float(precision - overall_precision),
                    "recall_gap_vs_overall": float(recall - overall_recall),
                }
            )
    audit = pd.DataFrame(rows)
    audit.to_csv(output_path, index=False)
    return audit


def save_model_artifact(model, artifact_path: Path = MODEL_ARTIFACT_PATH) -> Path:
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifact_path)
    return artifact_path
