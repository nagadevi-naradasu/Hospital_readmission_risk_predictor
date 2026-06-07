from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import MODEL_ARTIFACT_PATH, OUTPUT_DIR, RANDOM_STATE, TARGET_COLUMN
from .data import load_raw_data
from .features import prepare_modeling_frame
from .modeling import (
    build_baseline_pipeline,
    build_bias_audit,
    build_preprocessor,
    fit_calibrated_model,
    predict_with_threshold,
    save_calibration_plot,
    save_model_artifact,
    save_precision_recall_curve,
    select_threshold,
    summarize_metrics,
    tune_primary_model,
    explain_with_shap,
)


def run_experiment(data_path: Path | None = None, output_dir: Path = OUTPUT_DIR, quick: bool = False) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_frame = load_raw_data(data_path)
    prepared_frame = prepare_modeling_frame(raw_frame)

    # Quick mode: subsample the dataset to speed up end-to-end runs for submission
    if quick:
        max_rows = min(5000, len(prepared_frame))
        prepared_frame = prepared_frame.sample(n=max_rows, random_state=RANDOM_STATE).reset_index(drop=True)

    target = prepared_frame[TARGET_COLUMN]
    features = prepared_frame.drop(columns=[TARGET_COLUMN])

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

    preprocessor = build_preprocessor(train_features.assign(**{TARGET_COLUMN: train_target}))

    baseline = build_baseline_pipeline(preprocessor)
    baseline.fit(train_features, train_target)
    baseline_validation_prob = baseline.predict_proba(validation_features)[:, 1]
    baseline_validation_pred = (baseline_validation_prob >= 0.5).astype(int)
    baseline_metrics = summarize_metrics(validation_target, baseline_validation_prob, baseline_validation_pred)

    search = tune_primary_model(train_features, train_target, quick=quick)
    best_pipeline = search.best_estimator_

    calibrated_model = fit_calibrated_model(best_pipeline, train_features, train_target)
    validation_prob = calibrated_model.predict_proba(validation_features)[:, 1]
    threshold, threshold_curve = select_threshold(validation_target, validation_prob)
    validation_pred = predict_with_threshold(calibrated_model, validation_features, threshold)
    validation_metrics = summarize_metrics(validation_target, validation_prob, validation_pred)

    test_prob = calibrated_model.predict_proba(test_features)[:, 1]
    test_pred = predict_with_threshold(calibrated_model, test_features, threshold)
    test_metrics = summarize_metrics(test_target, test_prob, test_pred)

    calibration_path = output_dir / "calibration_curve.png"
    save_calibration_plot(test_target, test_prob, calibration_path)
    pr_curve_path = output_dir / "precision_recall_curve.png"
    save_precision_recall_curve(threshold_curve, pr_curve_path)

    shap_paths = explain_with_shap(best_pipeline, train_features, test_features, test_target, threshold, output_dir, quick=quick)

    audit_path = output_dir / "bias_audit.csv"
    audit_frame = features.loc[test_features.index, ["race", "gender", "age"]].reset_index(drop=True)
    bias_audit = build_bias_audit(audit_frame, test_target.reset_index(drop=True), test_pred, audit_path)

    final_model_path = save_model_artifact(calibrated_model, MODEL_ARTIFACT_PATH)

    results = {
        "baseline_validation": baseline_metrics,
        "validation": validation_metrics,
        "test": test_metrics,
        "threshold": float(threshold),
        "model_path": str(final_model_path),
        "artifacts": {
            "calibration_curve": str(calibration_path),
            "precision_recall_curve": str(pr_curve_path),
            **{name: str(path) for name, path in shap_paths.items()},
            "bias_audit": str(audit_path),
        },
        "bias_summary": {
            "rows": int(len(bias_audit)),
            "max_recall_gap": float(bias_audit["recall_gap_vs_overall"].min()) if not bias_audit.empty else 0.0,
        },
    }
    return results


def build_model_card(results: dict, output_path: Path) -> None:
    test_metrics = results["test"]
    validation_metrics = results["validation"]
    baseline_metrics = results["baseline_validation"]
    threshold = results["threshold"]
    summary = results["bias_summary"]

    card_text = f"""# Model Card: Hospital Readmission Risk Predictor

## Overview
This model predicts 30-day readmission for diabetic hospital encounters using the UCI Diabetes 130-US Hospitals dataset.

## Intended Use
- Support discharge planning and targeted follow-up.
- Prioritize review of patients with elevated readmission risk.

## Training Data
- Source: Diabetes 130-US Hospitals (1999-2008).
- Target: `readmitted_binary` where 1 = `<30` and 0 = `>30` or `NO`.
- Leakage control: rows with discharge dispositions associated with death or hospice were removed, and `discharge_disposition_id` was not used as a feature.

## Model Details
- Baseline: Logistic Regression with class balancing.
- Primary model: Random Forest with randomized hyperparameter search.
- Calibration: Sigmoid calibration via `CalibratedClassifierCV`.
- Decision threshold: {threshold:.3f}, selected on the validation precision-recall curve with an F2 preference.

## Performance
- Baseline validation ROC-AUC: {baseline_metrics['roc_auc']:.3f}
- Baseline validation PR-AUC: {baseline_metrics['pr_auc']:.3f}
- Validation ROC-AUC: {validation_metrics['roc_auc']:.3f}
- Validation PR-AUC: {validation_metrics['pr_auc']:.3f}
- Test ROC-AUC: {test_metrics['roc_auc']:.3f}
- Test PR-AUC: {test_metrics['pr_auc']:.3f}
- Test Brier score: {test_metrics['brier']:.3f}
- Test precision: {test_metrics['precision']:.3f}
- Test recall: {test_metrics['recall']:.3f}
- Test F1: {test_metrics['f1']:.3f}

## Fairness Audit
- Bias audit output saved to `outputs/bias_audit.csv`.
- Number of subgroup rows evaluated: {summary['rows']}.
- Largest recall gap vs overall: {summary['max_recall_gap']:.3f}.
- If a subgroup shows recall more than 10% below the overall rate, it should be reviewed carefully in clinical deployment.

## Explainability
- Global SHAP summary saved to `outputs/shap_summary.png`.
- Local SHAP force plots saved for a true positive, false positive, and false negative.

## Limitations
- The dataset is older and may not reflect current care pathways.
- Some subgroup performance gaps can reflect historical documentation bias and class imbalance.
- The model is not a substitute for clinician judgment.

## Reproducibility
- Pipeline artifact: `pipeline.pkl`
- Dependencies: `requirements.txt`
- Containerization: `Dockerfile` and `docker-compose.yml`
"""
    output_path.write_text(card_text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the hospital readmission predictor.")
    parser.add_argument("--data-path", type=Path, default=None, help="Optional path to diabetic_data.csv.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Directory for generated artifacts.")
    parser.add_argument("--model-card-path", type=Path, default=Path("MODEL_CARD.md"), help="Model card output path.")
    parser.add_argument("--quick", action="store_true", help="Run a faster quick mode for debugging and submission")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_experiment(args.data_path, args.output_dir, quick=args.quick)
    build_model_card(results, args.model_card_path)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
