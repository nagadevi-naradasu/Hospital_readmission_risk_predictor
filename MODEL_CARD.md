# Model Card: Hospital Readmission Risk Predictor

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
- Decision threshold: 0.088, selected on the validation precision-recall curve with an F2 preference.

## Performance
- Baseline validation ROC-AUC: 0.641
- Baseline validation PR-AUC: 0.204
- Validation ROC-AUC: 0.663
- Validation PR-AUC: 0.218
- Test ROC-AUC: 0.670
- Test PR-AUC: 0.229
- Test Brier score: 0.096
- Test precision: 0.154
- Test recall: 0.757
- Test F1: 0.256

## Fairness Audit
- Bias audit output saved to `outputs/bias_audit.csv`.
- Number of subgroup rows evaluated: 18.
- Largest recall gap vs overall: -0.757.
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
