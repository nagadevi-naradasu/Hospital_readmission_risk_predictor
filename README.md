# Hospital Readmission Risk Predictor

End-to-end machine learning project for predicting 30-day hospital readmission in diabetic patients, with leakage control, calibration, SHAP explainability, and subgroup bias auditing.

## Project Contents
- `src/hospital_readmission/`: data loading, feature engineering, training, calibration, SHAP, and bias audit code.
- `notebooks/eda.ipynb`: exploratory analysis notebook.
- `notebooks/modelling.ipynb`: modeling and evaluation notebook.
- `outputs/`: generated plots and audit tables.
- `pipeline.pkl`: serialized calibrated model pipeline.
- `MODEL_CARD.md`: model documentation and limitations.

## Setup
1. Create and activate a Python 3.11 environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Optionally copy `.env.example` to `.env` and adjust paths if needed.

## Data
The training script downloads the UCI Diabetes 130-US Hospitals dataset automatically if `data/diabetic_data.csv` is not present.

If you already have the file, place it at `data/diabetic_data.csv` or pass `--data-path` to the training command.

## Run the Pipeline
Quick mode (fast, uses a subsample and reduced tuning; suitable for debugging and producing example artifacts quickly):
```powershell
python -m hospital_readmission.train --quick
```

Full training (production-quality; uses full dataset and full hyperparameter search — may take 30–120 minutes depending on your machine):
```powershell
python -m hospital_readmission.train
```

Optional with explicit data path and output dir:
```powershell
python -m hospital_readmission.train --data-path data/diabetic_data.csv --output-dir outputs
```

## Docker
Build and run the project in a container:
```bash
docker compose up --build
```

## Expected Outputs
- `pipeline.pkl`
- `outputs/calibration_curve.png`
- `outputs/precision_recall_curve.png`
- `outputs/shap_summary.png`
- `outputs/shap_force_tp.png`
- `outputs/shap_force_fp.png`
- `outputs/shap_force_fn.png`
- `outputs/bias_audit.csv`

## Reproducibility Notes
- Target binarization: `<30` is positive; `>30` and `NO` are negative.
- Leakage handling: discharge dispositions indicating death/hospice are removed before training, and `discharge_disposition_id` is excluded from features.
- Thresholding: the operating threshold is chosen from the validation precision-recall curve with an F2 preference.
