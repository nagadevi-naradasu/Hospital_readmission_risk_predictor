from __future__ import annotations

import pandas as pd

from .config import LEAKY_DISCHARGE_IDS


AGE_ORDER = [
    "[0-10)",
    "[10-20)",
    "[20-30)",
    "[30-40)",
    "[40-50)",
    "[50-60)",
    "[60-70)",
    "[70-80)",
    "[80-90)",
    "[90-100)",
]
AGE_TO_ORDER = {age: index for index, age in enumerate(AGE_ORDER)}


def binarize_target(series: pd.Series) -> pd.Series:
    return (series == "<30").astype(int)


def map_age_to_order(age_value: str) -> int:
    return AGE_TO_ORDER.get(str(age_value), -1)


def _bucket_icd9_code(raw_value: object) -> str:
    if pd.isna(raw_value):
        return "Missing"
    code = str(raw_value).strip()
    if code in {"", "?", "nan", "None"}:
        return "Missing"
    if code.startswith("V"):
        return "Supplementary"
    if code.startswith("E"):
        return "External"

    try:
        numeric_code = float(code)
    except ValueError:
        return "Other"

    if 390 <= numeric_code <= 459 or numeric_code == 785:
        return "Circulatory"
    if 460 <= numeric_code <= 519 or numeric_code == 786:
        return "Respiratory"
    if 520 <= numeric_code <= 579 or numeric_code == 787:
        return "Digestive"
    if 250 <= numeric_code < 251:
        return "Diabetes"
    if 800 <= numeric_code <= 999:
        return "Injury"
    if 710 <= numeric_code <= 739:
        return "Musculoskeletal"
    if 580 <= numeric_code <= 629 or numeric_code == 788:
        return "Genitourinary"
    if 140 <= numeric_code <= 239:
        return "Neoplasms"
    return "Other"


def clean_categorical_missing_values(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column_name in result.columns:
        if column_name in {"race", "gender", "age"}:
            continue
        if result[column_name].dtype == "object":
            result[column_name] = result[column_name].replace("?", "Missing")
    result["race"] = result["race"].replace("?", "Unknown")
    result["gender"] = result["gender"].replace("?", "Unknown")
    result["age"] = result["age"].replace("?", "Unknown")
    return result


def group_diagnosis_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column_name in ["diag_1", "diag_2", "diag_3"]:
        grouped_column = f"{column_name}_group"
        result[grouped_column] = result[column_name].map(_bucket_icd9_code)
    return result.drop(columns=["diag_1", "diag_2", "diag_3"], errors="ignore")


def prepare_modeling_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result = result[~result["discharge_disposition_id"].isin(LEAKY_DISCHARGE_IDS)].copy()
    result = clean_categorical_missing_values(result)
    result = group_diagnosis_columns(result)
    result["readmitted_binary"] = binarize_target(result["readmitted"])
    result["age_order"] = result["age"].map(map_age_to_order).astype(int)
    result = result.drop(columns=["readmitted"], errors="ignore")
    for column_name in ["encounter_id", "patient_nbr"]:
        result = result.drop(columns=column_name, errors="ignore")
    return result.reset_index(drop=True)
