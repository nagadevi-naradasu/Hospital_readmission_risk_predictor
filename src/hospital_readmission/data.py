from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from .config import DATA_DIR, RAW_ARCHIVE_NAME, RAW_DATA_FILENAME, RAW_DATA_URL


def download_dataset(data_dir: Path = DATA_DIR) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / RAW_DATA_FILENAME
    archive_path = data_dir / RAW_ARCHIVE_NAME

    if csv_path.exists():
        return csv_path

    response = requests.get(RAW_DATA_URL, timeout=120)
    response.raise_for_status()
    archive_path.write_bytes(response.content)

    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        for member_name in archive.namelist():
            if member_name.endswith(".csv"):
                csv_path.write_bytes(archive.read(member_name))
                break

    if not csv_path.exists():
        raise FileNotFoundError("Could not locate diabetic_data.csv in the downloaded archive.")

    return csv_path


def load_raw_data(data_path: Optional[Path] = None) -> pd.DataFrame:
    resolved_path = Path(data_path) if data_path else download_dataset()
    return pd.read_csv(resolved_path)
