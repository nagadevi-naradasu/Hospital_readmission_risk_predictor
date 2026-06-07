from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_ARTIFACT_PATH = PROJECT_ROOT / "pipeline.pkl"
RAW_ARCHIVE_NAME = "dataset_diabetes.zip"
RAW_DATA_FILENAME = "diabetic_data.csv"
RAW_DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00296/dataset_diabetes.zip"

READMITTED_COLUMN = "readmitted"
TARGET_COLUMN = "readmitted_binary"

TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20
RANDOM_STATE = 42

LEAKY_DISCHARGE_IDS = {11, 13, 14, 19, 20}
