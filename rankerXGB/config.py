"""
rankerXGB/config.py
Paths and hyperparameters for the XGBoost Ranker pipeline.
"""
from pathlib import Path

# ROJECT ROOT
ROOT_DIR = Path(__file__).resolve().parent.parent

# STAGE 1 OUTPUTS (INPUTS FOR RANKER)
# Thư mục chứa data thô sinh ra từ Stage 1
DATASET_DIR = ROOT_DIR / "data" / "rawdata"
METADATA_PATH = DATASET_DIR / "metadata.jsonl"
BASE_RADII_PATH = DATASET_DIR / "radii" / "base_radii.npy"

# RANKER INTERNAL DIRECTORIES
MODEL_DATA_DIR = ROOT_DIR / "rankerXGB" / "dataset"
ARTIFACTS_DIR = ROOT_DIR / "rankerXGB" / "model" / "artifacts"

# RANKER INTERMEDIATE FILES
RADII_PATH = MODEL_DATA_DIR / "radii.npy"
FEATURES_PATH = MODEL_DATA_DIR / "features.parquet"
FEATURES_GROUPS_PATH = MODEL_DATA_DIR / "features_grouped.parquet"

# RANKER TRAIN/VAL/TEST DATASETS
TRAIN_PATH = MODEL_DATA_DIR / "train.parquet"
VAL_PATH = MODEL_DATA_DIR / "val.parquet"
TEST_PATH = MODEL_DATA_DIR / "test.parquet"

# FINAL MODEL ARTIFACT
MODEL_PATH = ARTIFACTS_DIR / "xgb_ranker.json"

# PREPROCESSING HYPERPARAMETERS
MIN_GROUP_SIZE = 10
N_RELEVANCE_BINS = 5
TRAIN_FRAC = 0.8
VAL_FRAC = 0.1
# TEST_FRAC is implicitly 1.0 - TRAIN_FRAC - VAL_FRAC (0.1)

# EVALUATION HYPERPARAMETERS
EVAL_K = 8
RANDOM_BASELINE_DRAWS = 100

WINDOW_RADIUS = 50
SEED = 42

MOVE_TYPE_MAP = {
    "breakpoint_swap": 0,
    "low_density_swap": 1,
    "window_shuffle": 2,
    "random_swap": 3,
}
