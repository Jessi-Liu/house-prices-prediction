"""
Central configuration: paths, constants, and reproducibility settings.

All paths are resolved relative to the project root, so the project runs
on any machine after `git clone` with no edits. No hard-coded local paths.
"""
from pathlib import Path

# Project root = parent of the `src/` directory that holds this file.
ROOT = Path(__file__).resolve().parents[1]

# Data
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"

TRAIN_RAW = DATA_RAW / "train.csv"
TEST_RAW = DATA_RAW / "test.csv"
SAMPLE_SUBMISSION = DATA_RAW / "sample_submission.csv"

TRAIN_PROCESSED = DATA_PROCESSED / "train_clean.csv"
TEST_PROCESSED = DATA_PROCESSED / "test_clean.csv"

# Outputs
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
SUBMISSIONS = OUTPUTS / "submissions"

# Modeling
TARGET = "SalePrice"
ID_COL = "Id"
SEED = 42
N_FOLDS = 5

# Ensure output dirs exist when imported.
for _d in (DATA_PROCESSED, FIGURES, SUBMISSIONS):
    _d.mkdir(parents=True, exist_ok=True)
