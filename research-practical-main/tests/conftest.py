"""Pytest fixtures and paths for acceptance tests."""
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
TRAIN_JSON = DATA_DIR / "conversations_train.json"
TEST_JSON = DATA_DIR / "conversations_test.json"
DB_PATH = DATA_DIR / "resident_database.db"
OUTPUT_DIR = REPO_ROOT / "output"


@pytest.fixture
def repo_root():
    return REPO_ROOT


@pytest.fixture
def data_dir():
    return DATA_DIR


@pytest.fixture
def conversations_train_json():
    return str(TRAIN_JSON)


@pytest.fixture
def conversations_test_json():
    return str(TEST_JSON)


@pytest.fixture
def db_path():
    return str(DB_PATH)


@pytest.fixture
def output_dir():
    return str(OUTPUT_DIR)


@pytest.fixture
def raw_train():
    with open(TRAIN_JSON) as f:
        return json.load(f)


@pytest.fixture
def raw_test():
    with open(TEST_JSON) as f:
        return json.load(f)
