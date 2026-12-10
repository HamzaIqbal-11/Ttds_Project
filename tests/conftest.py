"""Shared fixtures. Puts src/ on the path so tests import the same config the
scripts use, rather than re-declaring constants that could drift apart."""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import config as C  # noqa: E402

BUILD_FIRST = (
    "{path} not found. Build the artefacts first:\n"
    "    python src/prepare.py && python src/train.py"
)


def _require(path):
    if not path.exists():
        pytest.fail(BUILD_FIRST.format(path=path.relative_to(ROOT)), pytrace=False)
    return path


@pytest.fixture(scope="session")
def cfg():
    return C


@pytest.fixture(scope="session")
def features():
    return pd.read_parquet(_require(C.FEATURES_PARQUET))


@pytest.fixture(scope="session")
def prepare_log():
    return json.loads(_require(C.PREPARE_LOG).read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def experiment_log():
    return json.loads(_require(C.EXPERIMENT_LOG).read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def bundle():
    return joblib.load(_require(C.MODEL_BUNDLE))


@pytest.fixture(scope="session")
def splits(features):
    return {p: features[features["Split"] == p] for p in ("train", "val", "test")}
