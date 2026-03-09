import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from generate_csv import generate_returns_csv
from risk_metrics import FilledReturns

from test_data import (
    TWO_ASSET_CSV,
    TWO_ASSET_DATES,
    TWO_ASSET_MATRIX,
    TWO_ASSET_NAMES,
)


# Used by: test_compute_metrics_result_structure
@pytest.fixture
def two_asset_filled():
    return FilledReturns(
        dates=TWO_ASSET_DATES,
        asset_names=TWO_ASSET_NAMES,
        matrix=TWO_ASSET_MATRIX,
    )


# Used by: test_load_csv_from_file, test_run_pipeline_*, test_parse_args_*, test_pipeline_*
@pytest.fixture
def two_asset_csv_path(tmp_path):
    csv_path = tmp_path / "two_asset.csv"
    csv_path.write_text(TWO_ASSET_CSV)
    return str(csv_path)


# Used by: test_pipeline_with_generated_returns_csv
@pytest.fixture
def generated_returns_csv_path(tmp_path):
    csv_path = tmp_path / "returns.csv"
    generate_returns_csv(str(csv_path), seed=42)
    return csv_path
