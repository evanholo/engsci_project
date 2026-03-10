from __future__ import annotations

import io
import json
import sys
from dataclasses import asdict
from unittest.mock import patch

import pytest

from analyze import compute_metrics, load_csv, parse_args, parse_returns, run_pipeline
from test_data import TWO_ASSET_CSV, TWO_ASSET_DATES, TWO_ASSET_NAMES
from risk_metrics import (
    Allocation,
    AnalysisResult,
    AssetMetric,
    PortfolioMetrics,
)


# load_csv tests
def test_load_csv_from_file(two_asset_csv_path):
    csv_data = load_csv(two_asset_csv_path)
    assert isinstance(csv_data, list)
    assert len(csv_data) == 5
    assert "date" in csv_data[0]
    assert len(csv_data[0]) == 3


@pytest.mark.parametrize(
    "content",
    ["", "date,A,B\n"],
    ids=["empty_file", "header_only"],
)
def test_load_csv_empty_raises(tmp_path, content):
    f = tmp_path / "input.csv"
    f.write_text(content)
    with pytest.raises(ValueError, match="empty"):
        load_csv(str(f))


def test_load_csv_from_stdin():
    with patch.object(sys, "stdin", io.StringIO(TWO_ASSET_CSV)):
        rows = load_csv(None)
    assert len(rows) == 5
    assert [r["date"] for r in rows] == TWO_ASSET_DATES
    assert list(rows[0].keys())[1:] == TWO_ASSET_NAMES


# parse_returns tests
def test_parse_returns_happy_path():
    csv_data = [
        {"date": "2024-01-02", "asset1": "0.01", "asset2": "0.02"},
        {"date": "2024-01-03", "asset1": "-0.02", "asset2": "0.01"},
    ]
    parsed = parse_returns(csv_data)
    assert parsed.asset_names == ["asset1", "asset2"]
    assert parsed.dates == ["2024-01-02", "2024-01-03"]
    assert len(parsed.matrix) == 2
    assert parsed.matrix[0] == pytest.approx([0.01, 0.02])


@pytest.mark.parametrize(
    "csv_data, match",
    [
        (
            [{"notdate": "2024-01-02", "A": "0.01"}],
            "date",
        ),
        (
            [{"date": "2024-01-02"}],
            "at least one asset",
        ),
    ],
    ids=["missing_date_header", "no_asset_columns"],
)
def test_parse_returns_errors(csv_data, match):
    with pytest.raises(ValueError, match=match):
        parse_returns(csv_data)


def test_parse_returns_empty_cell_is_none():
    csv_data = [
        {"date": "2024-01-02", "A": ""},
    ]
    parsed = parse_returns(csv_data)
    assert parsed.matrix[0][0] is None


# compute_metrics tests
def test_compute_metrics_result_structure(two_asset_filled):
    result = compute_metrics(
        two_asset_filled,
        weights=[0.6, 0.4],
        risk_free_rate_annual=0.0,
        trading_days=252,
    )
    assert isinstance(result, AnalysisResult)

    # Metadata
    assert result.metadata.csv_rows == 5
    assert result.metadata.date_range.start == "2024-01-02"
    assert result.metadata.date_range.end == "2024-01-08"

    # Parameters
    assert result.parameters.risk_free_rate_annual == pytest.approx(0.0)
    assert result.parameters.trading_days_per_year == 252

    # Allocations
    assert len(result.allocations) == 2
    assert result.allocations[0] == Allocation(asset="assetA", weight=0.6)
    assert result.allocations[1] == Allocation(asset="assetB", weight=0.4)

    # Portfolio metrics
    assert isinstance(result.metrics, PortfolioMetrics)
    assert result.metrics.annualized_return == pytest.approx(0.9072)
    assert result.metrics.max_drawdown == pytest.approx(-0.014)
    assert result.metrics.annualized_volatility > 0.0

    # Per-asset metrics
    assert len(result.assets) == 2
    assert all(isinstance(a, AssetMetric) for a in result.assets)


# parse_args tests
@pytest.mark.parametrize(
    "value",
    ["0", "-1"],
    ids=["zero", "negative"],
)
def test_parse_args_non_positive(two_asset_csv_path, value):
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--input",
                two_asset_csv_path,
                "--weights",
                "0.6",
                "0.4",
                "--trading-days",
                value,
            ]
        )


# run_pipeline tests
@pytest.mark.parametrize(
    "weights, match",
    [
        ([0.5, 0.3, 0.2], "Expected 2"),
        ([-0.5, 1.5], "Negative"),
        ([0.8, 0.7], "sum to 1.0"),
    ],
    ids=["wrong_count", "negative_weights", "sum_gt_one"],
)
def test_run_pipeline_validation_errors(two_asset_csv_path, weights, match):
    with pytest.raises(ValueError, match=match):
        run_pipeline(two_asset_csv_path, weights, 0.0, 252)


def test_run_pipeline_happy_path(two_asset_csv_path):
    result = run_pipeline(two_asset_csv_path, [0.6, 0.4], 0.0, 252)
    assert isinstance(result, AnalysisResult)
    payload = asdict(result)
    assert payload["metadata"]["csv_rows"] == 5
    assert "metrics" in payload
    assert "allocations" in payload
    assert "metadata" in payload
    assert "parameters" in payload
    assert "assets" in payload


def test_pipeline_no_input_file():
    with pytest.raises(OSError):
        run_pipeline("/tmp/no_such_file_ever.csv", [0.5, 0.5], 0.0, 252)


def test_pipeline_output_to_file(two_asset_csv_path, tmp_path):
    result = run_pipeline(two_asset_csv_path, [0.6, 0.4], 0.0, 252)
    out_file = tmp_path / "result.json"
    out_file.write_text(json.dumps(asdict(result), indent=2))
    assert out_file.exists()
    assert json.loads(out_file.read_text()) == asdict(result)


def test_pipeline_with_generated_returns_csv(generated_returns_csv_path):
    csv_data = load_csv(str(generated_returns_csv_path))
    n_assets = len(csv_data[0]) - 1
    weights = [1.0 / n_assets] * n_assets
    result = run_pipeline(str(generated_returns_csv_path), weights, 0.0, 252)
    assert result.metadata.csv_rows > 0
    assert len(result.assets) == n_assets
