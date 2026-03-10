from __future__ import annotations

import math

import pytest
from conftest import TWO_ASSET_MATRIX
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from risk_metrics import (
    annualized_return,
    covariance,
    covariance_matrix,
    forward_fill,
    max_drawdown,
    mean,
    per_asset_metrics,
    portfolio_daily_returns,
    portfolio_variance_from_cov,
    sample_variance,
    sharpe_ratio,
    std,
    validate_weights,
)

SERIES_A: list[float] = [row[0] for row in TWO_ASSET_MATRIX]
SERIES_B: list[float] = [row[1] for row in TWO_ASSET_MATRIX]

WEIGHTS: list[float] = [0.6, 0.4]

MEAN_A = 0.002  # (0.01 - 0.02 + 0.03 + 0.00 - 0.01) / 5
MEAN_B = 0.006  # (0.02 + 0.01 - 0.01 + 0.03 - 0.02) / 5
VAR_A = 0.00037  # sum-of-squares 0.00148 / 4
VAR_B = 0.00043  # sum-of-squares 0.00172 / 4
COV_AB = -0.00004  # cross-product sum -0.00016 / 4

PORTFOLIO_RETURNS: list[float] = [0.014, -0.008, 0.014, 0.012, -0.014]
MEAN_PORT = 0.0036
PORT_VAR_DAILY = 0.0001828


# mean tests
@pytest.mark.parametrize(
    "series, expected",
    [
        (SERIES_A, MEAN_A),
        (SERIES_B, MEAN_B),
        ([7.0], 7.0),
    ],
    ids=["series_a", "series_b", "single_element"],
)
def testmean(series, expected):
    assert mean(series) == pytest.approx(expected)


def testmean_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        mean([])


# sample_variance tests
@pytest.mark.parametrize(
    "series, expected",
    [
        (SERIES_A, VAR_A),
        (SERIES_B, VAR_B),
        ([42.0], 0.0),
        ([], 0.0),
    ],
    ids=["series_a", "series_b", "single_element", "empty"],
)
def testsample_variance_values(series, expected):
    assert sample_variance(series) == pytest.approx(expected)


# std tests
@pytest.mark.parametrize(
    "series, expected",
    [
        (SERIES_A, math.sqrt(VAR_A)),
        (SERIES_B, math.sqrt(VAR_B)),
        ([42.0], 0.0),
        ([], 0.0),
    ],
    ids=["series_a", "series_b", "single_element", "empty"],
)
def teststd_values(series, expected):
    assert std(series) == pytest.approx(expected)


# covariance tests
@pytest.mark.parametrize(
    "xs, ys, expected",
    [
        (SERIES_A, SERIES_B, COV_AB),
        (SERIES_A, SERIES_A, VAR_A),
        ([1.0], [2.0], 0.0),
        ([], [], 0.0),
    ],
    ids=["crosscovariance", "self_equals_variance", "single_element", "empty"],
)
def testcovariance_values(xs, ys, expected):
    assert covariance(xs, ys) == pytest.approx(expected)


def testcovariance_unequal_length_raises():
    with pytest.raises(ValueError, match="equal length"):
        covariance([1.0, 2.0], [3.0])


@given(data=st.data())
@settings(max_examples=100)
def testcovariance_symmetric(data):
    length = data.draw(st.integers(min_value=2, max_value=50), label="length")
    xs = [
        data.draw(
            st.floats(
                min_value=-1.0,
                max_value=1.0,
                allow_nan=False,
                allow_infinity=False,
            )
        )
        for _ in range(length)
    ]
    ys = [
        data.draw(
            st.floats(
                min_value=-1.0,
                max_value=1.0,
                allow_nan=False,
                allow_infinity=False,
            )
        )
        for _ in range(length)
    ]
    assert covariance(xs, ys) == pytest.approx(covariance(ys, xs))


# covariance_matrix tests
def testcovariance_matrix():
    cov = covariance_matrix([SERIES_A, SERIES_B])
    assert len(cov) == 2
    assert len(cov[0]) == 2
    assert cov[0][0] == pytest.approx(VAR_A)
    assert cov[0][1] == pytest.approx(COV_AB)
    assert cov[1][0] == pytest.approx(COV_AB)
    assert cov[1][1] == pytest.approx(VAR_B)


# forward_fill tests
@pytest.mark.parametrize(
    "matrix, expected",
    [
        ([], []),
        ([[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]]),
        (
            [[None, 2.0], [3.0, None]],
            [[None, 2.0], [3.0, 2.0]],
        ),
        (
            [[1.0], [None], [None], [5.0]],
            [[1.0], [1.0], [1.0], [5.0]],
        ),
        (
            [[None, 1.0]],
            [[None, 1.0]],
        ),
    ],
    ids=[
        "empty",
        "no_missing",
        "first_row_none_and_carry",
        "consecutive_missing",
        "single_row_with_none",
    ],
)
def test_forward_fill(matrix, expected):
    assert forward_fill(matrix) == expected


def test_forward_fill_all_none_first_row_carry():
    matrix = [[None, None], [None, 1.0], [2.0, None]]
    assert forward_fill(matrix) == [[None, None], [None, 1.0], [2.0, 1.0]]


# validate_weights tests
@pytest.mark.parametrize(
    "weights, n_assets, names, expect_ok, error_fragment",
    [
        ([0.5, 0.5], 2, None, True, None),
        ([0.5, 0.5], 3, None, False, "Expected 3"),
        ([0.5], 2, ["A", "B"], False, "A, B"),
        ([-0.1, 1.1], 2, None, False, "Negative"),
        ([0.6, 0.6], 2, None, False, "sum to 1.0"),
        ([0.3, 0.3], 2, None, False, "sum to 1.0"),
    ],
    ids=[
        "valid",
        "wrong_count",
        "wrong_count_with_names",
        "negative_weight",
        "sum_gt_one",
        "sum_lt_one",
    ],
)
def test_validate_weights(weights, n_assets, names, expect_ok, error_fragment):
    result = validate_weights(weights, n_assets, names)
    assert result.ok is expect_ok
    if expect_ok:
        assert result.error is None
    else:
        assert error_fragment in result.error


# portfolio_daily_returns tests
def test_portfolio_daily_returns():
    result = portfolio_daily_returns(TWO_ASSET_MATRIX, WEIGHTS)
    for r, e in zip(result, PORTFOLIO_RETURNS):
        assert r == pytest.approx(e)


def test_portfolio_daily_returns_empty():
    assert portfolio_daily_returns([], [0.5, 0.5]) == []


# portfolio_variance_from_cov tests
def test_portfolio_variance():
    cov = [[VAR_A, COV_AB], [COV_AB, VAR_B]]
    result = portfolio_variance_from_cov(WEIGHTS, cov)
    assert result == pytest.approx(PORT_VAR_DAILY)


@given(data=st.data())
@settings(max_examples=100)
def test_portfolio_variance_non_negative(data):
    n_assets = data.draw(st.integers(min_value=2, max_value=5), label="n_assets")
    n_days = data.draw(st.integers(min_value=3, max_value=30), label="n_days")

    asset_series = [
        [
            data.draw(
                st.floats(
                    min_value=-0.1,
                    max_value=0.1,
                    allow_nan=False,
                    allow_infinity=False,
                )
            )
            for _ in range(n_days)
        ]
        for _ in range(n_assets)
    ]

    raw = [
        data.draw(
            st.floats(
                min_value=0.01,
                max_value=10.0,
                allow_nan=False,
                allow_infinity=False,
            )
        )
        for _ in range(n_assets)
    ]
    total = math.fsum(raw)
    weights = [x / total for x in raw]

    cov = covariance_matrix(asset_series)
    var = portfolio_variance_from_cov(weights, cov)
    assert var >= -1e-12


# sharpe_ratio tests
def test_sharpe_ratio():
    expected = math.sqrt(252) * MEAN_PORT / math.sqrt(PORT_VAR_DAILY)
    assert sharpe_ratio(PORTFOLIO_RETURNS, 0.0, 252) == pytest.approx(expected)


@pytest.mark.parametrize(
    "returns, rf, trading_days, expected",
    [
        ([], 0.0367, 252, 0.0),
        ([0.0, 0.0, 0.0, 0.0], 0.0, 252, 0.0),
        ([0.0, 0.0, 0.0, 0.0], 0.0367, 252, 0.0),
    ],
    ids=["empty_returns", "zero_returns_zero_rf", "zero_returns_nonzero_rf"],
)
def test_sharpe_ratio_edge_cases(returns, rf, trading_days, expected):
    assert sharpe_ratio(returns, rf, trading_days) == expected


# max_drawdown tests
def test_max_drawdown():
    assert max_drawdown(PORTFOLIO_RETURNS) == pytest.approx(-0.014)


def test_max_drawdown_empty():
    assert max_drawdown([]) == pytest.approx(0.0)


@given(data=st.data())
@settings(max_examples=100)
def test_max_drawdown_bounds(data):
    length = data.draw(st.integers(min_value=1, max_value=100), label="length")
    returns = [
        data.draw(
            st.floats(
                min_value=-0.5,
                max_value=0.5,
                allow_nan=False,
                allow_infinity=False,
            )
        )
        for _ in range(length)
    ]
    assume(all(r > -1.0 for r in returns))
    dd = max_drawdown(returns)
    assert -1.0 <= dd <= 0.0


# annualized_return tests
def test_annualized_return():
    assert annualized_return(PORTFOLIO_RETURNS, 252) == pytest.approx(0.9072)


def test_annualized_return_empty():
    assert annualized_return([], 252) == pytest.approx(0.0)


# per_asset_metrics tests
def test_per_asset_metrics():
    asset_series = [SERIES_A, SERIES_B]
    cov = covariance_matrix(asset_series)
    result = per_asset_metrics(
        asset_names=["assetA", "assetB"],
        asset_series=asset_series,
        weights=WEIGHTS,
        cov=cov,
        risk_free_rate_annual=0.0,
        trading_days=252,
    )
    assert len(result) == 2

    a = result[0]
    assert a.asset == "assetA"
    assert a.weight == pytest.approx(0.6)
    assert a.annualized_volatility == pytest.approx(math.sqrt(VAR_A * 252))
    expected_sharpe_a = math.sqrt(252) * MEAN_A / math.sqrt(VAR_A)
    assert a.sharpe_ratio == pytest.approx(expected_sharpe_a)
    assert a.variance_contribution == pytest.approx(0.6 * 0.000206 / PORT_VAR_DAILY)

    b = result[1]
    assert b.asset == "assetB"
    assert b.weight == pytest.approx(0.4)
    assert b.annualized_volatility == pytest.approx(math.sqrt(VAR_B * 252))
    expected_sharpe_b = math.sqrt(252) * MEAN_B / math.sqrt(VAR_B)
    assert b.sharpe_ratio == pytest.approx(expected_sharpe_b)
    assert b.variance_contribution == pytest.approx(0.4 * 0.000148 / PORT_VAR_DAILY)

    assert a.variance_contribution + b.variance_contribution == pytest.approx(1.0)
