from __future__ import annotations

import functools
import itertools
import math
import operator
from dataclasses import dataclass


@dataclass
class ParsedReturns:
    dates: list[str]
    asset_names: list[str]
    matrix: list[list[float | None]]


@dataclass
class FilledReturns:
    dates: list[str]
    asset_names: list[str]
    matrix: list[list[float]]


@dataclass
class ValidationResult:
    ok: bool
    error: str | None


@dataclass
class AssetMetric:
    asset: str
    weight: float
    annualized_volatility: float
    sharpe_ratio: float
    variance_contribution: float


@dataclass
class DateRange:
    start: str | None
    end: str | None


@dataclass
class Metadata:
    generated_at: str
    csv_rows: int
    date_range: DateRange


@dataclass
class Parameters:
    risk_free_rate_annual: float
    trading_days_per_year: int


@dataclass
class Allocation:
    asset: str
    weight: float


@dataclass
class PortfolioMetrics:
    annualized_return: float
    portfolio_variance_annual: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float


@dataclass
class AnalysisResult:
    metadata: Metadata
    parameters: Parameters
    allocations: list[Allocation]
    metrics: PortfolioMetrics
    assets: list[AssetMetric]


def forward_fill(
    matrix: list[list[float | None]],
) -> list[list[float]]:
    # Replace None entries with the last observed value per column
    if not matrix:
        return []

    # Missing day-0 values are seeded with 0.0 so accumulate has a concrete starting row.
    seed = [0.0 if v is None else v for v in matrix[0]]

    def _fill_row(previous, current):
        return [prev if val is None else val for prev, val in zip(previous, current)]

    return list(itertools.accumulate(matrix[1:], _fill_row, initial=seed))


def validate_weights(
    weights: list[float],
    n_assets: int,
    asset_names: list[str] = [],
) -> ValidationResult:
    # Check that weights match asset count, >0, =1
    if len(weights) != n_assets:
        names_hint = f" ({', '.join(asset_names)})" if asset_names else ""
        return ValidationResult(
            ok=False,
            error=f"Expected {n_assets} weight(s){names_hint}; got {len(weights)}.",
        )
    if any(w < 0.0 for w in weights):
        return ValidationResult(
            ok=False, error="Negative weights not allowed (long-only)."
        )
    total = math.fsum(weights)  # fsum avoids float accumulation error
    if not math.isclose(
        total, 1.0, abs_tol=1e-6
    ):  # 1e-6 rounding budget for CLI floats
        return ValidationResult(
            ok=False, error=f"Weights must sum to 1.0 (got {total:.10f})."
        )
    return ValidationResult(ok=True, error=None)


def mean(xs: list[float]) -> float:
    if not xs:
        raise ValueError("Cannot compute mean of an empty sequence.")
    return functools.reduce(operator.add, xs, 0.0) / len(xs)


def sample_variance(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mu = mean(xs)
    sum_squares = math.fsum((x - mu) ** 2 for x in xs)
    # Bessel's correction since it is a sample
    return sum_squares / (len(xs) - 1)  


def std(xs: list[float]) -> float:
    return math.sqrt(sample_variance(xs))


def covariance(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys):
        raise ValueError("Covariance inputs must have equal length.")
    if len(xs) < 2:
        return 0.0
    mu_x = mean(xs)
    mu_y = mean(ys)
    cross_sum = math.fsum((x - mu_x) * (y - mu_y) for x, y in zip(xs, ys))
    return cross_sum / (len(xs) - 1)


def covariance_matrix(
    asset_series: list[list[float]],
) -> list[list[float]]:
    n = len(asset_series)
    return [
        [covariance(asset_series[i], asset_series[j]) for j in range(n)]
        for i in range(n)
    ]


def portfolio_daily_returns(
    filled_matrix: list[list[float]],
    weights: list[float],
) -> list[float]:
    return [math.fsum(r * w for r, w in zip(row, weights)) for row in filled_matrix]


def portfolio_variance_from_cov(
    weights: list[float],
    cov: list[list[float]],
) -> float:
    cov_times_w = [math.fsum(cij * wj for cij, wj in zip(row, weights)) for row in cov]
    return math.fsum(wi * ctw for wi, ctw in zip(weights, cov_times_w))


def sharpe_ratio(
    portfolio_returns: list[float],
    risk_free_rate_annual: float,
    trading_days: int,
) -> float:
    if not portfolio_returns:
        return 0.0

    risk_free_daily = risk_free_rate_annual / trading_days
    excess_returns = [ret - risk_free_daily for ret in portfolio_returns]
    # Volatility of total returns
    sigma = std(portfolio_returns)
    if math.isclose(sigma, 0.0):
        return 0.0
    return math.sqrt(trading_days) * mean(excess_returns) / sigma


def max_drawdown(portfolio_returns: list[float]) -> float:
    # Return the worst peak-to-trough decline as a non-positive fraction 
    if not portfolio_returns:
        return 0.0

    growth_factors = [1.0 + ret for ret in portfolio_returns]
    wealth_index = list(itertools.accumulate(growth_factors, operator.mul))
    high_water_marks = list(itertools.accumulate(wealth_index, max))
    drawdowns = [
        (wealth - hwm) / hwm for wealth, hwm in zip(wealth_index, high_water_marks)
    ]
    return functools.reduce(min, drawdowns, 0.0)


def per_asset_metrics(
    asset_names: list[str],
    asset_series: list[list[float]],
    weights: list[float],
    cov: list[list[float]],
    risk_free_rate_annual: float,
    trading_days: int,
) -> list[AssetMetric]:
    cov_times_w = [
        functools.reduce(operator.add, map(operator.mul, cov_row, weights), 0.0)
        for cov_row in cov
    ]
    portfolio_var = portfolio_variance_from_cov(weights, cov)

    volatilities = [
        math.sqrt(cov[i][i] * trading_days)
        for i in range(len(asset_names))
    ]
    sharpes = [
        sharpe_ratio(series, risk_free_rate_annual, trading_days)
        for series in asset_series
    ]
    # Marginal variance contribution
    contributions = [
        0.0 if math.isclose(portfolio_var, 0.0) else (w * ctw) / portfolio_var
        for w, ctw in zip(weights, cov_times_w)
    ]

    return [
        AssetMetric(
            asset=name,
            weight=w,
            annualized_volatility=vol,
            sharpe_ratio=sr,
            variance_contribution=vc,
        )
        for name, w, vol, sr, vc in zip(
            asset_names, weights, volatilities, sharpes, contributions
        )
    ]


def annualized_return(portfolio_returns: list[float], trading_days: int) -> float:
    if not portfolio_returns:
        return 0.0
    return mean(portfolio_returns) * trading_days
