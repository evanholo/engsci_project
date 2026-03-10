from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone

from risk_metrics import (
    Allocation,
    AnalysisResult,
    DateRange,
    FilledReturns,
    Metadata,
    Parameters,
    ParsedReturns,
    PortfolioMetrics,
    annualized_return,
    covariance_matrix,
    forward_fill,
    max_drawdown,
    per_asset_metrics,
    portfolio_daily_returns,
    portfolio_variance_from_cov,
    sharpe_ratio,
    validate_weights,
)

DEFAULT_RISK_FREE_RATE = 0.0367
DEFAULT_TRADING_DAYS = 252


def positive_int(value: str) -> int:
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError(f"must be positive (got {n})")
    return n


def parse_args(raw_args: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze a returns CSV and output portfolio risk metrics as JSON."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        "-i",
        default=None,
        required=False,
        metavar="FILE",
        help="Path to input CSV. Reads from stdin if omitted.",
    )
    parser.add_argument(
        "--weights",
        "-w",
        nargs="+",
        type=float,
        required=True,
        metavar="W",
        help="Asset weights, space-separated, long-only, and summing to 1.0.",
    )
    parser.add_argument(
        "--risk-free-rate",
        "-r",
        type=float,
        default=DEFAULT_RISK_FREE_RATE,
        metavar="RATE",
        help="Annualized risk-free rate used for Sharpe ratio.",
    )
    parser.add_argument(
        "--trading-days",
        "-t",
        type=positive_int,
        default=DEFAULT_TRADING_DAYS,
        metavar="N",
        help="Annualization factor (e.g., 252 equities, 365 always-open markets).",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        metavar="FILE",
        help="Optional JSON output file path. If omitted, prints to stdout.",
    )
    return parser.parse_args(raw_args)


def parse_cell(cell: str) -> float | None:
    stripped = cell.strip()
    return float(stripped) if stripped else None


def load_csv(input_path: str | None) -> list[dict[str, str]]:
    fh = open(input_path, newline="") if input_path is not None else sys.stdin
    try:
        reader = csv.DictReader(fh)
        rows = list(reader)
    finally:
        if input_path is not None:
            fh.close()

    if not rows:
        raise ValueError("CSV is empty.")

    return rows


def parse_returns(csv_data: list[dict[str, str]]) -> ParsedReturns:
    columns = list(csv_data[0].keys())

    if not columns or columns[0] != "date":
        raise ValueError("CSV must start with a 'date' column.")

    asset_names = columns[1:]
    if not asset_names:
        raise ValueError("CSV must include at least one asset return column.")

    dates = [row["date"] for row in csv_data]
    matrix = [[parse_cell(row[col]) for col in asset_names] for row in csv_data]
    return ParsedReturns(dates=dates, asset_names=asset_names, matrix=matrix)


def compute_metrics(
    filled: FilledReturns,
    weights: list[float],
    risk_free_rate_annual: float,
    trading_days: int,
) -> AnalysisResult:
    n_assets = len(filled.asset_names)
    # Transpose rows to columns so each sub-list is one asset's time series
    asset_series = (
        [list(col) for col in zip(*filled.matrix)]
        if filled.matrix
        else [[] for _ in range(n_assets)]
    )
    cov = covariance_matrix(asset_series)
    portfolio_returns = portfolio_daily_returns(filled.matrix, weights)
    variance_daily = portfolio_variance_from_cov(weights, cov)
    variance_annual = variance_daily * trading_days

    return AnalysisResult(
        metadata=Metadata(
            generated_at=datetime.now(timezone.utc).isoformat(),
            csv_rows=len(filled.dates),
            date_range=DateRange(
                start=filled.dates[0] if filled.dates else None,
                end=filled.dates[-1] if filled.dates else None,
            ),
        ),
        parameters=Parameters(
            risk_free_rate_annual=risk_free_rate_annual,
            trading_days_per_year=trading_days,
        ),
        allocations=[
            Allocation(asset=name, weight=w)
            for name, w in zip(filled.asset_names, weights)
        ],
        metrics=PortfolioMetrics(
            annualized_return=annualized_return(portfolio_returns, trading_days),
            portfolio_variance_annual=variance_annual,
            annualized_volatility=variance_annual**0.5,
            sharpe_ratio=sharpe_ratio(
                portfolio_returns, risk_free_rate_annual, trading_days
            ),
            max_drawdown=max_drawdown(portfolio_returns),
        ),
        assets=per_asset_metrics(
            asset_names=filled.asset_names,
            asset_series=asset_series,
            weights=weights,
            cov=cov,
            risk_free_rate_annual=risk_free_rate_annual,
            trading_days=trading_days,
        ),
    )


def run_pipeline(
    input_path: str | None,
    weights: list[float],
    risk_free_rate_annual: float,
    trading_days: int,
) -> AnalysisResult:
    # load csv -> parse -> forward-fill -> validate weights -> compute metrics.
    csv_data = load_csv(input_path)
    parsed = parse_returns(csv_data)
    filled = FilledReturns(
        dates=parsed.dates,
        asset_names=parsed.asset_names,
        matrix=forward_fill(parsed.matrix),
    )
    result = validate_weights(weights, len(filled.asset_names), filled.asset_names)
    if not result.ok:
        raise ValueError(result.error)
    return compute_metrics(filled, weights, risk_free_rate_annual, trading_days)


def main() -> int:
    args = parse_args(sys.argv[1:])

    try:
        result = run_pipeline(
            input_path=args.input,
            weights=args.weights,
            risk_free_rate_annual=args.risk_free_rate,
            trading_days=args.trading_days,
        )
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2  
    except OSError as error:
        print(f"Error reading/writing file: {error}", file=sys.stderr)
        return 2

    json_payload = json.dumps(asdict(result), indent=2)
    if args.output is None:
        print(json_payload)
    else:
        with open(args.output, "w", encoding="utf-8") as file_handle:
            file_handle.write(json_payload + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
