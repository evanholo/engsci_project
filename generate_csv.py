import argparse
import csv
import random
from dataclasses import dataclass
from datetime import date, timedelta
from math import sqrt


@dataclass(frozen=True, slots=True)
class AssetParams:
    annual_return: float
    annual_volatility: float


ASSET_PARAMS: list[AssetParams] = [
    AssetParams(0.08, 0.18),  # asset1
    AssetParams(0.12, 0.25),  # asset2
    AssetParams(-0.02, 0.30),  # asset3
    AssetParams(0.05, 0.15),  # asset4
    AssetParams(0.15, 0.35),  # asset5
    AssetParams(0.03, 0.10),  # asset6
    AssetParams(0.10, 0.20),  # asset7
    AssetParams(0.07, 0.22),  # asset8
    AssetParams(-0.05, 0.28),  # asset9
    AssetParams(0.20, 0.40),  # asset10
]

TRADING_DAYS_PER_YEAR = 252
MISSING_RATE = 0.02
START_DATE = date(2024, 1, 2)
END_DATE = date(2025, 12, 31)


def daily_mu(annual_return: float) -> float:
    return annual_return / TRADING_DAYS_PER_YEAR


def daily_sigma(annual_vol: float) -> float:
    return annual_vol / sqrt(TRADING_DAYS_PER_YEAR)


def business_days(start: date, end: date) -> list[date]:
    total = (end - start).days + 1
    return [
        start + timedelta(days=i)
        for i in range(total)
        if (start + timedelta(days=i)).weekday()
        < 5  # weekends only... holidays not modeled
    ]


def draw_returns(
    rng: random.Random,
    n_days: int,
    params: list[AssetParams],
) -> list[list[float]]:
    asset_mus_sigmas = [
        (daily_mu(p.annual_return), daily_sigma(p.annual_volatility)) for p in params
    ]
    # Independent draws per asset
    return [[rng.gauss(mu, sig) for mu, sig in asset_mus_sigmas] for _ in range(n_days)]


def inject_missing(
    rng: random.Random,
    returns_matrix: list[list[float]],
    missing_rate: float,
) -> list[list[float | str]]:
    return [
        ["" if rng.random() < missing_rate else value for value in row]
        for row in returns_matrix
    ]


def drop_day0_missing_assets(
    header: list[str],
    matrix: list[list[float | str]],
) -> tuple[list[str], list[list[float | str]]]:
    if not matrix:
        return header, matrix

    first_row = matrix[0]
    keep_indices = [i for i, v in enumerate(first_row) if v != ""]

    new_header = [header[i] for i in keep_indices]
    new_matrix = [[row[i] for i in keep_indices] for row in matrix]
    return new_header, new_matrix


def format_value(v: float | str) -> str:
    if v == "":
        return ""
    return f"{v:.6f}"


def generate_returns_csv(output_path: str, seed: int = 42) -> None:
    rng = random.Random(seed)

    trading_days = business_days(START_DATE, END_DATE)
    n_days = len(trading_days)
    n_assets = len(ASSET_PARAMS)

    asset_cols: list[str] = [f"asset{i}_return" for i in range(1, n_assets + 1)]

    raw_returns = draw_returns(rng, n_days, ASSET_PARAMS)
    noisy_returns = inject_missing(rng, raw_returns, MISSING_RATE)
    header, final_matrix = drop_day0_missing_assets(asset_cols, noisy_returns)

    with open(output_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date"] + header)
        writer.writerows(
            [day.isoformat()] + [format_value(v) for v in row]
            for day, row in zip(trading_days, final_matrix)
        )

    kept = len(header)
    dropped = n_assets - kept
    print(
        f"Wrote {n_days} rows × {kept} asset columns to '{output_path}'"
        + (f"  ({dropped} asset(s) dropped: missing on day 0)" if dropped else "")
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic daily asset returns CSV for portfolio analysis."
    )
    parser.add_argument(
        "--output",
        "-o",
        default="returns.csv",
        metavar="FILE",
        help="Output CSV file path (default: returns.csv)",
    )
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=42,
        metavar="INT",
        help="Random seed for reproducibility (default: 42)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_returns_csv(output_path=args.output, seed=args.seed)
