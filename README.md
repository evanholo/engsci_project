# Portfolio Risk Analysis Tool

## Assignment Scope
Build a command-line tool in Python that analyzes a small portfolio of assets for basic risk metrics. 
Provide a sample CSV file with historical daily returns for 5-10 fictional assets over
1-2 years (e.g., columns: date, asset1_return, asset2_return, etc.). 

The tool should:

Read the CSV input.
Compute metrics like portfolio variance, Sharpe ratio, and maximum drawdown using functional 
transformations (e.g., via immutable data structures, pure functions for calculations, and higher-order
 functions like map/reduce for aggregations).
Allow user input for asset weights (e.g., via command-line args) and output results in JSON format.


To demonstrate FP: Emphasize immutability (no side effects in core functions), 
composability (chain functions like data loading -> normalization -> metric computation), and avoidance of
loops in favor of recursion or comprehensions.


To demonstrate TDD: Include a unit test suite (using pytest or similar).
Be sure to make it comprehensive, covering edge cases like invalid weights summing >1, zero returns, or missing data.

## Assumptions

| Assumption | Value / Policy |
|---|---|
| Risk-free rate | SOFR (~3.67% annualized); overridable with `--risk-free-rate` |
| Annualization factor | 252 trading days (default); overridable with `--trading-days` |
| Input data | All CSV input is assumed to be produced by `generate_csv.py` and no external data sources are supported.  |
| Day-0 missing | Any asset with no return on the very first trading day is dropped by `generate_csv.py` before analysis |
| Missing data | Forward-fill (LOCF): a missing cell inherits the last known value for that asset |
| Weights | Long-only (non-negative); must sum to 1.0 within 1e-6 tolerance |
| Variance | Sample covariance matrix, Bessel-corrected (divides by n-1) |
| Dependencies | Core logic uses only the Python standard library; `pytest` and `hypothesis` are test-only |
| Output | Nested JSON to stdout, or to a file via `--output` |

## Project Structure

| File | Role |
|---|---|
| `risk_metrics.py` | Pure functional core: all metric calculations, data structures, validation |
| `analyze.py` | CLI entry point: argument parsing, CSV I/O, pipeline orchestration |
| `generate_csv.py` | Synthetic data generator with configurable seed |
| `tests/` | Unit, integration, and property-based tests |


## Design Decisions

- **Immutability by convention**: Typed `@dataclass` records and `list` sequences are used throughout (lists chosen for type-hint readability over `tuple`). Each pipeline stage (`parse_returns` -> `forward_fill` -> `validate_weights` -> `compute_metrics`) returns a new data structure rather than mutating the previous one. The tradeoff is extra allocations per stage, which is fine at portfolio scale but would matter for very large datasets.

- **No imperative loops**: All iteration uses `map`, `functools.reduce`, `itertools.accumulate`, list comprehensions, generator expressions, and `zip`. There are no `for` loops that mutate external state. The tradeoff is that functional pipelines are harder to debug step-by-step compared to a plain loop.

- **Generator expressions over list comprehensions for intermediate sums**: Wherever a sequence is immediately consumed by `math.fsum()` or `zip()`, a generator expression is used (e.g., `math.fsum(r * w for r, w in zip(row, weights))`). The tradeoff is that generators are single-pass and can't be reused or indexed, so when a sequence needs to be iterated more than once (e.g., `wealth_index` in `max_drawdown`) it gets explicitly materialized into a `list`.

- **`math.fsum` for floating-point summation**: All weighted sums, cross-products, and squared-deviation sums use `math.fsum` instead of the built-in `sum`. `fsum` uses an extended-precision accumulator internally, which avoids the rounding error that builds up when summing many small floats (e.g., weight vectors that should add to exactly 1.0). The tradeoff is a small constant overhead per call; for the sizes here it doesn't matter, but in tight inner loops over millions of values `sum` or `numpy.dot` would be faster.

- **`math.isclose` for floating-point equality**: Comparisons against 0.0 (e.g., checking zero volatility in `sharpe_ratio`) and the weight-sum tolerance check use `math.isclose` with an explicit `abs_tol` instead of `==`. Direct float equality is unreliable due to rounding, and `isclose` makes the tolerance budget explicit. The tradeoff is that you have to think carefully about whether `abs_tol` or `rel_tol` is the right choice; picking wrong can silently accept bad inputs or reject valid ones.

## Setup

Requires Python 3.11+. No third-party dependencies for the core tool. Test dependencies:

```bash
pip install pytest hypothesis
```

## Usage

`analyze.py` reads a returns CSV, computes portfolio risk metrics, and outputs structured JSON.

```bash
# Equal-weight 9 assets (the default CSV has 9 columns after day-0 filtering)
python analyze.py -i returns.csv -w 0.111 0.111 0.111 0.111 0.111 0.111 0.111 0.111 0.112

# Concentrated bet on asset1 and asset2
python analyze.py -i returns.csv -w 0.5 0.5 0.0 0.0 0.0 0.0 0.0 0.0 0.0

# Read CSV from stdin (pipes-and-filters)
cat returns.csv | python analyze.py -w 0.111 0.111 0.111 0.111 0.111 0.111 0.111 0.111 0.112

# Write JSON to a file instead of stdout
python analyze.py -i returns.csv -w 0.2 0.2 0.1 0.1 0.1 0.1 0.1 0.05 0.05 -o results.json

# Override risk-free rate and trading days
python analyze.py -i returns.csv -w 0.125 0.125 0.125 0.125 0.125 0.125 0.125 0.0 0.125 \
    --risk-free-rate 0.05 --trading-days 365
```

### Flags

| Flag | Default | Description |
|---|---|---|
| `-i`, `--input` | stdin | Path to the input CSV file |
| `-w`, `--weights` | *(required)* | Space-separated asset weights (must sum to 1.0, long-only) |
| `-r`, `--risk-free-rate` | `0.0367` | Annualized risk-free rate for Sharpe ratio |
| `-t`, `--trading-days` | `252` | Annualization factor (252 for equities, 365 for crypto/FX) |
| `-o`, `--output` | stdout | Optional JSON output file path |

## Output Schema

The JSON output has the following shape:

```json
{
  "metadata": {
    "generated_at": "<ISO 8601 timestamp>",
    "csv_rows": 523,
    "date_range": {
      "start": "YYYY-MM-DD",
      "end": "YYYY-MM-DD"
    }
  },
  "parameters": {
    "risk_free_rate_annual": 0.0367,
    "trading_days_per_year": 252
  },
  "allocations": [
    { "asset": "asset1", "weight": 0.111 },
    "..."
  ],
  "metrics": {
    "annualized_return": "<float>",
    "portfolio_variance_annual": "<float>",
    "annualized_volatility": "<float>",
    "sharpe_ratio": "<float>",
    "max_drawdown": "<float>"
  },
  "assets": [
    {
      "asset": "asset1",
      "weight": 0.111,
      "annualized_volatility": "<float>",
      "sharpe_ratio": "<float>",
      "variance_contribution": "<float>"
    },
    "..."
  ]
}
```

## Testing

Run the full suite:

```bash
pytest tests/
```

The test suite covers:

- **Unit tests** with `@pytest.mark.parametrize` for every metric function (`mean`, `sample_variance`, `covariance`, `sharpe_ratio`, `max_drawdown`, `annualized_return`, `forward_fill`, `validate_weights`, `per_asset_metrics`)
- **Property-based tests** via Hypothesis: portfolio variance is always non-negative, covariance is symmetric, max drawdown is bounded in [-1, 0]
- **Integration tests** covering CLI argument parsing, pipeline validation errors, end-to-end pipeline execution, and JSON output structure

## Generate Sample Data

`generate_csv.py` produces a CSV of synthetic daily asset returns for use as input to the analysis tool.

```bash
python generate_csv.py                        # writes returns.csv with seed=42
python generate_csv.py --output my_data.csv   # custom output path
python generate_csv.py --seed 99              # different reproducible dataset
```

The default `returns.csv` (seed 42) contains 523 trading days (2024-01-02 through 2025-12-31) across 9 asset columns. 10 assets are generated, but `asset9_return` is dropped because it has a missing value on the first trading day. Approximately 2% of return cells are intentionally left blank to exercise the forward-fill logic.
