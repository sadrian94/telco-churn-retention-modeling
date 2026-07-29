"""Command-line entry point for the local churn-retention analysis."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from churn_retention.data import DatasetContractError
from churn_retention.workflow import run_analysis


def build_parser() -> argparse.ArgumentParser:
    """Build the documented local-analysis command parser."""
    parser = argparse.ArgumentParser(
        prog="churn-retention",
        description="Run the locked Telco churn-retention analysis and write reports.",
    )
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="Path to the local WA_Fn-UseC_-Telco-Customer-Churn.csv source file.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Directory in which metrics and figures will be written.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the analysis, returning a concise nonzero code for invalid source data."""
    arguments = build_parser().parse_args(argv)
    try:
        run_analysis(arguments.data, arguments.output)
    except DatasetContractError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
