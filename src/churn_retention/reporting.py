"""Pure writers for the approved aggregate metrics and analysis figures."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from churn_retention.workflow import FinalAnalysisResult

_IDENTIFIER_NAMES = frozenset(
    {
        "accountid",
        "customerid",
        "email",
        "phonenumber",
        "recordid",
        "rowid",
    }
)
_BLUE = "#0072B2"
_ORANGE = "#D55E00"
_GREEN = "#009E73"
_PURPLE = "#CC79A7"


def _normalized_name(value: object) -> str:
    return "".join(character for character in str(value).casefold() if character.isalnum())


def _assert_no_row_level_identifiers(frame: pd.DataFrame, *, label: str) -> None:
    unsafe_columns = [
        str(column)
        for column in frame.columns
        if _normalized_name(column) in _IDENTIFIER_NAMES
    ]
    index_names = [name for name in frame.index.names if name is not None]
    unsafe_index_names = [
        str(name) for name in index_names if _normalized_name(name) in _IDENTIFIER_NAMES
    ]
    unsafe_values: list[str] = []
    for metadata_column in ("feature", "group"):
        if metadata_column in frame.columns:
            unsafe_values.extend(
                str(value)
                for value in frame[metadata_column].dropna().unique()
                if _normalized_name(value) in _IDENTIFIER_NAMES
            )
    unsafe = [*unsafe_columns, *unsafe_index_names, *unsafe_values]
    if unsafe:
        raise ValueError(
            f"{label} contains a row-level identifier and cannot be written: {', '.join(unsafe)}"
        )


def _assert_no_json_identifiers(value: object, *, path: str = "holdout_metrics") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if _normalized_name(key) in _IDENTIFIER_NAMES:
                raise ValueError(f"{path} contains a row-level identifier key: {key}")
            _assert_no_json_identifiers(item, path=f"{path}.{key}")
        return
    if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        for position, item in enumerate(value):
            _assert_no_json_identifiers(item, path=f"{path}[{position}]")
        return
    if isinstance(value, str) and _normalized_name(value) in _IDENTIFIER_NAMES:
        raise ValueError(f"{path} contains a row-level identifier value: {value}")


def _result_frames(result: FinalAnalysisResult) -> tuple[tuple[str, pd.DataFrame], ...]:
    return (
        ("model comparison", result.locked.model_comparison),
        ("outreach scenarios", result.outreach_scenarios),
        ("value sensitivity", result.value_sensitivity),
        ("segment performance", result.segment_performance),
        ("representative errors", result.representative_errors),
        ("permutation importance", result.permutation_importance),
    )


def _json_compatible(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        return [_json_compatible(item) for item in value]
    if isinstance(value, np.generic):
        return _json_compatible(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_metric_artifacts(
    result: FinalAnalysisResult,
    metrics_dir: str | Path,
) -> None:
    """Write exactly the four approved aggregate metric artifacts."""
    for label, frame in _result_frames(result):
        _assert_no_row_level_identifiers(frame, label=label)
    _assert_no_json_identifiers(result.holdout_metrics)

    destination = Path(metrics_dir)
    destination.mkdir(parents=True, exist_ok=True)
    result.locked.model_comparison.to_csv(destination / "model_comparison.csv", index=False)
    with (destination / "holdout_metrics.json").open("w", encoding="utf-8") as output:
        json.dump(
            _json_compatible(result.holdout_metrics),
            output,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        output.write("\n")

    policy_rows = result.outreach_scenarios.copy()
    policy_rows.insert(0, "scenario_type", "policy_performance")
    sensitivity_rows = result.value_sensitivity.copy()
    sensitivity_rows.insert(0, "scenario_type", "value_sensitivity")
    pd.concat([policy_rows, sensitivity_rows], ignore_index=True, sort=False).to_csv(
        destination / "outreach_scenarios.csv",
        index=False,
    )
    result.segment_performance.to_csv(
        destination / "segment_performance.csv",
        index=False,
    )


def _save_figure(fig: plt.Figure, destination: Path) -> None:
    try:
        fig.savefig(destination, dpi=180, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)


def _note(fig: plt.Figure, text: str) -> None:
    fig.text(0.01, -0.01, text, ha="left", va="top", fontsize=8, color="#4D4D4D")


def write_figures(
    result: FinalAnalysisResult,
    *,
    development_frame: pd.DataFrame,
    development_target: pd.Series,
    figures_dir: str | Path,
) -> None:
    """Write the six approved accessible PNG figures and close every figure."""
    if not development_frame.index.equals(development_target.index):
        raise ValueError("development feature and target indices must match exactly.")
    _assert_no_row_level_identifiers(development_frame, label="development frame")
    for label, frame in _result_frames(result):
        _assert_no_row_level_identifiers(frame, label=label)

    destination = Path(figures_dir)
    destination.mkdir(parents=True, exist_ok=True)

    counts = development_target.value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bars = ax.bar(["Stayed", "Churned"], counts, color=[_BLUE, _ORANGE])
    ax.bar_label(bars, labels=[f"{count:,}" for count in counts], padding=3)
    ax.set(title="Development-set churn distribution", ylabel="Customers")
    ax.spines[["top", "right"]].set_visible(False)
    _note(fig, f"Source: development split only; denominator n={len(development_target):,}.")
    _save_figure(fig, destination / "development_churn_distribution.png")

    comparison = result.locked.model_comparison.sort_values(
        ["mean_test_average_precision", "model"],
        ascending=[True, True],
        kind="mergesort",
    )
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    colors = [
        _ORANGE if is_champion else _BLUE for is_champion in comparison["is_champion"]
    ]
    ax.barh(
        comparison["model"],
        comparison["mean_test_average_precision"],
        xerr=comparison["std_test_average_precision"],
        color=colors,
        alpha=0.9,
        capsize=3,
    )
    ax.set(
        title="Cross-validation average precision by candidate",
        xlabel="Mean development average precision (AP)",
    )
    ax.spines[["top", "right"]].set_visible(False)
    _note(
        fig,
        "Bars show shared-fold mean ± standard deviation; orange marks the locked champion.",
    )
    _save_figure(fig, destination / "cv_model_comparison.png")

    calibration = result.locked.development_metrics["calibration_curve"]
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#666666", label="Perfect calibration")
    for method, color, label in (
        ("uncalibrated", _BLUE, "Uncalibrated OOF"),
        ("sigmoid", _ORANGE, "Sigmoid OOF"),
    ):
        curve = calibration[method]
        ax.plot(
            curve["mean_predicted_probability"],
            curve["observed_churn_rate"],
            marker="o",
            color=color,
            label=label,
        )
    ax.set(
        title="Development-only probability calibration",
        xlabel="Mean predicted churn probability",
        ylabel="Observed churn rate",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    _note(fig, "Source: out-of-fold development probabilities; quantile bins.")
    _save_figure(fig, destination / "calibration_curve.png")

    precision_recall = result.holdout_metrics["precision_recall_curve"]
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.step(
        precision_recall["recall"],
        precision_recall["precision"],
        where="post",
        color=_GREEN,
        linewidth=2,
    )
    ax.set(
        title="Final holdout precision–recall curve",
        xlabel="Recall (churn capture)",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    ax.spines[["top", "right"]].set_visible(False)
    _note(
        fig,
        f"Source: one-time holdout evaluation; denominator n={result.holdout_metrics['n']:,}.",
    )
    _save_figure(fig, destination / "holdout_precision_recall_curve.png")

    outreach = result.outreach_scenarios
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    policy_labels = outreach["policy"].str.replace("_", " ").str.title()
    bars = ax.bar(policy_labels, outreach["lift"], color=[_BLUE, _ORANGE, _GREEN, _PURPLE])
    ax.bar_label(
        bars,
        labels=["undefined" if pd.isna(value) else f"{value:.2f}×" for value in outreach["lift"]],
        padding=3,
    )
    ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1)
    ax.set(title="Lift across locked outreach policies", ylabel="Lift over random selection")
    ax.tick_params(axis="x", rotation=15)
    ax.spines[["top", "right"]].set_visible(False)
    _note(fig, "Ranked capacities use ceil(n × capacity); threshold 0.50 is a comparison policy.")
    _save_figure(fig, destination / "outreach_capacity_lift.png")

    importance = result.permutation_importance.head(12).sort_values(
        ["importance_mean", "feature"],
        ascending=[True, True],
        kind="mergesort",
    )
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    ax.barh(
        importance["feature"],
        importance["importance_mean"],
        xerr=importance["importance_std"],
        color=_BLUE,
        alpha=0.9,
        capsize=3,
    )
    ax.axvline(0.0, color="#666666", linewidth=1)
    ax.set(
        title="Holdout permutation importance",
        xlabel="Mean decrease in average precision (AP) after permutation",
    )
    ax.spines[["top", "right"]].set_visible(False)
    _note(fig, "Model-agnostic association, not causal evidence; 10 seeded permutations.")
    _save_figure(fig, destination / "permutation_importance.png")
