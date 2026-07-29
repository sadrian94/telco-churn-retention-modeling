"""Locked development and one-time holdout workflow for churn analysis."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance as sklearn_permutation_importance
from sklearn.metrics import precision_recall_curve

from churn_retention.data import load_telco_data, split_development_holdout
from churn_retention.decision import build_value_sensitivity, evaluate_outreach_policies
from churn_retention.evaluation import (
    assess_calibration_oof,
    benchmark_predict_proba,
    classification_metrics,
    fit_locked_estimator,
    representative_errors,
    segment_performance,
)
from churn_retention.modeling import make_cv, search_candidates, select_champion
from churn_retention.preprocessing import infer_feature_schema

_SEGMENT_GROUPS = (
    "Contract",
    "tenure_band",
    "InternetService",
    "gender",
    "SeniorCitizen",
)


@dataclass(frozen=True)
class AnalysisConfig:
    """Reproducible split, validation, and decision-policy settings."""

    random_state: int = 42
    test_size: float = 0.20
    n_splits: int = 5
    capacities: tuple[float, ...] = (0.10, 0.20, 0.30)
    threshold: float = 0.50


@dataclass(frozen=True)
class LockedDevelopmentResult:
    """Champion, calibration, and reporting choices frozen before holdout access."""

    champion_name: str
    champion_template: BaseEstimator
    calibration_method: Literal["uncalibrated", "sigmoid"]
    model_comparison: pd.DataFrame
    development_metrics: Mapping[str, object]
    outreach_policy_definition: Mapping[str, object]


@dataclass(frozen=True)
class FinalAnalysisResult:
    """Final holdout evidence and non-identifying interpretation tables."""

    locked: LockedDevelopmentResult
    holdout_metrics: Mapping[str, object]
    outreach_scenarios: pd.DataFrame
    value_sensitivity: pd.DataFrame
    segment_performance: pd.DataFrame
    representative_errors: pd.DataFrame
    permutation_importance: pd.DataFrame


def _validate_aligned_inputs(frame: pd.DataFrame, target: pd.Series, *, stage: str) -> None:
    if not frame.index.equals(target.index):
        raise ValueError(f"{stage} feature and target indices must match exactly.")
    if frame.empty:
        raise ValueError(f"{stage} data must contain at least one row.")
    if target.isna().any() or not set(target.unique()) <= {0, 1}:
        raise ValueError(f"{stage} target must contain only non-missing binary values 0 and 1.")


def _curve_summary(y_true: pd.Series, probability: pd.Series) -> dict[str, list[float]]:
    observed, predicted = calibration_curve(
        y_true,
        probability,
        n_bins=min(10, len(y_true)),
        strategy="quantile",
    )
    return {
        "mean_predicted_probability": predicted.astype(float).tolist(),
        "observed_churn_rate": observed.astype(float).tolist(),
    }


def develop_model(
    X_development: pd.DataFrame,
    y_development: pd.Series,
    *,
    config: AnalysisConfig,
) -> LockedDevelopmentResult:
    """Search, compare, calibrate, and lock choices using development data only."""
    _validate_aligned_inputs(X_development, y_development, stage="development")
    schema = infer_feature_schema(X_development)
    cv = make_cv(n_splits=config.n_splits, random_state=config.random_state)
    outcome = search_candidates(
        X_development,
        y_development,
        schema,
        cv=cv,
        random_state=config.random_state,
    )

    champion_name = select_champion(outcome.summary, n_splits=config.n_splits)
    champion_template = outcome.best_estimators[champion_name]
    benchmark = benchmark_predict_proba(
        outcome.best_estimators,
        X_development,
        benchmark_rows=min(1_000, len(X_development)),
    )
    model_comparison = outcome.summary.merge(
        benchmark,
        on="model",
        how="left",
        validate="one_to_one",
    )
    model_comparison["is_champion"] = model_comparison["model"].eq(champion_name)
    model_comparison["selection_basis"] = (
        "development average precision (AP) one-standard-error rule; benchmark non-decisive"
    )

    calibration = assess_calibration_oof(
        champion_template,
        X_development,
        y_development,
        cv=cv,
    )
    selected_probability = (
        calibration.sigmoid_oof_probability
        if calibration.method == "sigmoid"
        else calibration.uncalibrated_oof_probability
    )
    development_metrics = MappingProxyType(
        {
            "selected_oof_metrics": MappingProxyType(
                classification_metrics(
                    y_development,
                    selected_probability,
                    threshold=config.threshold,
                )
            ),
            "calibration_method": calibration.method,
            "uncalibrated_brier": calibration.uncalibrated_brier,
            "sigmoid_brier": calibration.sigmoid_brier,
            "development_fit_settings": MappingProxyType(
                {
                    "random_state": config.random_state,
                    "n_splits": config.n_splits,
                }
            ),
            "calibration_curve": MappingProxyType(
                {
                    "uncalibrated": MappingProxyType(
                        _curve_summary(
                            y_development,
                            calibration.uncalibrated_oof_probability,
                        )
                    ),
                    "sigmoid": MappingProxyType(
                        _curve_summary(
                            y_development,
                            calibration.sigmoid_oof_probability,
                        )
                    ),
                }
            ),
        }
    )
    policy_definition = MappingProxyType(
        {
            "capacities": tuple(config.capacities),
            "threshold": float(config.threshold),
        }
    )
    return LockedDevelopmentResult(
        champion_name=champion_name,
        champion_template=champion_template,
        calibration_method=calibration.method,
        model_comparison=model_comparison,
        development_metrics=development_metrics,
        outreach_policy_definition=policy_definition,
    )


def _validate_locked_policy(locked: LockedDevelopmentResult, config: AnalysisConfig) -> None:
    locked_capacities = tuple(locked.outreach_policy_definition["capacities"])
    locked_threshold = float(locked.outreach_policy_definition["threshold"])
    if tuple(config.capacities) != locked_capacities or config.threshold != locked_threshold:
        raise ValueError("Holdout config cannot alter the locked outreach policy.")
    fit_settings = locked.development_metrics["development_fit_settings"]
    if (
        config.random_state != fit_settings["random_state"]
        or config.n_splits != fit_settings["n_splits"]
    ):
        raise ValueError("Holdout config cannot alter the locked development fit settings.")


def _holdout_permutation_importance(
    estimator: BaseEstimator,
    X_holdout: pd.DataFrame,
    y_holdout: pd.Series,
    *,
    random_state: int,
) -> pd.DataFrame:
    importance = sklearn_permutation_importance(
        estimator,
        X_holdout,
        y_holdout,
        scoring="average_precision",
        n_repeats=10,
        random_state=random_state,
        n_jobs=1,
    )
    result = pd.DataFrame(
        {
            "feature": X_holdout.columns.astype(str),
            "importance_mean": importance.importances_mean.astype(float),
            "importance_std": importance.importances_std.astype(float),
        }
    )
    return result.sort_values(
        ["importance_mean", "feature"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)


def evaluate_locked_holdout(
    locked: LockedDevelopmentResult,
    X_development: pd.DataFrame,
    y_development: pd.Series,
    X_holdout: pd.DataFrame,
    y_holdout: pd.Series,
    *,
    source_holdout: pd.DataFrame,
    config: AnalysisConfig,
) -> FinalAnalysisResult:
    """Fit the locked choice once and produce final holdout evidence without tuning."""
    _validate_aligned_inputs(X_development, y_development, stage="development")
    _validate_aligned_inputs(X_holdout, y_holdout, stage="holdout")
    if not source_holdout.index.equals(y_holdout.index):
        raise ValueError("source_holdout and holdout target indices must match exactly.")
    _validate_locked_policy(locked, config)

    cv = make_cv(n_splits=config.n_splits, random_state=config.random_state)
    fitted_estimator = fit_locked_estimator(
        locked.champion_template,
        locked.calibration_method,
        X_development,
        y_development,
        cv=cv,
    )
    probability_matrix = fitted_estimator.predict_proba(X_holdout)
    if probability_matrix.ndim != 2 or probability_matrix.shape[1] != 2:
        raise ValueError("Locked estimator must return two-class probabilities.")
    holdout_probability = pd.Series(
        probability_matrix[:, 1],
        index=X_holdout.index,
        name="holdout_churn_probability",
        dtype=float,
    )

    locked_capacities = tuple(locked.outreach_policy_definition["capacities"])
    locked_threshold = float(locked.outreach_policy_definition["threshold"])
    outreach = evaluate_outreach_policies(
        y_holdout,
        holdout_probability,
        capacities=locked_capacities,
        threshold=locked_threshold,
    )
    sensitivity = build_value_sensitivity(outreach)
    metrics = classification_metrics(
        y_holdout,
        holdout_probability,
        threshold=locked_threshold,
    )
    precision, recall, thresholds = precision_recall_curve(
        y_holdout,
        holdout_probability,
        pos_label=1,
    )
    holdout_metrics = MappingProxyType(
        {
            **metrics,
            "champion_name": locked.champion_name,
            "calibration_method": locked.calibration_method,
            "threshold": locked_threshold,
            "precision_recall_curve": MappingProxyType(
                {
                    "precision": precision.astype(float).tolist(),
                    "recall": recall.astype(float).tolist(),
                    "thresholds": thresholds.astype(float).tolist(),
                }
            ),
        }
    )

    segments = segment_performance(
        source_holdout,
        y_holdout,
        holdout_probability,
        group_columns=_SEGMENT_GROUPS,
        threshold=locked_threshold,
    )
    errors = representative_errors(
        source_holdout,
        y_holdout,
        holdout_probability,
        threshold=locked_threshold,
    )
    importance = _holdout_permutation_importance(
        fitted_estimator,
        X_holdout,
        y_holdout,
        random_state=config.random_state,
    )
    return FinalAnalysisResult(
        locked=locked,
        holdout_metrics=holdout_metrics,
        outreach_scenarios=outreach,
        value_sensitivity=sensitivity,
        segment_performance=segments,
        representative_errors=errors,
        permutation_importance=importance,
    )


def run_analysis(
    data_path: str | Path,
    output_root: str | Path,
    *,
    config: AnalysisConfig = AnalysisConfig(),  # noqa: B008 - frozen public default contract
) -> FinalAnalysisResult:
    """Run the only full-data orchestration path and write approved report artifacts."""
    frame = load_telco_data(data_path)
    split = split_development_holdout(
        frame,
        test_size=config.test_size,
        random_state=config.random_state,
    )
    locked = develop_model(
        split.X_development,
        split.y_development,
        config=config,
    )
    result = evaluate_locked_holdout(
        locked,
        split.X_development,
        split.y_development,
        split.X_holdout,
        split.y_holdout,
        source_holdout=frame.loc[split.X_holdout.index],
        config=config,
    )

    from churn_retention.reporting import write_figures, write_metric_artifacts

    report_root = Path(output_root)
    write_metric_artifacts(result, report_root / "metrics")
    write_figures(
        result,
        development_frame=split.X_development,
        development_target=split.y_development,
        figures_dir=report_root / "figures",
    )
    return result
