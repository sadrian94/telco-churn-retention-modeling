from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from inspect import signature
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

import churn_retention.__main__ as command_line
import churn_retention.workflow as workflow
from churn_retention.__main__ import build_parser, main
from churn_retention.data import split_development_holdout
from churn_retention.modeling import SearchOutcome
from churn_retention.preprocessing import build_model_pipeline
from churn_retention.reporting import write_figures, write_metric_artifacts
from churn_retention.workflow import (
    AnalysisConfig,
    LockedDevelopmentResult,
    develop_model,
    evaluate_locked_holdout,
)

APPROVED_METRICS = {
    "model_comparison.csv",
    "holdout_metrics.json",
    "outreach_scenarios.csv",
    "segment_performance.csv",
}
APPROVED_FIGURES = {
    "development_churn_distribution.png",
    "cv_model_comparison.png",
    "calibration_curve.png",
    "holdout_precision_recall_curve.png",
    "outreach_capacity_lift.png",
    "permutation_importance.png",
}


def _install_lightweight_development_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replace expensive candidate search and wall-clock timing at their boundaries."""

    def lightweight_search(
        X: pd.DataFrame,
        y: pd.Series,
        schema: object,
        *,
        cv: object,
        random_state: int = 42,
    ) -> SearchOutcome:
        dummy = build_model_pipeline(
            DummyClassifier(strategy="prior"),
            schema,
            scale_numeric=False,
        ).fit(X, y)
        logistic = build_model_pipeline(
            LogisticRegression(
                max_iter=500,
                random_state=random_state,
                solver="liblinear",
            ),
            schema,
            scale_numeric=True,
        ).fit(X, y)
        summary = pd.DataFrame(
            [
                {
                    "model": "dummy",
                    "mean_test_average_precision": 0.30,
                    "std_test_average_precision": 0.01,
                    "mean_test_roc_auc": 0.50,
                    "std_test_roc_auc": 0.00,
                    "mean_test_precision": 0.00,
                    "std_test_precision": 0.00,
                    "mean_test_recall": 0.00,
                    "std_test_recall": 0.00,
                    "mean_test_f1": 0.00,
                    "std_test_f1": 0.00,
                    "mean_fit_time": 0.001,
                    "mean_score_time": 0.001,
                    "complexity_rank": 0,
                    "search_iterations": 1,
                },
                {
                    "model": "logistic_regression",
                    "mean_test_average_precision": 0.80,
                    "std_test_average_precision": 0.01,
                    "mean_test_roc_auc": 0.80,
                    "std_test_roc_auc": 0.01,
                    "mean_test_precision": 0.75,
                    "std_test_precision": 0.02,
                    "mean_test_recall": 0.70,
                    "std_test_recall": 0.02,
                    "mean_test_f1": 0.72,
                    "std_test_f1": 0.02,
                    "mean_fit_time": 0.002,
                    "mean_score_time": 0.001,
                    "complexity_rank": 1,
                    "search_iterations": 1,
                },
            ]
        )
        return SearchOutcome(
            searches={},
            summary=summary,
            best_estimators={"dummy": dummy, "logistic_regression": logistic},
        )

    def deterministic_benchmark(
        fitted_candidates: object,
        X: pd.DataFrame,
        *,
        benchmark_rows: int,
        repeats: int = 5,
    ) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "model": list(fitted_candidates),
                "local_predict_proba_ms_per_1000_rows": [1.0, 2.0],
                "benchmark_rows": [benchmark_rows, benchmark_rows],
                "benchmark_repeats": [repeats, repeats],
                "benchmark_label": ["local benchmark", "local benchmark"],
            }
        )

    monkeypatch.setattr(workflow, "search_candidates", lightweight_search)
    monkeypatch.setattr(workflow, "benchmark_predict_proba", deterministic_benchmark)


@pytest.fixture
def workflow_inputs(
    synthetic_telco_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame]:
    split = split_development_holdout(synthetic_telco_frame)
    source_holdout = synthetic_telco_frame.loc[split.X_holdout.index]
    return (
        split.X_development,
        split.y_development,
        split.X_holdout,
        split.y_holdout,
        source_holdout,
    )


def _run_lightweight_workflow(
    workflow_inputs: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame],
) -> tuple[LockedDevelopmentResult, workflow.FinalAnalysisResult]:
    X_development, y_development, X_holdout, y_holdout, source_holdout = workflow_inputs
    config = AnalysisConfig(n_splits=2)
    locked = develop_model(X_development, y_development, config=config)
    final = evaluate_locked_holdout(
        locked,
        X_development,
        y_development,
        X_holdout,
        y_holdout,
        source_holdout=source_holdout,
        config=config,
    )
    return locked, final


def test_development_boundary_has_no_holdout_argument_and_returns_frozen_lock(
    workflow_inputs: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catch holdout leakage, mutable policy choices, or loss of the local benchmark label."""
    _install_lightweight_development_dependencies(monkeypatch)
    X_development, y_development, *_ = workflow_inputs

    locked = develop_model(
        X_development,
        y_development,
        config=AnalysisConfig(n_splits=2),
    )

    assert list(signature(develop_model).parameters) == [
        "X_development",
        "y_development",
        "config",
    ]
    assert locked.champion_name == "logistic_regression"
    assert hasattr(locked.champion_template, "predict_proba")
    assert locked.calibration_method in {"uncalibrated", "sigmoid"}
    assert {"selected_oof_metrics", "calibration_curve"} <= set(
        locked.development_metrics
    )
    assert locked.outreach_policy_definition == {
        "capacities": (0.10, 0.20, 0.30),
        "threshold": 0.50,
    }
    assert locked.model_comparison["benchmark_label"].tolist() == [
        "local benchmark",
        "local benchmark",
    ]
    assert locked.model_comparison.loc[
        locked.model_comparison["is_champion"], "model"
    ].item() == "logistic_regression"
    with pytest.raises(FrozenInstanceError):
        locked.champion_name = "dummy"  # type: ignore[misc]
    with pytest.raises(TypeError):
        locked.outreach_policy_definition["threshold"] = 0.25  # type: ignore[index]


def test_holdout_stage_fits_locked_estimator_once_and_never_restarts_search(
    workflow_inputs: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catch tuning after lock, repeated final fits, or holdout-time policy changes."""
    _install_lightweight_development_dependencies(monkeypatch)
    X_development, y_development, X_holdout, y_holdout, source_holdout = workflow_inputs
    config = AnalysisConfig(n_splits=2)
    locked = develop_model(X_development, y_development, config=config)
    real_fit_locked = workflow.fit_locked_estimator
    fit_count = 0

    def counted_fit(*args: object, **kwargs: object) -> object:
        nonlocal fit_count
        fit_count += 1
        return real_fit_locked(*args, **kwargs)

    def forbidden_search(*args: object, **kwargs: object) -> object:
        raise AssertionError("candidate search must not run in the holdout stage")

    monkeypatch.setattr(workflow, "fit_locked_estimator", counted_fit)
    monkeypatch.setattr(workflow, "search_candidates", forbidden_search)

    result = evaluate_locked_holdout(
        locked,
        X_development,
        y_development,
        X_holdout,
        y_holdout,
        source_holdout=source_holdout,
        config=config,
    )

    assert fit_count == 1
    assert result.locked is locked
    assert result.outreach_scenarios["policy"].tolist() == [
        "top_10_percent",
        "top_20_percent",
        "top_30_percent",
        "threshold_0.50",
    ]
    assert len(result.value_sensitivity) == 4 * 3 * 3 * 3
    assert set(result.segment_performance["group"]) == {
        "Contract",
        "tenure_band",
        "InternetService",
        "gender",
        "SeniorCitizen",
    }
    assert "customerID" not in result.representative_errors.columns
    assert list(result.permutation_importance.columns) == [
        "feature",
        "importance_mean",
        "importance_std",
    ]


def test_holdout_stage_rejects_changed_development_fit_settings(
    workflow_inputs: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catch a changed calibration-fold or seed policy after development is locked."""
    _install_lightweight_development_dependencies(monkeypatch)
    X_development, y_development, X_holdout, y_holdout, source_holdout = workflow_inputs
    locked = develop_model(
        X_development,
        y_development,
        config=AnalysisConfig(n_splits=2, random_state=42),
    )

    with pytest.raises(ValueError, match="development fit settings"):
        evaluate_locked_holdout(
            locked,
            X_development,
            y_development,
            X_holdout,
            y_holdout,
            source_holdout=source_holdout,
            config=AnalysisConfig(n_splits=3, random_state=7),
        )


def test_holdout_case_review_uses_locked_nondefault_threshold(
    workflow_inputs: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catch workflow case-review labels diverging from the locked threshold policy."""
    _install_lightweight_development_dependencies(monkeypatch)
    X_development, y_development, X_holdout, y_holdout, source_holdout = workflow_inputs
    config = AnalysisConfig(n_splits=2, threshold=0.75)
    locked = develop_model(X_development, y_development, config=config)

    class FixedProbabilityEstimator:
        def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
            positive = np.full(len(features), 0.60)
            return np.column_stack([1.0 - positive, positive])

    monkeypatch.setattr(
        workflow,
        "fit_locked_estimator",
        lambda *args, **kwargs: FixedProbabilityEstimator(),
    )
    monkeypatch.setattr(
        workflow,
        "_holdout_permutation_importance",
        lambda *args, **kwargs: pd.DataFrame(
            columns=["feature", "importance_mean", "importance_std"]
        ),
    )

    result = evaluate_locked_holdout(
        locked,
        X_development,
        y_development,
        X_holdout,
        y_holdout,
        source_holdout=source_holdout,
        config=config,
    )

    assert set(result.representative_errors["error_type"]) == {"false_negative"}
    assert result.representative_errors["predicted_class"].eq(0).all()
    assert result.representative_errors["actual_class"].eq(1).all()


def test_seed_42_reproduces_every_result_table(
    workflow_inputs: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catch uncontrolled workflow randomness or unstable table ordering."""
    _install_lightweight_development_dependencies(monkeypatch)

    first_locked, first = _run_lightweight_workflow(workflow_inputs)
    second_locked, second = _run_lightweight_workflow(workflow_inputs)

    pd.testing.assert_frame_equal(first_locked.model_comparison, second_locked.model_comparison)
    pd.testing.assert_frame_equal(first.outreach_scenarios, second.outreach_scenarios)
    pd.testing.assert_frame_equal(first.value_sensitivity, second.value_sensitivity)
    pd.testing.assert_frame_equal(first.segment_performance, second.segment_performance)
    pd.testing.assert_frame_equal(first.representative_errors, second.representative_errors)
    pd.testing.assert_frame_equal(first.permutation_importance, second.permutation_importance)
    assert first.holdout_metrics == second.holdout_metrics


def test_metric_writer_emits_only_approved_files_and_combines_scenarios(
    workflow_inputs: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Catch an undocumented fifth metric artifact or loss of sensitivity provenance."""
    _install_lightweight_development_dependencies(monkeypatch)
    _, result = _run_lightweight_workflow(workflow_inputs)

    write_metric_artifacts(result, tmp_path)

    assert {path.name for path in tmp_path.iterdir()} == APPROVED_METRICS
    outreach = pd.read_csv(tmp_path / "outreach_scenarios.csv")
    assert set(outreach["scenario_type"]) == {"policy_performance", "value_sensitivity"}
    assert len(outreach.loc[outreach["scenario_type"] == "value_sensitivity"]) == 108


def test_artifact_writers_reject_identifier_bearing_frames(
    workflow_inputs: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Catch row-level customer identifiers leaking into metrics or figures."""
    _install_lightweight_development_dependencies(monkeypatch)
    _, result = _run_lightweight_workflow(workflow_inputs)
    X_development, y_development, *_ = workflow_inputs
    unsafe_segment = result.segment_performance.assign(customerID="CUST-0001")

    with pytest.raises(ValueError, match="row-level identifier"):
        write_metric_artifacts(replace(result, segment_performance=unsafe_segment), tmp_path)
    with pytest.raises(ValueError, match="row-level identifier"):
        write_figures(
            result,
            development_frame=X_development.assign(customerID="CUST-0001"),
            development_target=y_development,
            figures_dir=tmp_path,
        )


def test_metric_writer_rejects_identifiers_nested_in_holdout_metrics_json(
    workflow_inputs: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Catch identifier-like JSON keys or string values bypassing DataFrame privacy checks."""
    _install_lightweight_development_dependencies(monkeypatch)
    _, result = _run_lightweight_workflow(workflow_inputs)
    unsafe_mappings = (
        {"diagnostics": {"customerID": "redacted"}},
        {"diagnostics": {"source_field": ["rowID"]}},
    )

    for position, unsafe_metrics in enumerate(unsafe_mappings):
        destination = tmp_path / str(position)
        with pytest.raises(ValueError, match="row-level identifier"):
            write_metric_artifacts(
                replace(result, holdout_metrics=unsafe_metrics),
                destination,
            )
        assert not destination.exists()


def test_figure_writer_emits_exactly_six_stable_pngs(
    workflow_inputs: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Catch missing, renamed, low-signal, or undocumented figure outputs."""
    _install_lightweight_development_dependencies(monkeypatch)
    _, result = _run_lightweight_workflow(workflow_inputs)
    X_development, y_development, *_ = workflow_inputs

    write_figures(
        result,
        development_frame=X_development,
        development_target=y_development,
        figures_dir=tmp_path,
    )

    assert {path.name for path in tmp_path.iterdir()} == APPROVED_FIGURES
    assert all(path.stat().st_size > 1_000 for path in tmp_path.iterdir())


def test_command_parser_requires_documented_data_and_output_arguments() -> None:
    """Catch a CLI that silently guesses source or report paths."""
    parser = build_parser()

    arguments = parser.parse_args(["--data", "source.csv", "--output", "reports"])

    assert arguments.data == Path("source.csv")
    assert arguments.output == Path("reports")
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_command_returns_concise_nonzero_error_for_missing_data(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Catch missing-data tracebacks or a misleading success exit status."""
    missing = tmp_path / "missing.csv"

    exit_code = main(["--data", str(missing), "--output", str(tmp_path / "reports")])

    captured = capsys.readouterr()
    assert exit_code != 0
    assert "error:" in captured.err
    assert "does not exist" in captured.err
    assert "Traceback" not in captured.err


def test_command_does_not_swallow_unexpected_programming_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catch an overbroad exception handler that hides workflow defects."""

    def fail_unexpectedly(*args: object, **kwargs: object) -> object:
        raise RuntimeError("unexpected defect")

    monkeypatch.setattr(command_line, "run_analysis", fail_unexpectedly)

    with pytest.raises(RuntimeError, match="unexpected defect"):
        main(["--data", "source.csv", "--output", "reports"])
