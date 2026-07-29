from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from churn_retention.evaluation import (
    assess_calibration_oof,
    benchmark_predict_proba,
    choose_calibration_method,
    classification_metrics,
    fit_locked_estimator,
    representative_errors,
    segment_performance,
)


def test_benchmark_predict_proba_reports_local_normalized_candidate_timings() -> None:
    """Catch missing candidates, unstable output fields, or incorrect per-1,000-row math."""
    features = pd.DataFrame({"signal": [0.0, 1.0, 2.0, 3.0]})
    target = pd.Series([0, 1, 0, 1])
    candidates = {
        "first": DummyClassifier(strategy="prior").fit(features, target),
        "second": DummyClassifier(strategy="prior").fit(features, target),
    }
    clock_values = iter(
        [
            0.000,
            0.002,
            0.002,
            0.006,
            0.000,
            0.001,
            0.001,
            0.004,
        ]
    )

    result = benchmark_predict_proba(
        candidates,
        features,
        benchmark_rows=2,
        repeats=2,
        timer=lambda: next(clock_values),
    )

    assert list(result.columns) == [
        "model",
        "local_predict_proba_ms_per_1000_rows",
        "benchmark_rows",
        "benchmark_repeats",
        "benchmark_label",
    ]
    assert result["model"].tolist() == ["first", "second"]
    assert result["local_predict_proba_ms_per_1000_rows"].tolist() == pytest.approx(
        [1500.0, 1000.0]
    )
    assert result["benchmark_rows"].tolist() == [2, 2]
    assert result["benchmark_repeats"].tolist() == [2, 2]
    assert result["benchmark_label"].tolist() == ["local benchmark", "local benchmark"]


def test_classification_metrics_use_fixed_binary_probability_definitions() -> None:
    """Catch metric swaps, hard-label AUCs, or a positive class other than integer 1."""
    target = pd.Series([0, 0, 1, 1], index=[10, 20, 30, 40])
    probability = pd.Series([0.10, 0.40, 0.35, 0.80], index=target.index)

    metrics = classification_metrics(target, probability)

    assert metrics["n"] == 4
    assert metrics["positive_count"] == 2
    assert metrics["average_precision"] == pytest.approx(0.8333333333333333)
    assert "pr_auc" not in metrics
    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["brier"] == pytest.approx(0.158125)
    assert metrics["log_loss"] == pytest.approx(0.47228795380917615)
    assert metrics["false_positives"] == 0
    assert metrics["false_negatives"] == 1


def test_classification_metrics_threshold_is_inclusive_at_point_five() -> None:
    """Catch a strict greater-than threshold or inverted positive-class convention."""
    target = pd.Series([0, 1, 0, 1])
    probability = pd.Series([0.80, 0.50, 0.49, 0.10])

    metrics = classification_metrics(target, probability, threshold=0.50)

    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1


def test_classification_metrics_reject_misaligned_probability_index() -> None:
    """Catch silent positional pairing of targets and probabilities from different rows."""
    target = pd.Series([0, 1], index=[100, 200])
    probability = pd.Series([0.20, 0.80], index=[200, 100])

    with pytest.raises(ValueError, match="indices must match"):
        classification_metrics(target, probability)


def test_classification_metrics_return_unavailable_values_for_empty_slice() -> None:
    """Catch metric-library crashes or misleading zeros for a slice with no rows."""
    metrics = classification_metrics(
        pd.Series([], dtype="int64"),
        pd.Series([], dtype="float64"),
    )

    assert metrics == {
        "n": 0,
        "positive_count": 0,
        "average_precision": None,
        "roc_auc": None,
        "precision": None,
        "recall": None,
        "f1": None,
        "brier": None,
        "log_loss": None,
        "true_positives": 0,
        "false_positives": 0,
        "true_negatives": 0,
        "false_negatives": 0,
    }


def test_classification_metrics_mark_single_class_auc_as_unavailable() -> None:
    """Catch warnings or failures when a diagnostic slice contains no churners."""
    target = pd.Series([0, 0], index=[4, 9])
    probability = pd.Series([0.10, 0.20], index=target.index)

    metrics = classification_metrics(target, probability)

    assert metrics["average_precision"] is None
    assert metrics["roc_auc"] is None
    assert metrics["precision"] == pytest.approx(0.0)
    assert metrics["recall"] == pytest.approx(0.0)
    assert metrics["f1"] == pytest.approx(0.0)
    assert metrics["brier"] == pytest.approx(0.025)
    assert metrics["log_loss"] == pytest.approx(0.164252033486018)


def test_calibration_tie_keeps_uncalibrated() -> None:
    """Catch selection on unreported floating-point noise rather than four decimals."""
    assert (
        choose_calibration_method(
            uncalibrated_brier=0.150004,
            sigmoid_brier=0.150003,
            decimals=4,
        )
        == "uncalibrated"
    )


def test_lower_reported_sigmoid_brier_selects_sigmoid() -> None:
    """Catch a policy that can never select materially better sigmoid calibration."""
    assert (
        choose_calibration_method(
            uncalibrated_brier=0.151,
            sigmoid_brier=0.149,
            decimals=4,
        )
        == "sigmoid"
    )


def test_assess_calibration_returns_aligned_fold_safe_oof_probabilities() -> None:
    """Catch in-sample calibration assessment or loss of the development row index."""
    index = pd.Index(range(100, 124), name="row_id")
    features = pd.DataFrame(
        {
            "signal": np.linspace(-3.0, 3.0, len(index)),
            "noise": np.tile([0.0, 1.0, -1.0], 8),
        },
        index=index,
    )
    target = pd.Series(([0, 1] * 12), index=index, name="Churn")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    assessment = assess_calibration_oof(
        LogisticRegression(random_state=42),
        features,
        target,
        cv=cv,
    )

    assert assessment.uncalibrated_oof_probability.index.equals(index)
    assert assessment.sigmoid_oof_probability.index.equals(index)
    assert assessment.uncalibrated_oof_probability.name == "uncalibrated_oof_probability"
    assert assessment.sigmoid_oof_probability.name == "sigmoid_oof_probability"
    assert assessment.uncalibrated_oof_probability.between(0.0, 1.0).all()
    assert assessment.sigmoid_oof_probability.between(0.0, 1.0).all()
    assert assessment.uncalibrated_brier == pytest.approx(
        classification_metrics(target, assessment.uncalibrated_oof_probability)["brier"]
    )
    assert assessment.sigmoid_brier == pytest.approx(
        classification_metrics(target, assessment.sigmoid_oof_probability)["brier"]
    )
    assert assessment.method == choose_calibration_method(
        uncalibrated_brier=assessment.uncalibrated_brier,
        sigmoid_brier=assessment.sigmoid_brier,
    )


@pytest.mark.parametrize("method", ["uncalibrated", "sigmoid"])
def test_fit_locked_estimator_fits_requested_development_only_method(method: str) -> None:
    """Catch returning an unfitted template or silently changing the locked method."""
    features = pd.DataFrame({"signal": np.linspace(-2.0, 2.0, 24)})
    target = pd.Series(([0, 1] * 12), index=features.index)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    fitted = fit_locked_estimator(
        LogisticRegression(random_state=42),
        method,
        features,
        target,
        cv=cv,
    )

    assert isinstance(fitted, CalibratedClassifierCV) is (method == "sigmoid")
    probability = fitted.predict_proba(features)[:, 1]
    assert probability.shape == (24,)
    assert np.logical_and(probability >= 0.0, probability <= 1.0).all()


def test_segment_performance_reports_fixed_operational_and_responsibility_slices() -> None:
    """Catch target-derived tenure bins, omitted slice fields, or single-class AUC crashes."""
    index = pd.Index(range(8), name="row_id")
    frame = pd.DataFrame(
        {
            "Contract": ["Month", "Month", "Year", "Year"] * 2,
            "tenure": [0, 12, 13, 24, 25, 48, 49, 72],
            "InternetService": ["DSL", "Fiber"] * 4,
            "gender": ["Female", "Male"] * 4,
            "SeniorCitizen": [0, 1] * 4,
        },
        index=index,
    )
    target = pd.Series([0, 0, 1, 1, 0, 1, 0, 1], index=index)
    probability = pd.Series([0.1, 0.8, 0.7, 0.4, 0.6, 0.9, 0.2, 0.3], index=index)

    result = segment_performance(
        frame,
        target,
        probability,
        group_columns=(
            "Contract",
            "tenure_band",
            "InternetService",
            "gender",
            "SeniorCitizen",
        ),
    )

    assert list(result.columns) == [
        "group",
        "group_value",
        "n",
        "churn_count",
        "churn_rate",
        "mean_predicted_risk",
        "average_precision",
        "precision",
        "recall",
        "f1",
        "brier",
        "false_positives",
        "false_negatives",
    ]
    tenure_rows = result.loc[result["group"] == "tenure_band"]
    assert tenure_rows["group_value"].tolist() == ["0-12", "13-24", "25-48", "49-72"]
    assert tenure_rows["n"].tolist() == [2, 2, 2, 2]
    assert tenure_rows["average_precision"].isna().tolist() == [True, True, False, False]
    contract_month = result.loc[
        (result["group"] == "Contract") & (result["group_value"] == "Month")
    ].iloc[0]
    assert contract_month["n"] == 4
    assert contract_month["churn_count"] == 1
    assert contract_month["churn_rate"] == pytest.approx(0.25)
    assert contract_month["mean_predicted_risk"] == pytest.approx(0.6)
    assert contract_month["false_positives"] == 2
    assert contract_month["false_negatives"] == 0


def test_segment_performance_rejects_misaligned_frame_index() -> None:
    """Catch slice labels being joined to predictions from different customer rows."""
    frame = pd.DataFrame({"Contract": ["Month", "Year"]}, index=[1, 2])
    target = pd.Series([0, 1], index=[2, 1])
    probability = pd.Series([0.1, 0.9], index=[2, 1])

    with pytest.raises(ValueError, match="indices must match"):
        segment_performance(
            frame,
            target,
            probability,
            group_columns=("Contract",),
        )


def test_segment_performance_materializes_an_empty_fixed_tenure_band() -> None:
    """Catch an absent tenure band disappearing instead of reporting n=0 and unavailable metrics."""
    index = pd.Index([10, 20, 30])
    frame = pd.DataFrame({"tenure": [6, 18, 36]}, index=index)
    target = pd.Series([0, 1, 0], index=index)
    probability = pd.Series([0.2, 0.7, 0.4], index=index)

    result = segment_performance(
        frame,
        target,
        probability,
        group_columns=("tenure_band",),
    )

    assert result["group_value"].tolist() == ["0-12", "13-24", "25-48", "49-72"]
    assert result["n"].tolist() == [1, 1, 1, 0]
    empty_band = result.iloc[-1]
    assert empty_band["churn_count"] == 0
    assert empty_band[
        [
            "churn_rate",
            "mean_predicted_risk",
            "average_precision",
            "precision",
            "recall",
            "f1",
            "brier",
        ]
    ].isna().all()
    assert empty_band["false_positives"] == 0
    assert empty_band["false_negatives"] == 0


def test_representative_errors_are_large_non_identifying_examples() -> None:
    """Catch customer IDs, targets, weak errors, or incorrect error labels in case review."""
    index = pd.Index(["A", "B", "C", "D"], name="customerID")
    frame = pd.DataFrame(
        {
            "customerID": ["A", "B", "C", "D"],
            "Contract": ["Month", "Month", "Year", "Year"],
            "tenure": [1, 2, 50, 60],
            "Churn": ["No", "No", "Yes", "Yes"],
        },
        index=index,
    )
    target = pd.Series([0, 0, 1, 1], index=index)
    probability = pd.Series([0.90, 0.60, 0.10, 0.40], index=index)

    result = representative_errors(
        frame,
        target,
        probability,
        count_per_type=1,
    )

    assert result.index.tolist() == [0, 1]
    assert result.index.name is None
    assert list(result.columns) == [
        "Contract",
        "tenure",
        "actual_class",
        "predicted_probability",
        "predicted_class",
        "error_type",
    ]
    assert result["error_type"].tolist() == ["false_positive", "false_negative"]
    assert result["predicted_probability"].tolist() == pytest.approx([0.90, 0.10])
    assert result["Contract"].tolist() == ["Month", "Year"]
    assert result["actual_class"].tolist() == [0, 1]
    assert result["predicted_class"].tolist() == [1, 0]
    assert "customerID" not in result.columns
    assert "Churn" not in result.columns


def test_representative_errors_only_emit_approved_explanatory_fields() -> None:
    """Catch unknown account, contact, or free-text fields leaking into case-review output."""
    index = pd.Index([1, 2])
    frame = pd.DataFrame(
        {
            "account_id": ["acct-001", "acct-002"],
            "email": ["first@example.com", "second@example.com"],
            "internal_notes": ["asked for refund", "late payment"],
            "Contract": ["Month-to-month", "Two year"],
            "MonthlyCharges": [90.0, 30.0],
        },
        index=index,
    )
    target = pd.Series([0, 1], index=index)
    probability = pd.Series([0.9, 0.1], index=index)

    result = representative_errors(frame, target, probability, count_per_type=1)

    assert list(result.columns) == [
        "Contract",
        "MonthlyCharges",
        "actual_class",
        "predicted_probability",
        "predicted_class",
        "error_type",
    ]
    assert not {"account_id", "email", "internal_notes"} & set(result.columns)


def test_representative_errors_respect_nondefault_threshold() -> None:
    """Catch case-review labels silently reverting to the default 0.50 threshold."""
    index = pd.Index([10, 20])
    frame = pd.DataFrame({"tenure": [2, 8]}, index=index)
    target = pd.Series([0, 1], index=index)
    probability = pd.Series([0.60, 0.60], index=index)

    result = representative_errors(
        frame,
        target,
        probability,
        threshold=0.75,
    )

    assert result["actual_class"].tolist() == [1]
    assert result["predicted_class"].tolist() == [0]
    assert result["error_type"].tolist() == ["false_negative"]


def test_representative_errors_reject_misaligned_probability_index() -> None:
    """Catch positional case review that attributes an error to the wrong source row."""
    frame = pd.DataFrame({"Contract": ["Month", "Year"]}, index=[1, 2])
    target = pd.Series([0, 1], index=[1, 2])
    probability = pd.Series([0.8, 0.2], index=[2, 1])

    with pytest.raises(ValueError, match="indices must match"):
        representative_errors(frame, target, probability)
