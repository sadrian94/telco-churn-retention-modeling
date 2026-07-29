"""Development-only probability calibration, metrics, slices, and error review."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from statistics import median
from time import perf_counter
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

CalibrationMethod = Literal["uncalibrated", "sigmoid"]

_TENURE_BAND_LABELS = ("0-12", "13-24", "25-48", "49-72")
_SEGMENT_COLUMNS = (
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
)
_ERROR_COLUMNS = (
    "actual_class",
    "predicted_probability",
    "predicted_class",
    "error_type",
)
_BENCHMARK_COLUMNS = (
    "model",
    "local_predict_proba_ms_per_1000_rows",
    "benchmark_rows",
    "benchmark_repeats",
    "benchmark_label",
)
_APPROVED_ERROR_EXPLANATORY_COLUMNS = frozenset(
    {
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
    }
)


@dataclass(frozen=True)
class CalibrationAssessment:
    """Common-fold OOF comparison of raw and sigmoid-calibrated probabilities."""

    method: CalibrationMethod
    uncalibrated_brier: float
    sigmoid_brier: float
    uncalibrated_oof_probability: pd.Series
    sigmoid_oof_probability: pd.Series


def _validate_binary_target(y_true: pd.Series) -> None:
    observed = set(y_true.dropna().unique())
    if y_true.isna().any() or not observed <= {0, 1}:
        raise ValueError("y_true must contain only non-missing binary values 0 and 1.")


def _validate_probability(probability: pd.Series) -> None:
    numeric = pd.to_numeric(probability, errors="coerce")
    if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("probability must contain only finite numeric values.")
    if not numeric.between(0.0, 1.0).all():
        raise ValueError("probability values must be between 0 and 1.")


def _validate_series_alignment(y_true: pd.Series, probability: pd.Series) -> None:
    if not y_true.index.equals(probability.index):
        raise ValueError("y_true and probability indices must match exactly.")
    _validate_binary_target(y_true)
    _validate_probability(probability)


def _validate_frame_alignment(frame: pd.DataFrame, y_true: pd.Series) -> None:
    if not frame.index.equals(y_true.index):
        raise ValueError("frame and y_true indices must match exactly.")


def _validate_threshold(threshold: float) -> None:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")


def classification_metrics(
    y_true: pd.Series,
    probability: pd.Series,
    *,
    threshold: float = 0.50,
) -> dict[str, float | int | None]:
    """Compute binary probability and threshold metrics with class 1 as positive."""
    _validate_series_alignment(y_true, probability)
    _validate_threshold(threshold)

    if y_true.empty:
        return {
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

    predicted = (probability >= threshold).astype(int)
    true_negatives, false_positives, false_negatives, true_positives = confusion_matrix(
        y_true,
        predicted,
        labels=[0, 1],
    ).ravel()
    has_both_classes = y_true.nunique() == 2

    return {
        "n": int(len(y_true)),
        "positive_count": int(y_true.sum()),
        "average_precision": float(average_precision_score(y_true, probability))
        if has_both_classes
        else None,
        "roc_auc": float(roc_auc_score(y_true, probability)) if has_both_classes else None,
        "precision": float(precision_score(y_true, predicted, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, pos_label=1, zero_division=0)),
        "brier": float(brier_score_loss(y_true, probability, pos_label=1)),
        "log_loss": float(log_loss(y_true, probability, labels=[0, 1])),
        "true_positives": int(true_positives),
        "false_positives": int(false_positives),
        "true_negatives": int(true_negatives),
        "false_negatives": int(false_negatives),
    }


def choose_calibration_method(
    *,
    uncalibrated_brier: float,
    sigmoid_brier: float,
    decimals: int = 4,
) -> CalibrationMethod:
    """Select sigmoid only when its Brier score is lower at reported precision."""
    if decimals < 0:
        raise ValueError("decimals must be non-negative.")
    if not np.isfinite([uncalibrated_brier, sigmoid_brier]).all():
        raise ValueError("Brier scores must be finite.")

    if round(sigmoid_brier, decimals) < round(uncalibrated_brier, decimals):
        return "sigmoid"
    return "uncalibrated"


def _matching_inner_cv(cv: StratifiedKFold) -> StratifiedKFold:
    return StratifiedKFold(
        n_splits=cv.n_splits,
        shuffle=cv.shuffle,
        random_state=cv.random_state if cv.shuffle else None,
    )


def _sigmoid_estimator(
    estimator: BaseEstimator,
    *,
    cv: StratifiedKFold,
) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(
        estimator=clone(estimator),
        method="sigmoid",
        cv=_matching_inner_cv(cv),
        n_jobs=None,
    )


def _oof_positive_probability(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    splits: tuple[tuple[np.ndarray, np.ndarray], ...],
) -> pd.Series:
    probability_matrix = cross_val_predict(
        estimator,
        X,
        y,
        cv=splits,
        method="predict_proba",
        n_jobs=None,
    )
    if probability_matrix.ndim != 2 or probability_matrix.shape[1] != 2:
        raise ValueError("estimator must return two-class probabilities for labels 0 and 1.")
    return pd.Series(probability_matrix[:, 1], index=X.index, dtype=float)


def assess_calibration_oof(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    cv: StratifiedKFold,
) -> CalibrationAssessment:
    """Compare uncalibrated and nested sigmoid OOF probabilities on development rows."""
    _validate_frame_alignment(X, y)
    _validate_binary_target(y)
    splits = tuple((train.copy(), validation.copy()) for train, validation in cv.split(X, y))

    uncalibrated = _oof_positive_probability(clone(estimator), X, y, splits=splits)
    uncalibrated.name = "uncalibrated_oof_probability"
    sigmoid = _oof_positive_probability(
        _sigmoid_estimator(estimator, cv=cv),
        X,
        y,
        splits=splits,
    )
    sigmoid.name = "sigmoid_oof_probability"

    uncalibrated_brier = float(brier_score_loss(y, uncalibrated, pos_label=1))
    sigmoid_brier = float(brier_score_loss(y, sigmoid, pos_label=1))
    method = choose_calibration_method(
        uncalibrated_brier=uncalibrated_brier,
        sigmoid_brier=sigmoid_brier,
    )
    return CalibrationAssessment(
        method=method,
        uncalibrated_brier=uncalibrated_brier,
        sigmoid_brier=sigmoid_brier,
        uncalibrated_oof_probability=uncalibrated,
        sigmoid_oof_probability=sigmoid,
    )


def fit_locked_estimator(
    estimator: BaseEstimator,
    method: CalibrationMethod,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    cv: StratifiedKFold,
) -> BaseEstimator:
    """Fit the locked raw or sigmoid estimator on all supplied development rows."""
    _validate_frame_alignment(X, y)
    _validate_binary_target(y)
    if method == "uncalibrated":
        locked_estimator = clone(estimator)
    elif method == "sigmoid":
        locked_estimator = _sigmoid_estimator(estimator, cv=cv)
    else:
        raise ValueError("method must be 'uncalibrated' or 'sigmoid'.")
    return locked_estimator.fit(X, y)


def benchmark_predict_proba(
    fitted_candidates: Mapping[str, BaseEstimator],
    X: pd.DataFrame,
    *,
    benchmark_rows: int = 1_000,
    repeats: int = 5,
    timer: Callable[[], float] = perf_counter,
) -> pd.DataFrame:
    """Report local fixed-batch inference timing without affecting model selection."""
    if benchmark_rows < 1:
        raise ValueError("benchmark_rows must be at least 1.")
    if repeats < 1:
        raise ValueError("repeats must be at least 1.")
    if len(X) < benchmark_rows:
        raise ValueError("X must contain at least benchmark_rows rows.")

    benchmark_frame = X.iloc[:benchmark_rows]
    rows: list[dict[str, object]] = []
    for name, estimator in fitted_candidates.items():
        estimator.predict_proba(benchmark_frame)
        durations: list[float] = []
        for _ in range(repeats):
            started = timer()
            probability = estimator.predict_proba(benchmark_frame)
            elapsed = timer() - started
            if elapsed < 0:
                raise ValueError("timer must be monotonic.")
            if len(probability) != benchmark_rows:
                raise ValueError("predict_proba must return one row per benchmark input row.")
            durations.append(elapsed)

        milliseconds_per_1_000_rows = median(durations) * 1_000 * (
            1_000 / benchmark_rows
        )
        rows.append(
            {
                "model": name,
                "local_predict_proba_ms_per_1000_rows": milliseconds_per_1_000_rows,
                "benchmark_rows": benchmark_rows,
                "benchmark_repeats": repeats,
                "benchmark_label": "local benchmark",
            }
        )

    return pd.DataFrame(rows, columns=_BENCHMARK_COLUMNS)


def _frame_with_tenure_band(
    frame: pd.DataFrame,
    group_columns: Sequence[str],
) -> pd.DataFrame:
    working = frame.copy()
    if "tenure_band" in group_columns:
        if "tenure" not in working.columns:
            raise ValueError("tenure is required to derive tenure_band.")
        tenure = pd.to_numeric(working["tenure"], errors="coerce")
        working["tenure_band"] = pd.cut(
            tenure,
            bins=[0, 12, 24, 48, 72],
            labels=_TENURE_BAND_LABELS,
            include_lowest=True,
            right=True,
        )
    missing = [column for column in group_columns if column not in working.columns]
    if missing:
        raise ValueError(f"Missing group columns: {', '.join(missing)}")
    return working


def segment_performance(
    frame: pd.DataFrame,
    y_true: pd.Series,
    probability: pd.Series,
    *,
    group_columns: Sequence[str],
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Summarize probability and error metrics for fixed operational slices."""
    _validate_frame_alignment(frame, y_true)
    _validate_series_alignment(y_true, probability)
    _validate_threshold(threshold)
    working = _frame_with_tenure_band(frame, group_columns)
    rows: list[dict[str, object]] = []

    for column in group_columns:
        grouped = working.groupby(
            column,
            sort=False,
            observed=column != "tenure_band",
            dropna=False,
        )
        for group_value, group_frame in grouped:
            group_target = y_true.loc[group_frame.index]
            group_probability = probability.loc[group_frame.index]
            metrics = classification_metrics(
                group_target,
                group_probability,
                threshold=threshold,
            )
            rows.append(
                {
                    "group": column,
                    "group_value": "Missing" if pd.isna(group_value) else str(group_value),
                    "n": metrics["n"],
                    "churn_count": metrics["positive_count"],
                    "churn_rate": float(group_target.mean()),
                    "mean_predicted_risk": float(group_probability.mean()),
                    "average_precision": metrics["average_precision"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "brier": metrics["brier"],
                    "false_positives": metrics["false_positives"],
                    "false_negatives": metrics["false_negatives"],
                }
            )

    return pd.DataFrame(rows, columns=_SEGMENT_COLUMNS)


def representative_errors(
    frame: pd.DataFrame,
    y_true: pd.Series,
    probability: pd.Series,
    *,
    count_per_type: int = 5,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Return the largest false-positive and false-negative cases without identifiers."""
    _validate_frame_alignment(frame, y_true)
    _validate_series_alignment(y_true, probability)
    _validate_threshold(threshold)
    if count_per_type < 0:
        raise ValueError("count_per_type must be non-negative.")

    explanatory_columns = [
        column for column in frame.columns if column in _APPROVED_ERROR_EXPLANATORY_COLUMNS
    ]
    review = frame.loc[:, explanatory_columns].copy()
    review["actual_class"] = y_true
    review["predicted_probability"] = probability
    review["predicted_class"] = (probability >= threshold).astype(int)
    review["error_type"] = pd.Series(pd.NA, index=review.index, dtype="string")
    review.loc[
        (review["actual_class"] == 0) & (review["predicted_class"] == 1),
        "error_type",
    ] = "false_positive"
    review.loc[
        (review["actual_class"] == 1) & (review["predicted_class"] == 0),
        "error_type",
    ] = "false_negative"

    false_positives = review.loc[review["error_type"] == "false_positive"].sort_values(
        "predicted_probability",
        ascending=False,
        kind="mergesort",
    )
    false_negatives = review.loc[review["error_type"] == "false_negative"].sort_values(
        "predicted_probability",
        ascending=True,
        kind="mergesort",
    )
    selected = pd.concat(
        [false_positives.head(count_per_type), false_negatives.head(count_per_type)]
    )
    return selected.loc[:, [*explanatory_columns, *_ERROR_COLUMNS]].reset_index(drop=True)
