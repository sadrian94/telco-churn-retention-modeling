"""Common cross-validation, candidate search, and champion selection policy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from inspect import signature
from math import sqrt

import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from churn_retention.preprocessing import FeatureSchema, build_model_pipeline

_SCORE_NAMES = ("average_precision", "roc_auc", "precision", "recall", "f1")
_SCORING = {
    "average_precision": "average_precision",
    "roc_auc": "roc_auc",
    "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
    "recall": make_scorer(recall_score, pos_label=1, zero_division=0),
    "f1": make_scorer(f1_score, pos_label=1, zero_division=0),
}


@dataclass(frozen=True)
class SearchSpec:
    """An estimator and its bounded, pipeline-qualified search policy."""

    name: str
    estimator: BaseEstimator
    parameter_distributions: Mapping[str, Sequence[object]]
    n_iter: int
    scale_numeric: bool
    complexity_rank: int


@dataclass
class SearchOutcome:
    """Fitted searches, their comparison rows, and tuned pipelines."""

    searches: dict[str, RandomizedSearchCV]
    summary: pd.DataFrame
    best_estimators: dict[str, BaseEstimator]


@dataclass(frozen=True)
class _LogisticSearchPolicy:
    """Version-specific logistic arguments that can be inspected without construction."""

    estimator_arguments: Mapping[str, object]
    parameter_distributions: Mapping[str, Sequence[object]]
    n_iter: int


def make_cv(*, n_splits: int = 5, random_state: int = 42) -> StratifiedKFold:
    """Return the shuffled stratified fold policy shared by all candidates."""
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )


def _supports_legacy_logistic_penalty_argument() -> bool:
    """Return whether LogisticRegression still accepts the legacy penalty argument."""
    return "penalty" in signature(LogisticRegression).parameters


def _uses_modern_logistic_penalty_api() -> bool:
    """Return whether l1_ratio alone controls LogisticRegression regularization."""
    penalty_parameter = signature(LogisticRegression).parameters.get("penalty")
    return penalty_parameter is None or penalty_parameter.default == "deprecated"


def _make_logistic_search_policy(
    *,
    random_state: int,
    modern_api: bool,
) -> _LogisticSearchPolicy:
    """Describe a version-compatible L1/L2 search without constructing an estimator."""
    estimator_arguments: dict[str, object] = {
        "max_iter": 2_000,
        "random_state": random_state,
    }
    if modern_api:
        solvers = ("liblinear", "saga")
        n_iter = 24
    else:
        estimator_arguments.update(penalty="elasticnet", solver="saga")
        solvers = ("saga",)
        n_iter = 16

    return _LogisticSearchPolicy(
        estimator_arguments=estimator_arguments,
        parameter_distributions={
            "model__class_weight": (None, "balanced"),
            "model__C": (0.01, 0.1, 1.0, 10.0),
            "model__l1_ratio": (0.0, 1.0),
            "model__solver": solvers,
        },
        n_iter=n_iter,
    )


def _make_logistic_search_spec(*, random_state: int, modern_api: bool) -> SearchSpec:
    """Build an L1/L2 logistic search compatible with the detected sklearn API."""
    policy = _make_logistic_search_policy(
        random_state=random_state,
        modern_api=modern_api,
    )
    return SearchSpec(
        name="logistic_regression",
        estimator=LogisticRegression(**policy.estimator_arguments),
        parameter_distributions=policy.parameter_distributions,
        n_iter=policy.n_iter,
        scale_numeric=True,
        complexity_rank=1,
    )


def make_candidate_specs(*, random_state: int = 42) -> dict[str, SearchSpec]:
    """Return the bounded individual candidate searches in increasing complexity."""
    return {
        "dummy": SearchSpec(
            name="dummy",
            estimator=DummyClassifier(strategy="prior"),
            parameter_distributions={},
            n_iter=1,
            scale_numeric=False,
            complexity_rank=0,
        ),
        "logistic_regression": _make_logistic_search_spec(
            random_state=random_state,
            modern_api=_uses_modern_logistic_penalty_api(),
        ),
        "random_forest": SearchSpec(
            name="random_forest",
            estimator=RandomForestClassifier(random_state=random_state, n_jobs=1),
            parameter_distributions={
                "model__class_weight": (None, "balanced", "balanced_subsample"),
                "model__n_estimators": (200, 400, 600),
                "model__max_depth": (None, 5, 10, 20),
                "model__min_samples_leaf": (1, 2, 5, 10),
                "model__max_features": ("sqrt", "log2", 0.5),
            },
            n_iter=24,
            scale_numeric=False,
            complexity_rank=2,
        ),
        "xgboost": SearchSpec(
            name="xgboost",
            estimator=XGBClassifier(
                random_state=random_state,
                n_jobs=1,
                tree_method="hist",
                eval_metric="logloss",
            ),
            parameter_distributions={
                "model__max_depth": (2, 3, 4, 6),
                "model__learning_rate": (0.01, 0.03, 0.1, 0.2),
                "model__n_estimators": (100, 200, 400, 600),
                "model__subsample": (0.7, 0.85, 1.0),
                "model__colsample_bytree": (0.7, 0.85, 1.0),
                "model__reg_alpha": (0.0, 0.1, 1.0),
                "model__reg_lambda": (0.5, 1.0, 5.0),
                "model__scale_pos_weight": (1.0, 2.0, 3.0),
            },
            n_iter=30,
            scale_numeric=False,
            complexity_rank=3,
        ),
    }


def search_candidates(
    X: pd.DataFrame,
    y: pd.Series,
    schema: FeatureSchema,
    *,
    cv: StratifiedKFold,
    random_state: int = 42,
) -> SearchOutcome:
    """Fit bounded searches using one materialized set of stratified fold indices."""
    common_splits = tuple(cv.split(X, y))
    searches: dict[str, RandomizedSearchCV] = {}
    best_estimators: dict[str, BaseEstimator] = {}
    summary_rows: list[dict[str, object]] = []

    for name, spec in make_candidate_specs(random_state=random_state).items():
        pipeline = build_model_pipeline(
            clone(spec.estimator),
            schema,
            scale_numeric=spec.scale_numeric,
        )
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=spec.parameter_distributions,
            n_iter=spec.n_iter,
            scoring=_SCORING,
            refit="average_precision",
            cv=common_splits,
            random_state=random_state,
            n_jobs=-1,
            error_score="raise",
            return_train_score=False,
        )
        search.fit(X, y)

        searches[name] = search
        best_estimators[name] = search.best_estimator_
        summary_rows.append(
            _comparison_row(search, name=name, complexity_rank=spec.complexity_rank)
        )

    voting_inputs = {
        name: best_estimators[name]
        for name in ("logistic_regression", "random_forest", "xgboost")
        if name in best_estimators
    }
    if len(voting_inputs) >= 2:
        voting_search = RandomizedSearchCV(
            estimator=build_soft_voting_candidate(voting_inputs),
            param_distributions={},
            n_iter=1,
            scoring=_SCORING,
            refit="average_precision",
            cv=common_splits,
            random_state=random_state,
            n_jobs=-1,
            error_score="raise",
            return_train_score=False,
        )
        voting_search.fit(X, y)
        searches["soft_voting"] = voting_search
        best_estimators["soft_voting"] = voting_search.best_estimator_
        summary_rows.append(
            _comparison_row(voting_search, name="soft_voting", complexity_rank=4)
        )

    return SearchOutcome(
        searches=searches,
        summary=pd.DataFrame(summary_rows),
        best_estimators=best_estimators,
    )


def _comparison_row(
    search: RandomizedSearchCV,
    *,
    name: str,
    complexity_rank: int,
) -> dict[str, object]:
    """Extract the selected configuration's common model-comparison fields."""
    best_index = search.best_index_
    row: dict[str, object] = {"model": name}
    for score_name in _SCORE_NAMES:
        row[f"mean_test_{score_name}"] = float(
            search.cv_results_[f"mean_test_{score_name}"][best_index]
        )
        row[f"std_test_{score_name}"] = float(
            search.cv_results_[f"std_test_{score_name}"][best_index]
        )
    row.update(
        {
            "mean_fit_time": float(search.cv_results_["mean_fit_time"][best_index]),
            "mean_score_time": float(search.cv_results_["mean_score_time"][best_index]),
            "complexity_rank": complexity_rank,
            "search_iterations": len(search.cv_results_["params"]),
        }
    )
    return row


def select_champion(summary: pd.DataFrame, *, n_splits: int) -> str:
    """Apply the one-standard-error rule, preferring stable simplicity."""
    if n_splits < 1:
        raise ValueError("n_splits must be at least 1.")
    if summary.empty:
        raise ValueError("summary must contain at least one candidate.")

    best_row = summary.sort_values(
        ["mean_test_average_precision", "model"],
        ascending=[False, True],
        kind="mergesort",
    ).iloc[0]
    minimum_eligible_mean = float(best_row["mean_test_average_precision"]) - (
        float(best_row["std_test_average_precision"]) / sqrt(n_splits)
    )
    eligible = summary.loc[summary["mean_test_average_precision"] >= minimum_eligible_mean]
    selected = eligible.sort_values(
        ["complexity_rank", "mean_test_average_precision", "model"],
        ascending=[True, False, True],
        kind="mergesort",
    ).iloc[0]
    return str(selected["model"])


def build_soft_voting_candidate(
    tuned_estimators: Mapping[str, BaseEstimator],
) -> BaseEstimator:
    """Build an unfitted soft voter from tuned nonbaseline probabilistic models."""
    candidate_order = ("logistic_regression", "random_forest", "xgboost")
    estimators = [
        (name, clone(tuned_estimators[name]))
        for name in candidate_order
        if name in tuned_estimators and hasattr(tuned_estimators[name], "predict_proba")
    ]
    if not estimators:
        raise ValueError("No tuned probabilistic candidates were supplied.")
    return VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1)
