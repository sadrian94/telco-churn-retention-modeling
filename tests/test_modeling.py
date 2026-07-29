from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression

import churn_retention.modeling as modeling
from churn_retention.modeling import (
    SearchSpec,
    build_soft_voting_candidate,
    make_candidate_specs,
    make_cv,
    search_candidates,
    select_champion,
)
from churn_retention.preprocessing import infer_feature_schema


def test_make_cv_returns_five_reproducible_shuffled_stratified_folds() -> None:
    """Catch changes to the common fold count, shuffle policy, seed, or stratification."""
    features = pd.DataFrame({"value": range(20)})
    target = pd.Series(([0, 1] * 10), name="Churn")
    first_cv = make_cv()
    second_cv = make_cv()

    first_splits = list(first_cv.split(features, target))
    second_splits = list(second_cv.split(features, target))

    assert first_cv.n_splits == 5
    assert first_cv.shuffle is True
    assert first_cv.random_state == 42
    assert len(first_splits) == 5
    for (first_train, first_test), (second_train, second_test) in zip(
        first_splits, second_splits, strict=True
    ):
        np.testing.assert_array_equal(first_train, second_train)
        np.testing.assert_array_equal(first_test, second_test)
        assert target.iloc[first_test].value_counts().to_dict() == {0: 2, 1: 2}


def test_candidate_specs_cover_required_models_and_preprocessing_policy() -> None:
    """Catch missing candidates or scaling that is applied to scale-insensitive trees."""
    specs = make_candidate_specs()

    assert set(specs) == {"dummy", "logistic_regression", "random_forest", "xgboost"}
    assert isinstance(specs["dummy"].estimator, DummyClassifier)
    assert specs["dummy"].estimator.strategy == "prior"
    assert specs["dummy"].parameter_distributions == {}
    assert specs["logistic_regression"].scale_numeric is True
    assert specs["dummy"].scale_numeric is False
    assert specs["random_forest"].scale_numeric is False
    assert specs["xgboost"].scale_numeric is False


def test_candidate_search_spaces_are_bounded_and_xgboost_weights_are_fixed() -> None:
    """Catch unbounded searches or undocumented XGBoost class-weight candidates."""
    specs = make_candidate_specs()

    assert all(1 <= spec.n_iter <= 30 for spec in specs.values())
    assert specs["xgboost"].parameter_distributions["model__scale_pos_weight"] == (
        1.0,
        2.0,
        3.0,
    )
    assert set(specs["logistic_regression"].parameter_distributions) >= {
        "model__class_weight",
        "model__C",
        "model__l1_ratio",
        "model__solver",
    }
    assert set(specs["random_forest"].parameter_distributions) >= {
        "model__class_weight",
        "model__n_estimators",
        "model__max_depth",
        "model__min_samples_leaf",
        "model__max_features",
    }


def test_logistic_search_uses_forward_compatible_l1_l2_representation() -> None:
    """Catch reintroduction of sklearn's removed penalty search parameter."""
    parameters = make_candidate_specs()["logistic_regression"].parameter_distributions

    assert "model__penalty" not in parameters
    assert parameters["model__l1_ratio"] == (0.0, 1.0)
    assert "saga" in parameters["model__solver"]
    assert set(parameters["model__solver"]) <= {"liblinear", "saga"}
    assert {"model__class_weight", "model__C"} <= set(parameters)


def test_legacy_logistic_policy_uses_elasticnet_saga_for_l1_l2() -> None:
    """Catch l1_ratio being silently ignored by sklearn 1.5-1.7's L2 default."""
    policy = modeling._make_logistic_search_policy(random_state=42, modern_api=False)

    assert policy.estimator_arguments["penalty"] == "elasticnet"
    assert policy.estimator_arguments["solver"] == "saga"
    assert "model__penalty" not in policy.parameter_distributions
    assert policy.parameter_distributions["model__l1_ratio"] == (0.0, 1.0)
    assert policy.parameter_distributions["model__solver"] == ("saga",)
    assert policy.n_iter <= 30


def test_legacy_policy_is_inspectable_when_runtime_removed_penalty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catch policy tests constructing a removed legacy estimator argument."""

    class ModernOnlyLogisticRegression:
        def __init__(
            self,
            *,
            max_iter: int = 100,
            random_state: int | None = None,
            solver: str = "lbfgs",
            C: float = 1.0,
            l1_ratio: float = 0.0,
        ) -> None:
            pass

    monkeypatch.setattr(modeling, "LogisticRegression", ModernOnlyLogisticRegression)

    assert modeling._supports_legacy_logistic_penalty_argument() is False
    assert modeling._uses_modern_logistic_penalty_api() is True
    policy = modeling._make_logistic_search_policy(random_state=42, modern_api=False)
    assert policy.estimator_arguments["penalty"] == "elasticnet"
    assert policy.estimator_arguments["solver"] == "saga"


def test_modern_logistic_policy_omits_obsolete_penalty_argument() -> None:
    """Catch the legacy compatibility argument leaking into sklearn 1.8+ searches."""
    policy = modeling._make_logistic_search_policy(random_state=42, modern_api=True)

    assert "penalty" not in policy.estimator_arguments
    assert "model__penalty" not in policy.parameter_distributions
    assert policy.parameter_distributions["model__l1_ratio"] == (0.0, 1.0)
    assert policy.parameter_distributions["model__solver"] == ("liblinear", "saga")
    assert policy.n_iter <= 30

    if modeling._uses_modern_logistic_penalty_api():
        spec = modeling._make_logistic_search_spec(random_state=42, modern_api=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            estimator = clone(spec.estimator).set_params(
                C=0.5,
                l1_ratio=1.0,
                solver="saga",
            )
            estimator.fit([[-2.0], [-1.0], [1.0], [2.0]], [0, 0, 1, 1])


def test_legacy_logistic_policy_fits_distinct_valid_l1_and_l2_models() -> None:
    """Catch a legacy branch where both l1_ratio values still produce only L2 fits."""
    if not modeling._supports_legacy_logistic_penalty_argument():
        pytest.skip(
            "Installed LogisticRegression no longer accepts the legacy penalty argument."
        )

    features = np.array(
        [
            [-3.0, 0.0],
            [-2.0, 1.0],
            [-1.0, 0.0],
            [1.0, 0.0],
            [2.0, 1.0],
            [3.0, 0.0],
        ]
    )
    target = np.array([0, 0, 0, 1, 1, 1])
    spec = modeling._make_logistic_search_spec(random_state=42, modern_api=False)
    fitted = []

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="'penalty' was deprecated",
            category=FutureWarning,
        )
        for l1_ratio in (0.0, 1.0):
            estimator = clone(spec.estimator).set_params(C=0.5, l1_ratio=l1_ratio)
            fitted.append(estimator.fit(features, target))

    for estimator in fitted:
        probability = estimator.predict_proba(features)[:, 1]
        assert np.logical_and(probability >= 0.0, probability <= 1.0).all()
    assert not np.allclose(fitted[0].coef_, fitted[1].coef_)


def test_select_champion_prefers_simpler_model_within_one_standard_error() -> None:
    """Catch selection based solely on the numerically highest mean AP."""
    summary = pd.DataFrame(
        [
            {
                "model": "logistic_regression",
                "mean_test_average_precision": 0.620,
                "std_test_average_precision": 0.010,
                "complexity_rank": 1,
            },
            {
                "model": "xgboost",
                "mean_test_average_precision": 0.625,
                "std_test_average_precision": 0.015,
                "complexity_rank": 3,
            },
        ]
    )

    selected = select_champion(summary, n_splits=5)

    assert selected == "logistic_regression"


def test_select_champion_keeps_best_when_simpler_model_is_outside_standard_error() -> None:
    """Catch overuse of simplicity when the simpler model is materially worse on AP."""
    summary = pd.DataFrame(
        [
            {
                "model": "logistic_regression",
                "mean_test_average_precision": 0.610,
                "std_test_average_precision": 0.010,
                "complexity_rank": 1,
            },
            {
                "model": "xgboost",
                "mean_test_average_precision": 0.625,
                "std_test_average_precision": 0.015,
                "complexity_rank": 3,
            },
        ]
    )

    selected = select_champion(summary, n_splits=5)

    assert selected == "xgboost"


def test_select_champion_breaks_remaining_ties_by_mean_then_model_name() -> None:
    """Catch unstable champion selection among equally simple eligible candidates."""
    summary = pd.DataFrame(
        [
            {
                "model": "model_b",
                "mean_test_average_precision": 0.620,
                "std_test_average_precision": 0.020,
                "complexity_rank": 1,
            },
            {
                "model": "model_c",
                "mean_test_average_precision": 0.622,
                "std_test_average_precision": 0.020,
                "complexity_rank": 1,
            },
            {
                "model": "model_a",
                "mean_test_average_precision": 0.622,
                "std_test_average_precision": 0.020,
                "complexity_rank": 1,
            },
        ]
    )

    assert select_champion(summary, n_splits=5) == "model_a"


def test_build_soft_voting_candidate_uses_tuned_probabilistic_nonbaseline_models() -> None:
    """Catch inclusion of the prevalence baseline or hard voting in the ensemble."""
    tuned_estimators = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(),
        "random_forest": RandomForestClassifier(),
    }

    candidate = build_soft_voting_candidate(tuned_estimators)

    assert isinstance(candidate, VotingClassifier)
    assert candidate.voting == "soft"
    assert [name for name, _ in candidate.estimators] == [
        "logistic_regression",
        "random_forest",
    ]


def test_search_candidates_reuses_folds_refits_average_precision_and_populates_summary(
    synthetic_telco_frame: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catch a broken preprocessing/search seam or candidate-specific validation folds."""
    tiny_specs = {
        "dummy": SearchSpec(
            name="dummy",
            estimator=DummyClassifier(strategy="prior"),
            parameter_distributions={},
            n_iter=1,
            scale_numeric=False,
            complexity_rank=0,
        ),
        "logistic_regression": SearchSpec(
            name="logistic_regression",
            estimator=LogisticRegression(
                max_iter=500,
                random_state=42,
                solver="liblinear",
            ),
            parameter_distributions={
                "model__class_weight": (None,),
                "model__C": (1.0,),
            },
            n_iter=1,
            scale_numeric=True,
            complexity_rank=1,
        ),
    }

    def make_tiny_specs(*, random_state: int = 42) -> dict[str, SearchSpec]:
        assert random_state == 42
        return tiny_specs

    monkeypatch.setattr(modeling, "make_candidate_specs", make_tiny_specs)
    features = synthetic_telco_frame.drop(columns=["customerID", "Churn"]).copy()
    features["TotalCharges"] = pd.to_numeric(features["TotalCharges"], errors="coerce")
    target = synthetic_telco_frame["Churn"].map({"No": 0, "Yes": 1})

    outcome = search_candidates(
        features,
        target,
        infer_feature_schema(features),
        cv=make_cv(n_splits=2),
    )

    assert set(outcome.searches) == set(tiny_specs)
    assert set(outcome.best_estimators) == set(tiny_specs)
    assert outcome.searches["dummy"].cv is outcome.searches["logistic_regression"].cv
    assert outcome.searches["dummy"].refit == "average_precision"
    assert outcome.searches["logistic_regression"].refit == "average_precision"
    assert set(outcome.searches["dummy"].scoring) == {
        "average_precision",
        "roc_auc",
        "precision",
        "recall",
        "f1",
    }
    assert not {"brier", "log_loss"} & set(outcome.searches["dummy"].scoring)

    required_columns = {
        "model",
        "mean_test_average_precision",
        "std_test_average_precision",
        "mean_test_roc_auc",
        "std_test_roc_auc",
        "mean_test_precision",
        "std_test_precision",
        "mean_test_recall",
        "std_test_recall",
        "mean_test_f1",
        "std_test_f1",
        "mean_fit_time",
        "mean_score_time",
        "complexity_rank",
        "search_iterations",
    }
    assert required_columns <= set(outcome.summary.columns)
    assert outcome.summary["model"].tolist() == ["dummy", "logistic_regression"]
    assert outcome.summary["search_iterations"].tolist() == [1, 1]
    dummy_numeric_steps = outcome.best_estimators["dummy"].named_steps[
        "preprocessor"
    ].named_transformers_["numeric"].named_steps
    logistic_numeric_steps = outcome.best_estimators["logistic_regression"].named_steps[
        "preprocessor"
    ].named_transformers_["numeric"].named_steps
    assert "scaler" not in dummy_numeric_steps
    assert "scaler" in logistic_numeric_steps

    for estimator in outcome.best_estimators.values():
        probabilities = estimator.predict_proba(features)[:, 1]
        assert probabilities.shape == (len(features),)
        assert np.logical_and(probabilities >= 0.0, probabilities <= 1.0).all()


def test_search_candidates_evaluates_soft_voting_after_individual_tuning(
    synthetic_telco_frame: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catch a soft-voting model that is built but never compared as a candidate."""
    tiny_specs = {
        "logistic_regression": SearchSpec(
            name="logistic_regression",
            estimator=LogisticRegression(
                max_iter=500,
                random_state=42,
                solver="liblinear",
            ),
            parameter_distributions={"model__C": (1.0,)},
            n_iter=1,
            scale_numeric=True,
            complexity_rank=1,
        ),
        "random_forest": SearchSpec(
            name="random_forest",
            estimator=RandomForestClassifier(
                n_estimators=4,
                max_depth=2,
                random_state=42,
                n_jobs=1,
            ),
            parameter_distributions={},
            n_iter=1,
            scale_numeric=False,
            complexity_rank=2,
        ),
    }
    monkeypatch.setattr(
        modeling,
        "make_candidate_specs",
        lambda *, random_state=42: tiny_specs,
    )
    features = synthetic_telco_frame.drop(columns=["customerID", "Churn"]).copy()
    features["TotalCharges"] = pd.to_numeric(features["TotalCharges"], errors="coerce")
    target = synthetic_telco_frame["Churn"].map({"No": 0, "Yes": 1})

    outcome = search_candidates(
        features,
        target,
        infer_feature_schema(features),
        cv=make_cv(n_splits=2),
    )

    assert set(outcome.searches) == {
        "logistic_regression",
        "random_forest",
        "soft_voting",
    }
    assert isinstance(outcome.best_estimators["soft_voting"], VotingClassifier)
    assert outcome.searches["soft_voting"].cv is outcome.searches["logistic_regression"].cv
    assert outcome.searches["soft_voting"].refit == "average_precision"
    soft_row = outcome.summary.loc[outcome.summary["model"] == "soft_voting"].iloc[0]
    assert soft_row["complexity_rank"] == 4
    assert soft_row["search_iterations"] == 1
