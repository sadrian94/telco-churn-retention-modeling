from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from churn_retention.preprocessing import (
    FeatureSchema,
    build_model_pipeline,
    build_preprocessor,
    infer_feature_schema,
)


def test_infer_feature_schema_preserves_supported_column_order_and_excludes_identifiers() -> None:
    """Catch accidental inclusion of identifiers, targets, or unsupported dtypes."""
    features = pd.DataFrame(
        {
            "customerID": ["A", "B"],
            "tenure": pd.Series([1, 2], dtype="int64"),
            "Contract": pd.Series(["Month-to-month", "One year"], dtype="string"),
            "SeniorCitizen": pd.Series([False, True], dtype="boolean"),
            "PaymentMethod": pd.Series(["Mailed check", "Electronic check"], dtype="category"),
            "Churn": ["No", "Yes"],
            "recorded_at": pd.to_datetime(["2026-01-01", "2026-01-02"]),
        }
    )

    schema = infer_feature_schema(features)

    assert schema == FeatureSchema(
        numeric=("tenure",),
        categorical=("Contract", "SeniorCitizen", "PaymentMethod"),
    )


def test_infer_feature_schema_rejects_frames_without_usable_features() -> None:
    """Catch silent preprocessing of a frame containing only forbidden columns."""
    features = pd.DataFrame({"customerID": ["A"], "Churn": ["No"]})

    with pytest.raises(ValueError, match="No usable features"):
        infer_feature_schema(features)


def test_preprocessor_removes_missing_values_and_keeps_finite_stable_columns() -> None:
    """Catch imputers or encoders that leave invalid values or change holdout width."""
    training = pd.DataFrame(
        {
            "tenure": [1.0, np.nan, 3.0],
            "MonthlyCharges": [20.0, 30.0, 40.0],
            "Contract": ["Month-to-month", None, "One year"],
        }
    )
    holdout = pd.DataFrame(
        {
            "tenure": [np.nan, 8.0],
            "MonthlyCharges": [50.0, 60.0],
            "Contract": [None, "Month-to-month"],
        }
    )
    transformer = build_preprocessor(infer_feature_schema(training), scale_numeric=True)

    transformed_training = transformer.fit_transform(training)
    transformed_holdout = transformer.transform(holdout)

    assert isinstance(transformed_training, np.ndarray)
    assert np.isfinite(transformed_training).all()
    assert np.isfinite(transformed_holdout).all()
    assert transformed_training.shape[1] == transformed_holdout.shape[1]
    assert transformed_training.shape[1] == len(transformer.get_feature_names_out())


def test_preprocessor_treats_positive_and_negative_infinity_as_missing() -> None:
    """Catch numeric infinities reaching the imputer or transformed output."""
    training = pd.DataFrame(
        {
            "tenure": [1.0, np.inf, 3.0],
            "Contract": ["Month-to-month", "One year", "Month-to-month"],
        }
    )
    holdout = pd.DataFrame(
        {
            "tenure": [-np.inf, 4.0],
            "Contract": ["Month-to-month", "One year"],
        }
    )
    transformer = build_preprocessor(infer_feature_schema(training), scale_numeric=False)

    transformed_training = transformer.fit_transform(training)
    transformed_holdout = transformer.transform(holdout)
    tenure_index = list(transformer.get_feature_names_out()).index("numeric__tenure")

    assert np.isfinite(transformed_training).all()
    assert np.isfinite(transformed_holdout).all()
    assert transformed_holdout[0, tenure_index] == pytest.approx(2.0)


def test_preprocessor_ignores_unseen_categories_without_changing_feature_count() -> None:
    """Catch category encoders that reject holdout-only categories or alter output shape."""
    training = pd.DataFrame(
        {
            "tenure": [1.0, 2.0],
            "Contract": ["Month-to-month", "One year"],
        }
    )
    holdout = pd.DataFrame(
        {
            "tenure": [3.0],
            "Contract": ["Unexpected contract"],
        }
    )
    transformer = build_preprocessor(infer_feature_schema(training), scale_numeric=False)

    fitted_training = transformer.fit_transform(training)
    transformed_holdout = transformer.transform(holdout)

    assert transformed_holdout.shape[1] == fitted_training.shape[1]
    assert np.isfinite(transformed_holdout).all()


def test_numeric_imputer_learns_only_from_fit_rows() -> None:
    """Catch median imputation that leaks holdout values into fitted statistics."""
    training = pd.DataFrame(
        {
            "tenure": [1.0, 3.0, np.nan],
            "MonthlyCharges": [20.0, 30.0, 40.0],
            "TotalCharges": [20.0, 90.0, 160.0],
            "Contract": ["Month-to-month", "One year", "Month-to-month"],
        }
    )
    holdout = pd.DataFrame(
        {
            "tenure": [np.nan, 10_000.0],
            "MonthlyCharges": [50.0, 60.0],
            "TotalCharges": [250.0, 600.0],
            "Contract": ["Two year", "Month-to-month"],
        }
    )
    schema = infer_feature_schema(training)
    transformer = build_preprocessor(schema, scale_numeric=False)

    transformer.fit(training)
    transformed = transformer.transform(holdout)
    names = transformer.get_feature_names_out()
    tenure_index = list(names).index("numeric__tenure")

    assert transformed[0, tenure_index] == pytest.approx(2.0)


def test_model_pipeline_preprocesses_before_fitting_estimator() -> None:
    """Catch a model pipeline that omits the configured leakage-safe preprocessor."""
    features = pd.DataFrame(
        {
            "tenure": [1.0, 2.0, 3.0, 4.0],
            "Contract": ["Month-to-month", "One year", "Month-to-month", "One year"],
        }
    )
    target = pd.Series([0, 1, 0, 1])
    pipeline = build_model_pipeline(
        DummyClassifier(strategy="most_frequent"),
        infer_feature_schema(features),
        scale_numeric=False,
    )

    pipeline.fit(features, target)

    assert pipeline.predict(features).shape == (len(features),)
