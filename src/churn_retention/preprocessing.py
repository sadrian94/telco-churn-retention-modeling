"""Leakage-safe feature schema inference and sklearn preprocessing builders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

_EXCLUDED_COLUMNS = frozenset({"customerID", "Churn"})


def _replace_infinite_with_missing(values: pd.DataFrame) -> pd.DataFrame:
    """Convert numeric infinities to missing values without changing column labels."""
    return values.replace([np.inf, -np.inf], np.nan)


@dataclass(frozen=True)
class FeatureSchema:
    """Ordered numeric and categorical source columns for a feature frame."""

    numeric: tuple[str, ...]
    categorical: tuple[str, ...]


def infer_feature_schema(features: pd.DataFrame) -> FeatureSchema:
    """Infer supported feature columns while defensively excluding IDs and targets."""
    numeric: list[str] = []
    categorical: list[str] = []

    for column in features.columns:
        if column in _EXCLUDED_COLUMNS:
            continue

        dtype = features[column].dtype
        if pd.api.types.is_bool_dtype(dtype):
            categorical.append(column)
        elif pd.api.types.is_numeric_dtype(dtype):
            numeric.append(column)
        elif (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ):
            categorical.append(column)

    schema = FeatureSchema(numeric=tuple(numeric), categorical=tuple(categorical))
    if not schema.numeric and not schema.categorical:
        raise ValueError("No usable features remain after excluding customerID and Churn.")
    return schema


def build_preprocessor(
    schema: FeatureSchema,
    *,
    scale_numeric: bool,
) -> ColumnTransformer:
    """Build an unfitted dense transformer using only the supplied feature schema."""
    transformers: list[tuple[str, Pipeline, tuple[str, ...]]] = []

    if schema.numeric:
        numeric_steps: list[tuple[str, BaseEstimator]] = [
            (
                "infinity_to_missing",
                FunctionTransformer(
                    _replace_infinite_with_missing,
                    validate=False,
                    feature_names_out="one-to-one",
                ),
            ),
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
        ]
        if scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(("numeric", Pipeline(numeric_steps), schema.numeric))

    if schema.categorical:
        categorical_pipeline = Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value="MissingUnknown",
                        keep_empty_features=True,
                    ),
                ),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, schema.categorical))

    if not transformers:
        raise ValueError("FeatureSchema must contain at least one numeric or categorical column.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )


def build_model_pipeline(
    estimator: BaseEstimator,
    schema: FeatureSchema,
    *,
    scale_numeric: bool,
) -> Pipeline:
    """Build an unfitted model pipeline so preprocessing is fitted within each fold."""
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(schema, scale_numeric=scale_numeric)),
            ("model", estimator),
        ]
    )
