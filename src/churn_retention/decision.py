"""Capacity-based outreach policies and illustrative value sensitivity."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import ROUND_CEILING, Decimal
from itertools import product
from math import isfinite
from typing import Final

import numpy as np
import pandas as pd

CAPACITIES: Final[tuple[float, ...]] = (0.10, 0.20, 0.30)
CONTACT_COSTS: Final[tuple[int, ...]] = (25, 50, 100)
RETAINED_VALUES: Final[tuple[int, ...]] = (250, 500, 1000)
SUCCESS_RATES: Final[tuple[float, ...]] = (0.10, 0.25, 0.50)

_POLICY_COLUMNS = (
    "policy",
    "capacity",
    "threshold",
    "contacted",
    "contacted_share",
    "true_positives",
    "false_positives",
    "false_negatives",
    "precision",
    "recall",
    "churn_capture",
    "lift",
)


def _safe_divide(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def _validate_policy_inputs(y_true: pd.Series, probability: pd.Series) -> None:
    if not y_true.index.equals(probability.index):
        raise ValueError("y_true and probability indices must match exactly.")
    if y_true.isna().any() or not set(y_true.unique()) <= {0, 1}:
        raise ValueError("y_true must contain only non-missing binary values 0 and 1.")
    numeric_probability = pd.to_numeric(probability, errors="coerce")
    if (
        numeric_probability.isna().any()
        or not np.isfinite(numeric_probability.to_numpy(dtype=float)).all()
        or not numeric_probability.between(0.0, 1.0).all()
    ):
        raise ValueError("probability must contain finite values between 0 and 1.")


def _validate_fraction(value: float, *, name: str) -> None:
    if not isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")


def _capacity_policy_name(capacity: float) -> str:
    percent = f"{capacity * 100:g}".replace(".", "_")
    return f"top_{percent}_percent"


def _policy_row(
    *,
    policy: str,
    selected: np.ndarray,
    target: np.ndarray,
    capacity: float | None,
    threshold: float | None,
) -> dict[str, object]:
    contacted = int(selected.sum())
    positive = target == 1
    true_positives = int(np.logical_and(selected, positive).sum())
    false_positives = int(np.logical_and(selected, ~positive).sum())
    false_negatives = int(np.logical_and(~selected, positive).sum())
    positive_count = int(positive.sum())
    population_size = len(target)
    precision = _safe_divide(true_positives, contacted)
    recall = _safe_divide(true_positives, positive_count)
    prevalence = _safe_divide(positive_count, population_size)

    return {
        "policy": policy,
        "capacity": capacity,
        "threshold": threshold,
        "contacted": contacted,
        "contacted_share": _safe_divide(contacted, population_size),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "churn_capture": recall,
        "lift": _safe_divide(precision, prevalence),
    }


def evaluate_outreach_policies(
    y_true: pd.Series,
    probability: pd.Series,
    *,
    capacities: Sequence[float] = CAPACITIES,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Evaluate fixed ranked-capacity policies and an inclusive probability threshold."""
    _validate_policy_inputs(y_true, probability)
    _validate_fraction(threshold, name="threshold")
    normalized_capacities = tuple(float(capacity) for capacity in capacities)
    for capacity in normalized_capacities:
        _validate_fraction(capacity, name="capacity")

    target = y_true.to_numpy(dtype=int)
    probability_values = probability.to_numpy(dtype=float)
    ranked_positions = np.argsort(-probability_values, kind="stable")
    rows: list[dict[str, object]] = []

    for capacity in normalized_capacities:
        selected = np.zeros(len(target), dtype=bool)
        contacted = int(
            (Decimal(len(target)) * Decimal(str(capacity))).to_integral_value(
                rounding=ROUND_CEILING
            )
        )
        selected[ranked_positions[:contacted]] = True
        rows.append(
            _policy_row(
                policy=_capacity_policy_name(capacity),
                selected=selected,
                target=target,
                capacity=capacity,
                threshold=None,
            )
        )

    rows.append(
        _policy_row(
            policy=f"threshold_{threshold:.2f}",
            selected=probability_values >= threshold,
            target=target,
            capacity=None,
            threshold=threshold,
        )
    )
    return pd.DataFrame(rows, columns=_POLICY_COLUMNS)


def illustrative_net_value(
    *,
    true_positives: int,
    contacted: int,
    retained_customer_value: float,
    intervention_success_rate: float,
    contact_cost: float,
) -> float:
    """Calculate transparent hypothetical value without implying observed ROI."""
    if true_positives < 0 or contacted < 0 or true_positives > contacted:
        raise ValueError("Counts must be non-negative and true_positives cannot exceed contacted.")
    if retained_customer_value < 0 or contact_cost < 0:
        raise ValueError("Economic inputs must be non-negative.")
    _validate_fraction(intervention_success_rate, name="intervention_success_rate")
    return float(
        true_positives * retained_customer_value * intervention_success_rate
        - contacted * contact_cost
    )


def build_value_sensitivity(
    policy_results: pd.DataFrame,
    *,
    contact_costs: Sequence[float] = CONTACT_COSTS,
    retained_values: Sequence[float] = RETAINED_VALUES,
    success_rates: Sequence[float] = SUCCESS_RATES,
) -> pd.DataFrame:
    """Expand every outreach policy over the documented hypothetical value grid."""
    required = {"policy", "contacted", "true_positives"}
    missing = sorted(required - set(policy_results.columns))
    if missing:
        raise ValueError(f"policy_results is missing required columns: {', '.join(missing)}")

    rows: list[dict[str, object]] = []
    for policy in policy_results.to_dict(orient="records"):
        for contact_cost, retained_value, success_rate in product(
            contact_costs,
            retained_values,
            success_rates,
        ):
            rows.append(
                {
                    **policy,
                    "contact_cost": float(contact_cost),
                    "retained_customer_value": float(retained_value),
                    "intervention_success_rate": float(success_rate),
                    "illustrative_net_value": illustrative_net_value(
                        true_positives=int(policy["true_positives"]),
                        contacted=int(policy["contacted"]),
                        retained_customer_value=float(retained_value),
                        intervention_success_rate=float(success_rate),
                        contact_cost=float(contact_cost),
                    ),
                    "assumption_label": "illustrative sensitivity, not verified ROI",
                }
            )

    return pd.DataFrame(rows)
