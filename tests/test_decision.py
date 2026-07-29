from __future__ import annotations

import math

import pandas as pd
import pytest

from churn_retention.decision import (
    build_value_sensitivity,
    evaluate_outreach_policies,
    illustrative_net_value,
)


@pytest.fixture
def ten_customer_policy_results() -> pd.DataFrame:
    """Return fixed policy results whose expected counts can be checked by hand."""
    target = pd.Series([1, 0, 1, 0, 0, 1, 0, 0, 1, 0])
    probability = pd.Series([0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.05])
    return evaluate_outreach_policies(target, probability)


def test_twenty_percent_policy_flags_exactly_two_of_ten() -> None:
    """Catch floor rounding, unordered ranking, or swapped confusion-matrix counts."""
    target = pd.Series([1, 0, 1, 0, 0, 1, 0, 0, 1, 0])
    probability = pd.Series([0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.05])

    result = evaluate_outreach_policies(
        target,
        probability,
        capacities=(0.20,),
        threshold=0.50,
    )
    row = result.loc[result["policy"] == "top_20_percent"].iloc[0]

    assert row["contacted"] == 2
    assert row["true_positives"] == 1
    assert row["false_positives"] == 1
    assert row["false_negatives"] == 3
    assert row["precision"] == pytest.approx(0.5)
    assert row["recall"] == pytest.approx(0.25)
    assert row["churn_capture"] == pytest.approx(0.25)
    assert row["lift"] == pytest.approx(1.25)


def test_ranked_capacity_uses_ceiling_for_fractional_customer_count() -> None:
    """Catch floor or nearest-integer rounding when capacity does not divide row count."""
    target = pd.Series([1, 0, 0])
    probability = pd.Series([0.9, 0.8, 0.7])

    result = evaluate_outreach_policies(target, probability, capacities=(0.10,))

    assert result.loc[result["policy"] == "top_10_percent", "contacted"].item() == 1


def test_exact_seven_percent_of_one_hundred_contacts_seven_rows() -> None:
    """Catch binary-float residue causing ceil to contact an unintended eighth row."""
    target = pd.Series([0] * 100)
    probability = pd.Series(range(100), dtype=float) / 100

    result = evaluate_outreach_policies(target, probability, capacities=(0.07,))

    row = result.loc[result["policy"] == "top_7_percent"].iloc[0]
    assert row["contacted"] == 7


def test_default_policies_report_three_capacities_and_inclusive_threshold(
    ten_customer_policy_results: pd.DataFrame,
) -> None:
    """Catch an omitted policy or strict greater-than handling at probability 0.50."""
    result = ten_customer_policy_results

    assert result["policy"].tolist() == [
        "top_10_percent",
        "top_20_percent",
        "top_30_percent",
        "threshold_0.50",
    ]
    assert result["contacted"].tolist() == [1, 2, 3, 5]
    assert result["contacted_share"].tolist() == pytest.approx([0.1, 0.2, 0.3, 0.5])
    assert result["capacity"].iloc[:3].tolist() == pytest.approx([0.1, 0.2, 0.3])
    assert result["capacity"].iloc[3:].isna().all()
    assert result["threshold"].iloc[:3].isna().all()
    assert result["threshold"].iloc[3] == pytest.approx(0.5)


def test_capacity_ties_keep_original_row_order() -> None:
    """Catch unstable or index-label tie breaking that changes who is contacted."""
    index = pd.Index([90, 10, 70, 20], name="source_row")
    target = pd.Series([1, 0, 0, 0], index=index)
    probability = pd.Series([0.8, 0.8, 0.1, 0.0], index=index)

    result = evaluate_outreach_policies(target, probability, capacities=(0.25,))
    row = result.loc[result["policy"] == "top_25_percent"].iloc[0]

    assert row["contacted"] == 1
    assert row["true_positives"] == 1
    assert row["false_positives"] == 0


def test_zero_contacts_use_explicit_undefined_precision_and_lift() -> None:
    """Catch divide-by-zero crashes or misleading zero precision/lift with no outreach."""
    target = pd.Series([0, 1, 0, 1])
    probability = pd.Series([0.1, 0.2, 0.3, 0.4])

    result = evaluate_outreach_policies(target, probability, capacities=(0.0,))

    for policy in ("top_0_percent", "threshold_0.50"):
        row = result.loc[result["policy"] == policy].iloc[0]
        assert row["contacted"] == 0
        assert math.isnan(row["precision"])
        assert row["recall"] == pytest.approx(0.0)
        assert math.isnan(row["lift"])


def test_no_positive_cases_have_undefined_recall_capture_and_lift() -> None:
    """Catch false certainty for recall or lift when no churners exist."""
    target = pd.Series([0, 0, 0, 0])
    probability = pd.Series([0.9, 0.8, 0.2, 0.1])

    result = evaluate_outreach_policies(target, probability, capacities=(0.5,))
    row = result.loc[result["policy"] == "top_50_percent"].iloc[0]

    assert row["precision"] == pytest.approx(0.0)
    assert math.isnan(row["recall"])
    assert math.isnan(row["churn_capture"])
    assert math.isnan(row["lift"])


def test_all_positive_cases_have_unit_lift_at_every_nonempty_policy() -> None:
    """Catch lift inflation when selected and population prevalence are both one."""
    target = pd.Series([1, 1, 1, 1])
    probability = pd.Series([0.9, 0.8, 0.2, 0.1])

    result = evaluate_outreach_policies(target, probability, capacities=(0.25,))

    assert result["precision"].tolist() == pytest.approx([1.0, 1.0])
    assert result["lift"].tolist() == pytest.approx([1.0, 1.0])


def test_policy_evaluation_rejects_mismatched_indices() -> None:
    """Catch positional pairing of labels and probabilities from different customers."""
    target = pd.Series([0, 1], index=[100, 200])
    probability = pd.Series([0.2, 0.8], index=[200, 100])

    with pytest.raises(ValueError, match="indices must match"):
        evaluate_outreach_policies(target, probability)


def test_illustrative_net_value_formula() -> None:
    """Catch swapped economic inputs or omission of outreach costs."""
    assert illustrative_net_value(
        true_positives=8,
        contacted=20,
        retained_customer_value=500,
        intervention_success_rate=0.25,
        contact_cost=50,
    ) == pytest.approx(0.0)


def test_value_sensitivity_builds_literal_grid_for_every_policy(
    ten_customer_policy_results: pd.DataFrame,
) -> None:
    """Catch a partial sensitivity grid or net-value calculations using non-policy counts."""
    sensitivity = build_value_sensitivity(
        ten_customer_policy_results,
        contact_costs=(25,),
        retained_values=(500,),
        success_rates=(0.25, 0.50),
    )

    assert len(sensitivity) == 8
    assert sensitivity["policy"].tolist() == [
        "top_10_percent",
        "top_10_percent",
        "top_20_percent",
        "top_20_percent",
        "top_30_percent",
        "top_30_percent",
        "threshold_0.50",
        "threshold_0.50",
    ]
    twenty_percent = sensitivity.loc[sensitivity["policy"] == "top_20_percent"]
    assert twenty_percent["illustrative_net_value"].tolist() == pytest.approx([75.0, 200.0])
    assert sensitivity["assumption_label"].eq("illustrative sensitivity, not verified ROI").all()
