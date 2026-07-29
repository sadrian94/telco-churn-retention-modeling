from __future__ import annotations

import hashlib

import pandas as pd
import pytest

from churn_retention.data import (
    REFERENCE_SHA256,
    DatasetContractError,
    load_telco_data,
    split_development_holdout,
)


def _file_sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_synthetic_fixture_has_both_targets_in_each_split_relevant_group(
    synthetic_telco_frame,
) -> None:
    for column in ("Contract", "InternetService"):
        target_labels = synthetic_telco_frame.groupby(column)["Churn"].agg(set)
        assert target_labels.eq({"Yes", "No"}).all()


def test_load_parses_blank_total_charges_as_missing(tmp_path, synthetic_telco_frame) -> None:
    path = tmp_path / "telco.csv"
    synthetic_telco_frame.to_csv(path, index=False)

    loaded = load_telco_data(path, verify_checksum=False)

    assert loaded["TotalCharges"].isna().sum() == 1
    assert loaded["TotalCharges"].dtype.kind == "f"


def test_load_rejects_missing_file(tmp_path) -> None:
    with pytest.raises(DatasetContractError, match="does not exist"):
        load_telco_data(tmp_path / "missing.csv", verify_checksum=False)


def test_load_rejects_checksum_mismatch(tmp_path, synthetic_telco_frame) -> None:
    path = tmp_path / "telco.csv"
    synthetic_telco_frame.to_csv(path, index=False)

    with pytest.raises(DatasetContractError, match="checksum"):
        load_telco_data(path, expected_sha256="0" * 64)


def test_load_rejects_missing_required_column(tmp_path, synthetic_telco_frame) -> None:
    path = tmp_path / "telco.csv"
    synthetic_telco_frame.drop(columns="Contract").to_csv(path, index=False)

    with pytest.raises(DatasetContractError, match="missing required columns.*Contract"):
        load_telco_data(path, verify_checksum=False)


def test_load_rejects_reference_checksum_with_wrong_dimensions(
    tmp_path, synthetic_telco_frame
) -> None:
    path = tmp_path / "telco.csv"
    synthetic_telco_frame.to_csv(path, index=False)

    with pytest.raises(DatasetContractError, match="7043 rows and 21 columns"):
        load_telco_data(path, expected_sha256=_file_sha256(path))


def test_load_rejects_duplicate_customer_ids(tmp_path, synthetic_telco_frame) -> None:
    frame = synthetic_telco_frame.copy()
    frame.loc[1, "customerID"] = frame.loc[0, "customerID"]
    path = tmp_path / "telco.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(DatasetContractError, match="customerID.*unique"):
        load_telco_data(path, verify_checksum=False)


def test_load_rejects_missing_customer_ids(tmp_path, synthetic_telco_frame) -> None:
    frame = synthetic_telco_frame.copy()
    frame.loc[0, "customerID"] = None
    path = tmp_path / "telco.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(DatasetContractError, match="customerID.*missing"):
        load_telco_data(path, verify_checksum=False)


def test_load_rejects_unexpected_target_label(tmp_path, synthetic_telco_frame) -> None:
    frame = synthetic_telco_frame.copy()
    frame.loc[0, "Churn"] = "Maybe"
    path = tmp_path / "telco.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(DatasetContractError, match="Churn.*Yes.*No"):
        load_telco_data(path, verify_checksum=False)


def test_load_rejects_non_numeric_required_value(tmp_path, synthetic_telco_frame) -> None:
    frame = synthetic_telco_frame.copy()
    frame["MonthlyCharges"] = frame["MonthlyCharges"].astype(object)
    frame.loc[0, "MonthlyCharges"] = "free"
    path = tmp_path / "telco.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(DatasetContractError, match="MonthlyCharges.*numeric"):
        load_telco_data(path, verify_checksum=False)


def test_split_maps_yes_and_no_to_binary_target(synthetic_telco_frame) -> None:
    split = split_development_holdout(synthetic_telco_frame)

    assert set(split.y_development.unique()) == {0, 1}
    assert set(split.y_holdout.unique()) == {0, 1}
    combined_target = pd.concat([split.y_development, split.y_holdout]).sort_index()
    expected_target = synthetic_telco_frame["Churn"].map({"Yes": 1, "No": 0})
    pd.testing.assert_series_equal(combined_target, expected_target, check_names=False)


def test_split_is_stratified_and_reproducible(synthetic_telco_frame) -> None:
    first = split_development_holdout(synthetic_telco_frame, test_size=0.20, random_state=42)
    second = split_development_holdout(synthetic_telco_frame, test_size=0.20, random_state=42)

    pd.testing.assert_index_equal(first.X_development.index, second.X_development.index)
    pd.testing.assert_series_equal(first.y_holdout, second.y_holdout)
    assert set(first.y_development.unique()) == {0, 1}
    assert first.customer_id_development.is_unique
    assert "customerID" not in first.X_development
    assert "Churn" not in first.X_development


def test_split_preserves_feature_target_identifier_and_index_alignment(
    synthetic_telco_frame,
) -> None:
    frame = synthetic_telco_frame.copy()
    frame.index = pd.Index(range(100, 120), name="source_row")

    split = split_development_holdout(frame)

    assert split.X_development.index.equals(split.y_development.index)
    assert split.X_development.index.equals(split.customer_id_development.index)
    assert split.X_holdout.index.equals(split.y_holdout.index)
    assert split.X_holdout.index.equals(split.customer_id_holdout.index)
    assert set(split.X_development.index).isdisjoint(split.X_holdout.index)
    assert split.customer_id_holdout.is_unique


def test_reference_checksum_is_documented() -> None:
    assert REFERENCE_SHA256 == "88BE4B93FBE0CC83421AF1C503794C97C342ECA914C1576DB7C276E61D61358A"
