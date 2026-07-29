"""Data loading and splitting boundaries for the Telco churn project."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final

import pandas as pd
from sklearn.model_selection import train_test_split

REFERENCE_FILENAME: Final[str] = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
REFERENCE_SHA256: Final[str] = "88BE4B93FBE0CC83421AF1C503794C97C342ECA914C1576DB7C276E61D61358A"
REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "customerID",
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
    "Churn",
)


class DatasetContractError(ValueError):
    """Raised when the local source data violate the documented contract."""


@dataclass(frozen=True)
class DataSplit:
    X_development: pd.DataFrame
    X_holdout: pd.DataFrame
    y_development: pd.Series
    y_holdout: pd.Series
    customer_id_development: pd.Series
    customer_id_holdout: pd.Series


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it all into memory."""
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_telco_data(
    path: str | Path,
    *,
    verify_checksum: bool = True,
    expected_sha256: str = REFERENCE_SHA256,
) -> pd.DataFrame:
    """Load and validate a local copy of the documented Telco source dataset."""
    source_path = Path(path)
    if not source_path.exists() or not source_path.is_file():
        raise DatasetContractError(
            f"Source data file does not exist or is not a file: {source_path}"
        )

    if verify_checksum and sha256_file(source_path).lower() != expected_sha256.lower():
        raise DatasetContractError(
            "Source data checksum does not match the expected reference checksum."
        )

    try:
        frame = pd.read_csv(source_path)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
        raise DatasetContractError(f"Could not parse source CSV: {source_path}") from error

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise DatasetContractError(
            f"Source data are missing required columns: {', '.join(missing_columns)}"
        )

    if verify_checksum and frame.shape != (7043, 21):
        raise DatasetContractError(
            "Reference data must contain exactly 7043 rows and 21 columns."
        )

    customer_ids = frame["customerID"]
    if customer_ids.isna().any():
        raise DatasetContractError("customerID contains missing values.")
    if not customer_ids.is_unique:
        raise DatasetContractError("customerID values must be unique.")

    if not frame["Churn"].isin(("Yes", "No")).all():
        raise DatasetContractError("Churn values must be limited to Yes and No.")

    for column in ("tenure", "MonthlyCharges"):
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise DatasetContractError(f"{column} must be numeric.")
    frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
    if not pd.api.types.is_numeric_dtype(frame["TotalCharges"]):
        raise DatasetContractError("TotalCharges must be numeric.")

    return frame


def split_development_holdout(
    frame: pd.DataFrame,
    *,
    test_size: float = 0.20,
    random_state: int = 42,
) -> DataSplit:
    """Create an aligned, stratified development and final holdout split."""
    customer_ids = frame["customerID"]
    if customer_ids.isna().any() or not customer_ids.is_unique:
        raise DatasetContractError("customerID values must be present and unique before splitting.")

    target = frame["Churn"].map({"Yes": 1, "No": 0})
    if target.isna().any():
        raise DatasetContractError("Churn values must be limited to Yes and No before splitting.")

    features = frame.drop(columns=["customerID", "Churn"])
    development_positions, holdout_positions = train_test_split(
        list(range(len(frame))),
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )

    X_development = features.iloc[development_positions]
    X_holdout = features.iloc[holdout_positions]
    y_development = target.iloc[development_positions]
    y_holdout = target.iloc[holdout_positions]
    customer_id_development = customer_ids.iloc[development_positions]
    customer_id_holdout = customer_ids.iloc[holdout_positions]

    return DataSplit(
        X_development=X_development,
        X_holdout=X_holdout,
        y_development=y_development,
        y_holdout=y_holdout,
        customer_id_development=customer_id_development,
        customer_id_holdout=customer_id_holdout,
    )
