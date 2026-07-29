from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def synthetic_telco_frame() -> pd.DataFrame:
    """Return a small, complete Telco-shaped frame for contract tests."""
    service_profiles = [
        ("Female", 0, "Yes", "No", "DSL", "Month-to-month"),
        ("Male", 1, "No", "Yes", "Fiber optic", "One year"),
        ("Female", 0, "Yes", "Yes", "No", "Two year"),
        ("Male", 1, "No", "No", "DSL", "Month-to-month"),
    ]
    rows: list[dict[str, object]] = []

    for number in range(20):
        gender, senior_citizen, partner, dependents, internet, contract = (
            service_profiles[number % len(service_profiles)]
        )
        churn = "Yes" if (number // len(service_profiles)) % 2 == 0 else "No"
        has_internet = internet != "No"
        rows.append(
            {
                "customerID": f"CUST-{number:04d}",
                "gender": gender,
                "SeniorCitizen": senior_citizen,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": number + 1,
                "PhoneService": "Yes" if number % 3 else "No",
                "MultipleLines": "Yes" if number % 3 == 1 else "No phone service",
                "InternetService": internet,
                "OnlineSecurity": "Yes" if has_internet and number % 2 else "No",
                "OnlineBackup": "Yes" if has_internet else "No internet service",
                "DeviceProtection": "No" if has_internet else "No internet service",
                "TechSupport": "Yes" if has_internet and number % 3 else "No internet service",
                "StreamingTV": "Yes" if has_internet else "No internet service",
                "StreamingMovies": "No" if has_internet else "No internet service",
                "Contract": contract,
                "PaperlessBilling": "Yes" if number % 2 else "No",
                "PaymentMethod": "Electronic check" if number % 2 else "Mailed check",
                "MonthlyCharges": 20.0 + number,
                "TotalCharges": "" if number == 0 else str(20.0 * (number + 1)),
                "Churn": churn,
            }
        )

    return pd.DataFrame(rows)
