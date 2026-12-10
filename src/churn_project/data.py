"""Data loading and preparation for the Telco churn dataset."""

from pathlib import Path

import pandas as pd


TARGET = "Churn"
ID_COLUMN = "customerID"


def load_data(path: str | Path) -> pd.DataFrame:
    """Load the raw CSV and apply the dataset-specific cleaning rules.

    The source stores ``TotalCharges`` as text and has 11 blank values for
    customers with zero tenure. Those records cannot contribute a usable
    lifetime-charge feature, so they are excluded after conversion.
    """
    data = pd.read_csv(path)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data[TARGET] = data[TARGET].map({"No": 0, "Yes": 1})
    data = data.dropna(subset=["TotalCharges", TARGET]).copy()
    data = data.drop(columns=[ID_COLUMN])
    return data


def split_features_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return model features and the binary churn target."""
    return data.drop(columns=[TARGET]), data[TARGET].astype("int64")

