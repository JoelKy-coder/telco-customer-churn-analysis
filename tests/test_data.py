from pathlib import Path

from churn_project.data import load_data, split_features_target


DATA_PATH = Path(__file__).parents[1] / "Data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def test_cleaning_removes_blank_total_charges_and_id() -> None:
    data = load_data(DATA_PATH)
    assert len(data) == 7_032
    assert "customerID" not in data.columns
    assert data["TotalCharges"].notna().all()
    assert set(data["Churn"].unique()) == {0, 1}


def test_feature_target_split_has_expected_target() -> None:
    data = load_data(DATA_PATH)
    features, target = split_features_target(data)
    assert "Churn" not in features.columns
    assert len(features) == len(target)
    assert target.mean() == 1_869 / 7_032

