"""Train and evaluate the churn model.

Run from the repository root:
    python scripts/train.py
"""

import json
from pathlib import Path

from sklearn.model_selection import train_test_split

from churn_project.data import load_data, split_features_target
from churn_project.modeling import build_pipeline, evaluate_model, save_model


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = ROOT / "models" / "logistic_regression.joblib"
METRICS_PATH = ROOT / "reports" / "model_metrics.json"


def main() -> None:
    data = load_data(DATA_PATH)
    features, target = split_features_target(data)
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )

    model = build_pipeline(x_train)
    model.fit(x_train, y_train)
    metrics = evaluate_model(model, x_test, y_test)
    metrics.update(
        {
            "rows_after_cleaning": int(len(data)),
            "features": int(features.shape[1]),
            "model": "LogisticRegression(class_weight='balanced')",
            "split": {"test_size": 0.2, "random_state": 42, "stratified": True},
        }
    )

    save_model(model, MODEL_PATH)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()

