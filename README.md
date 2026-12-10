# Telco Customer Churn: Retention Risk Modeling

## Executive summary

This project identifies customer segments associated with churn and builds a model that can prioritize customers for retention outreach. It uses the supplied Telco customer dataset, which contains demographics, subscribed services, contract terms, billing details, and a binary churn outcome.

The cleaned data contains **7,032 customers**, of whom **1,869 (26.58%) churned**. The clearest observed differences are:

| Customer characteristic | Stayed | Churned |
|---|---:|---:|
| Average tenure | 37.65 months | 17.98 months |
| Median tenure | 38 months | 10 months |
| Average monthly charge | $61.31 | $74.44 |
| Average total charges | $2,555.34 | $1,531.80 |

A class-balanced logistic regression achieved **0.8351 ROC-AUC**, **0.7968 recall**, and **0.6183 average precision** on a stratified 20% holdout. This makes the model useful as a first-pass prioritization tool for retention teams; it is not a causal explanation of churn.

## Business question

Which customer and service attributes are most associated with leaving, and can a model identify likely churners well enough to focus retention activity?

The practical objective is recall-oriented: missing a likely churner may be more costly than contacting a customer who ultimately stays. The final operating threshold should therefore be selected using the company’s contact capacity and the relative cost of false negatives and false positives.

## Dataset and preparation

Input: `Data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

- 7,043 source rows and 21 columns
- 20 customer/service/billing fields plus `Churn`
- `customerID` is retained only as a source identifier and is excluded from modeling
- `TotalCharges` is converted from text to numeric
- 11 blank `TotalCharges` values correspond to zero-tenure customers and are removed
- `Churn` is mapped from `Yes`/`No` to `1`/`0`
- The final modeling table has 7,032 rows and 19 predictors

All imputation, scaling, and one-hot encoding are inside the scikit-learn pipeline. They are fitted only on the training split to prevent leakage.

## Findings from exploratory analysis

The cleaned data shows strong segment differences in churn rate:

| Segment | Customers | Churn rate |
|---|---:|---:|
| Month-to-month contract | 3,875 | 42.71% |
| One-year contract | 1,472 | 11.28% |
| Two-year contract | 1,685 | 2.85% |
| Fiber optic internet | 3,096 | 41.89% |
| DSL internet | 2,416 | 19.00% |
| No internet service | 1,520 | 7.43% |
| Electronic check | 2,365 | 45.29% |
| Automatic bank transfer | 1,542 | 16.73% |
| Automatic credit card | 1,521 | 15.25% |

Interpretation:

1. **Early-tenure customers are the highest-priority group.** Churned customers have a median tenure of 10 months versus 38 months for retained customers.
2. **Contract commitment is strongly associated with retention.** Month-to-month customers churn at 42.71%, compared with 2.85% for two-year customers.
3. **Higher monthly charges are associated with churn.** Churned customers average $74.44 per month versus $61.31 among retained customers. This is an association, not proof that price alone causes churn.
4. **Electronic-check customers have the highest payment-method churn rate.** This segment may warrant a focused billing and payment-experience review.

The full exploratory analysis and charts are in [`notebooks/Tel_Customer_Churn.ipynb`](notebooks/Tel_Customer_Churn.ipynb).

## Modeling and evaluation

The project uses a reproducible logistic regression pipeline:

- 80/20 train-test split
- Stratification on the churn target
- Fixed `random_state=42`
- Median imputation and standardization for numeric fields
- Most-frequent imputation and one-hot encoding for categorical fields
- `class_weight="balanced"` to account for the 26.58% positive class
- Default classification threshold of 0.50 for the reported confusion matrix

### Holdout results

The test set contains 1,407 customers and preserves the 26.58% churn rate.

| Metric | Result |
|---|---:|
| Accuracy | 0.7257 |
| Precision | 0.4901 |
| Recall | 0.7968 |
| F1 score | 0.6069 |
| ROC-AUC | 0.8351 |
| Average precision | 0.6183 |

Confusion matrix at threshold 0.50:

```text
                 Predicted stay   Predicted churn
Actual stay             723              310
Actual churn             76              298
```

The model catches 298 of 374 churners in the holdout set, while generating 310 false positives. That trade-off is appropriate for an initial retention shortlist, but the threshold should be recalibrated before any campaign budget is committed.

## Reproduce the project

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts\train.py
python -m pytest -q
```

Training writes:

- `reports/model_metrics.json` — split configuration, metrics, and confusion matrix
- `models/logistic_regression.joblib` — fitted preprocessing and model pipeline

The test suite checks the dataset-specific cleaning rules and feature/target separation.

## Repository structure

```text
Data/                       Supplied source CSV
notebooks/                  Exploratory analysis and visualizations
src/churn_project/data.py   Dataset loading and cleaning
src/churn_project/modeling.py
                            Preprocessing, model construction, evaluation
scripts/train.py            Reproducible training entry point
tests/test_data.py          Data preparation tests
reports/model_metrics.json  Latest generated holdout metrics
models/                     Local model artifacts, ignored by git
```

## Scope and next modeling decisions

This is a single historical customer snapshot, so it does not support time-based validation or a true retention experiment. The model also predicts association rather than treatment response: a high-risk customer is not necessarily a customer who will stay because of a discount or service intervention.

The next production-facing checks should be specific to the retention program: validate performance with cross-validation, tune the probability threshold to campaign capacity, inspect calibration, and compare predicted risk against the cost and outcome of actual retention actions.

