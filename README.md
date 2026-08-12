# Customer Churn Prediction

Predicting which bank customers are likely to churn (close their account) using classic ML models, SMOTE class balancing, and Optuna hyperparameter tuning.

## Overview

This project uses the [Churn Modelling dataset](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling) (10,000 bank customers) to build and compare several classifiers that predict `Exited` — whether a customer left the bank. The workflow is split into two notebooks: one for EDA/feature engineering and one for preprocessing, model training, tuning, and evaluation.

## Project Structure

```
.
├── Churn_Modelling.csv                  # Raw dataset (10,000 rows, 14 columns)
├── EDA___Preprocessing.ipynb            # Exploratory analysis + feature engineering
├── Processed_Churn_Modelling.csv        # Output of the EDA notebook (11 cols after cleaning + 3 engineered features)
├── Preprocessing_Training_models.ipynb  # Model training, tuning, and evaluation
└── README.md
```

## Dataset

Each row represents a bank customer, with features such as:

| Column | Description |
|---|---|
| `CreditScore` | Customer's credit score |
| `Geography` | Country (France / Germany / Spain) |
| `Gender` | Male / Female |
| `Age` | Customer age |
| `Tenure` | Years as a customer |
| `Balance` | Account balance |
| `NumOfProducts` | Number of bank products used |
| `HasCrCard` | Whether the customer has a credit card |
| `IsActiveMember` | Whether the customer is an active member |
| `EstimatedSalary` | Customer's estimated salary |
| `Exited` | **Target** — 1 if the customer churned, 0 if retained |

`RowNumber`, `CustomerId`, and `Surname` are dropped early on since they carry no predictive signal.

The target is imbalanced: ~79.6% retained vs. ~20.4% churned.

## Notebook 1 — `EDA___Preprocessing.ipynb`

1. Loads the raw CSV and checks shape, missing values, duplicates, and data types.
2. Drops identifier columns (`RowNumber`, `CustomerId`, `Surname`).
3. Visualizes churn distribution and its relationship with categorical features (Geography, Gender, HasCrCard, IsActiveMember) and continuous features (CreditScore, Age, Tenure, Balance, etc.) via count plots and box plots.
4. Engineers three new features:
   - **`BalanceSalaryRatio`** — account balance relative to estimated salary
   - **`TenureByAge`** — tenure relative to age (a loyalty proxy)
   - **`CreditScoreGivenAge`** — credit score normalized by age
5. Detects outliers using the IQR method and handles them via **winsorization** (capping values at the lower/upper IQR bounds) rather than removing rows.
6. Saves the cleaned, feature-engineered dataset to `Processed_Churn_Modelling.csv`.

**Key EDA findings:**
- Germany and female customers show relatively higher churn.
- Inactive members churn more than active members; credit card ownership has little effect.
- Older customers and those with a higher balance-to-salary ratio are more likely to churn.

## Notebook 2 — `Preprocessing_Training_models.ipynb`

1. Loads `Processed_Churn_Modelling.csv` and splits into an 80/20 stratified train/test set (`RANDOM_STATE = 42` for reproducibility).
2. Builds a preprocessing pipeline: one-hot encoding for `Geography`/`Gender`, standard scaling for numerical features.
3. Uses **SMOTE** (inside an imbalanced-learn `Pipeline`) to oversample the minority (churned) class during training only.
4. Tunes hyperparameters for four models with **Optuna** (TPE sampler + median pruning, 5-fold stratified CV, ROC-AUC objective):
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - XGBoost
5. Combines all four into a soft-voting **Voting Classifier**.
6. Finds the optimal classification threshold per model using out-of-fold F1-score (instead of the default 0.5 cutoff).
7. Selects the final model based on **out-of-fold ROC-AUC on the training set only** (test set is never used for model selection, to avoid leakage).
8. Evaluates the selected model on the held-out test set: accuracy, precision, recall, F1, ROC-AUC, average precision, confusion matrix, ROC curve, and precision-recall curve.

## Results

Ranked by ROC-AUC:

| Model | ROC-AUC |
|---|---|
| Voting Classifier | 0.863 |
| Random Forest | 0.853 |
| Decision Tree | 0.840 |
| XGBoost | 0.834 |
| Logistic Regression | 0.782 |

The **Voting Classifier** achieved the best ROC-AUC and was selected as the final model. On the test set it correctly classified 1,409 retained and 277 churned customers, with 184 false positives and 130 false negatives. At the optimal F1 threshold (~0.43), the model reaches an F1-score of about 0.62; precision drops to ~0.21 as recall approaches 1.0, reflecting the expected precision-recall trade-off on an imbalanced problem.

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
xgboost
optuna
```

Install with:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost optuna
```

## Usage

Run the notebooks in order:

```bash
jupyter notebook "EDA___Preprocessing.ipynb"                  # generates Processed_Churn_Modelling.csv
jupyter notebook "Preprocessing_Training_models.ipynb"        # trains, tunes, and evaluates models
```

## Notes on Methodology

- **SMOTE is applied only within the training folds/set**, never to validation or test data, to avoid inflating performance metrics with synthetic leakage.
- **Model selection uses out-of-fold predictions from the training set**, not test-set performance, keeping the test set as a truly unseen final check.
- **Classification thresholds are tuned per model** via F1-score on OOF predictions rather than using the default 0.5, since the target is imbalanced.
