# Bank Customer Churn Prediction Using Machine Learning

## Project Overview

This project builds a machine learning pipeline to predict whether a
bank customer will churn (`Exited = 1`) or remain with the bank
(`Exited = 0`).

The project covers exploratory data analysis (EDA), data preprocessing,
feature engineering, outlier treatment, class-imbalance handling with
SMOTE, hyperparameter optimization with Optuna, model training,
probability-threshold optimization, and final model selection using
out-of-fold (OOF) ROC-AUC.

## Dataset

The original dataset contains **10,000 customer records and 14
columns**.

### Original Features

  Feature             Description
  ------------------- ------------------------------------------
  `RowNumber`         Row identifier
  `CustomerId`        Customer identifier
  `Surname`           Customer surname
  `CreditScore`       Customer credit score
  `Geography`         Customer's country
  `Gender`            Customer gender
  `Age`               Customer age
  `Tenure`            Number of years with the bank
  `Balance`           Customer account balance
  `NumOfProducts`     Number of bank products used
  `HasCrCard`         Whether the customer has a credit card
  `IsActiveMember`    Whether the customer is an active member
  `EstimatedSalary`   Estimated customer salary
  `Exited`            Target variable indicating churn

`Exited` is the target variable: - `0` = Retained - `1` = Exited /
Churned

## Exploratory Data Analysis

The EDA includes: - Checking dataset dimensions and data types -
Checking missing values - Checking unique values - Checking duplicate
records - Examining the target-class distribution - Visualizing
categorical variables against `Exited` - Using boxplots to compare
numerical variables across churn classes - Inspecting potential
numerical outliers using the IQR method

The target variable is imbalanced, with approximately **79.6% retained
customers and 20.4% exited customers**. Therefore, accuracy alone is not
sufficient for evaluating model performance.

The EDA indicated that: - Germany and female customers show relatively
higher churn. - Inactive members have a noticeably higher proportion of
exits. - Age shows a noticeable relationship with churn. - Churned
customers tend to have slightly higher balances. - Credit score, tenure,
number of products, and estimated salary show more overlap between
retained and exited customers.

## Data Preprocessing

The following identifier/non-predictive columns were removed:

-   `RowNumber`
-   `CustomerId`
-   `Surname`

The categorical features used for preprocessing are: - `Geography` -
`Gender`

The remaining features are treated as numerical features.

### Encoding

Categorical variables are transformed using `OneHotEncoder` with:

-   `handle_unknown="ignore"`
-   `drop="first"` for Logistic Regression
-   No category dropping for the other model pipelines

### Scaling

Numerical variables are standardized using `StandardScaler`.

### Outlier Treatment

Potential outliers were identified using the Interquartile Range (IQR)
rule:

-   Lower bound = `Q1 - 1.5 × IQR`
-   Upper bound = `Q3 + 1.5 × IQR`

Instead of deleting observations, numerical values were capped at these
bounds. The target variable `Exited` was excluded from outlier
treatment.

## Feature Engineering

Three additional features were created:

### 1. BalanceSalaryRatio

``` text
BalanceSalaryRatio = Balance / EstimatedSalary
```

This represents the customer's balance relative to estimated salary.

### 2. TenureByAge

``` text
TenureByAge = Tenure / Age
```

This represents tenure relative to customer age.

### 3. CreditScoreGivenAge

``` text
CreditScoreGivenAge = CreditScore / Age
```

This provides a credit-score-to-age ratio.

The processed dataset contains **10,000 rows and 14 columns**, including
these three engineered features.

## Handling Class Imbalance

The training data contains a smaller proportion of churned customers. To
address this imbalance, **SMOTE (Synthetic Minority Over-sampling
Technique)** is applied inside each model pipeline.

SMOTE is applied only to the training folds/data through the pipeline,
preventing the test set from being artificially balanced.

## Train-Test Split

The data is split into:

-   **80% training data**
-   **20% test data**

`random_state=42` is used for reproducibility, and `stratify=y`
preserves the target-class proportions in both sets.

The test set contains **2,000 observations**.

## Model Development

Five classification approaches were evaluated:

1.  Logistic Regression
2.  Decision Tree
3.  Random Forest
4.  XGBoost
5.  Soft Voting Classifier

Each model uses preprocessing and SMOTE within an `imblearn` pipeline.

## Hyperparameter Optimization

**Optuna** is used for hyperparameter optimization.

The optimization uses: - TPE sampler - Median pruner - 5-fold
`StratifiedKFold` cross-validation - ROC-AUC as the optimization
objective - `random_state=42`

### Logistic Regression

Best configuration:

``` text
solver_penalty = saga_l1
C = 0.018913128492468394
```

Best CV ROC-AUC:

``` text
0.7738
```

### Decision Tree

Best configuration:

``` text
max_depth = 7
min_samples_split = 10
min_samples_leaf = 36
criterion = gini
max_features = None
```

Best CV ROC-AUC:

``` text
0.8380
```

### Random Forest

Best configuration:

``` text
n_estimators = 400
max_depth = 25
min_samples_split = 13
min_samples_leaf = 12
max_features = sqrt
criterion = entropy
```

Best CV ROC-AUC:

``` text
0.8537
```

### XGBoost

Best configuration:

``` text
n_estimators = 250
max_depth = 5
learning_rate = 0.0327818765
subsample = 0.5697469303
colsample_bytree = 0.6460723243
min_child_weight = 6
gamma = 2.2803499211
reg_alpha = 0.1165691561
reg_lambda = 6.267062696e-07
tree_method = hist
```

Best CV ROC-AUC:

``` text
0.8625
```

## Threshold Optimization

Instead of automatically using a probability threshold of `0.50`,
thresholds from **0.05 to 0.95** were evaluated.

Out-of-fold predictions from the training data were used to select the
threshold that maximized F1-score.

  Model                   Optimal Threshold   OOF F1
  --------------------- ------------------- --------
  Logistic Regression                  0.57   0.5062
  Decision Tree                        0.63   0.5919
  Random Forest                        0.49   0.6122
  XGBoost                              0.43   0.6260
  Voting Classifier                    0.54   0.6241

## Model Selection

The final model was selected using **OOF ROC-AUC from the training data
only**, rather than selecting a model based on test-set performance.

  Model                   OOF ROC-AUC   OOF Average Precision   Threshold
  --------------------- ------------- ----------------------- -----------
  XGBoost                      0.8619                  0.6916        0.43
  Voting Classifier            0.8566                  0.6699        0.54
  Random Forest                0.8532                  0.6538        0.49
  Decision Tree                0.8383                  0.6402        0.63
  Logistic Regression          0.7734                  0.5000        0.57

Based on OOF ROC-AUC, **XGBoost** was selected as the final model.

## Final Test Results

The final XGBoost model was evaluated on the unseen test set using the
optimized threshold of **0.43**.

  Metric                XGBoost
  ------------------- ---------
  Accuracy               0.8430
  Precision              0.6009
  Recall                 0.6806
  F1 Score               0.6382
  ROC-AUC                0.8640
  Average Precision      0.7106

### Confusion Matrix

``` text
[[1409, 184],
 [ 130, 277]]
```

Interpretation:

-   1,409 retained customers were correctly classified as retained.
-   277 exited customers were correctly classified as exited.
-   184 retained customers were incorrectly classified as exited.
-   130 exited customers were incorrectly classified as retained.

## Final Model Comparison

  -----------------------------------------------------------------------------------------
  Model          Threshold   Accuracy   Precision    Recall        F1   ROC-AUC        Avg.
                                                                                  Precision
  ------------ ----------- ---------- ----------- --------- --------- --------- -----------
  Logistic            0.57     0.7590      0.4339    0.6044    0.5051    0.7823      0.5054
  Regression                                                                    

  Decision            0.63     0.8400      0.6107    0.5897    0.6000    0.8403      0.6512
  Tree                                                                          

  Random              0.49     0.8365      0.5877    0.6585    0.6211    0.8526      0.6656
  Forest                                                                        

  XGBoost             0.43     0.8430      0.6009    0.6806    0.6382    0.8640      0.7106

  Voting              0.54     0.8420      0.6086    0.6265    0.6174    0.8628      0.6881
  Classifier                                                                    
  -----------------------------------------------------------------------------------------

XGBoost achieved the highest test ROC-AUC, recall, F1-score, and average
precision among the evaluated models in the recorded results.

## Visualizations

The notebooks include visualizations for: - Customer churn
distribution - Churn by geography - Churn by gender - Churn by
credit-card ownership - Churn by active-member status - Numerical
feature distributions by churn status - Engineered-feature
distributions - Training class distribution before SMOTE - Training
class distribution after SMOTE - Confusion matrix - ROC curves -
Precision-Recall curve - Probability threshold versus F1-score

## Project Workflow

``` text
Original Dataset
      |
      v
Exploratory Data Analysis
      |
      v
Remove RowNumber, CustomerId, Surname
      |
      v
Feature Engineering
      |
      v
IQR-Based Outlier Capping
      |
      v
Train-Test Split (80/20)
      |
      v
Preprocessing
  |             |
  v             v
One-Hot       Standard
Encoding      Scaling
  \             /
   \           /
      v       v
     SMOTE
      |
      v
Model Training + Optuna
      |
      v
OOF Threshold Optimization
      |
      v
OOF ROC-AUC Model Selection
      |
      v
Final Test Evaluation
      |
      v
XGBoost
```

## Project Files

``` text
.
├── Churn_Modelling.csv
├── Processed Churn_Modelling.csv
├── EDA & Preprocessing.ipynb
├── Preprocessing_Training_models.ipynb
└── README.md
```

## Technologies and Libraries

-   Python
-   Pandas
-   NumPy
-   Matplotlib
-   Seaborn
-   Scikit-learn
-   Imbalanced-learn
-   XGBoost
-   Optuna

## Reproducibility

The experiments use:

``` python
RANDOM_STATE = 42
```

The same random state is used for the train-test split, SMOTE,
cross-validation, and model configurations where applicable.

## Conclusion

The project demonstrates an end-to-end machine learning workflow for
bank customer churn prediction. After preprocessing, feature
engineering, SMOTE-based class balancing, Optuna hyperparameter
optimization, and threshold tuning, **XGBoost** was selected using
training-data OOF ROC-AUC and achieved a **test ROC-AUC of 0.8640** with
an **F1-score of 0.6382** at the optimized threshold of **0.43**.

The project emphasizes evaluating the minority churn class using
precision, recall, F1-score, ROC-AUC, and average precision rather than
relying only on accuracy.
