# Credit Risk & Loan Default Prediction

A production-grade machine learning project predicting the likelihood of a loan applicant defaulting (`loan_status = 1`) on their loan. The implementation leverages a simulated credit bureau dataset containing 32,581 applicant records with demographic, financial, and loan-specific features.

The repository includes a fully executed, self-contained Jupyter Notebook (`credit_risk_prediction.ipynb`) that handles the entire pipeline—from data cleaning and feature pipelines to class imbalance correction, multi-model evaluation, and applicant scoring.

---

## Key Features

1. **Exploratory Data Analysis (EDA)**: Countplots of target variable showing class imbalance (~22% default rate), distributions of numerical profiles (income, loan amount, percentage of income), and bar charts analyzing default rates across categorical groups (home ownership type, loan intent, and credit grade).
2. **Leakage-Free Preprocessing**: 
   - Row-level outliers are removed (such as unrealistic ages and employment durations).
   - Missing values are imputed using training statistics to prevent data leakage.
   - Job/Credit Grade-based imputation is applied: missing loan interest rates are imputed with the median interest rate **grouped by loan grade** (A-G), which yields far more accurate and realistic rates than global mean/median imputation.
3. **Robust Preprocessing Pipeline**: A scikit-learn `ColumnTransformer` handles:
   - Numerical Scaling: `StandardScaler`
   - Categorical Encoding (Nominal): `OneHotEncoder(drop='first', handle_unknown='ignore')`
   - Ordinal Encoding (Hierarchical): `OrdinalEncoder` mapping credit grade A-G to values 0-6.
4. **Imbalance Correction**: Since defaults are a minority class, we implement and compare three separate correction mechanisms:
   - **SMOTE** (Synthetic Minority Over-sampling Technique) inside an imbalanced-learn `Pipeline` (ensuring over-sampling is only applied to the training fold).
   - **Class Weights** inside a Random Forest Classifier.
   - **`scale_pos_weight`** weight adjustment inside an XGBoost Classifier.
5. **Model Comparisons**: We train and compare Logistic Regression, Random Forest, and XGBoost across Accuracy, Precision, Recall, F1-Score, and ROC-AUC metrics.
6. **Inference Pipeline**: A clean, wrapper scoring function that takes a raw applicant profile dictionary, executes the preprocessing, and outputs a formatted risk assessment decision (Approved/Rejected) and the default probability.

---

## Model Performance Summary

Models were trained on an 80% split and validated on a 20% test split:

| Model | Imbalance Technique | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | SMOTE | 79.44% | 51.48% | 78.75% | 62.26% | 0.8674 |
| **Random Forest** | Class Weights | **93.78%** | **97.55%** | 72.97% | **83.49%** | 0.9410 |
| **XGBoost Classifier** | `scale_pos_weight` | 92.35% | 83.74% | **80.00%** | 81.83% | **0.9488** |

### Key Takeaways:
* **Recall vs. Precision**: For credit scoring, missing a potential default (false negative) is typically much costlier than rejecting a creditworthy borrower (false positive). **XGBoost Classifier** is the recommended model because it maximizes **Recall (80.00%)** while retaining an excellent **ROC-AUC (94.88%)** and keeping Precision high (**83.74%**), outperforming Logistic Regression's low Precision (51.48%).
* **Risk Selectivity**: If the bank's strategy is to minimize false alarms (highest confidence in default predictions), the **Random Forest** model is preferred due to its **97.55% Precision**.

---

## Predictive Scoring Example

The underwriting utility takes raw applicant data:

```python
low_risk_applicant = {
    'person_age': 32,
    'person_income': 95000,
    'person_home_ownership': 'MORTGAGE',
    'person_emp_length': 8.0,
    'loan_intent': 'VENTURE',
    'loan_grade': 'A',
    'loan_amnt': 12000,
    'loan_int_rate': 6.5,
    'loan_percent_income': 0.12,
    'cb_person_default_on_file': 'N',
    'cb_person_cred_hist_length': 10
}
```

Running it through the XGBoost underwriting model yields:
```
==================================================
         CREDIT UNDERWRITING INFECT ASSESSMENT       
==================================================
Person Age                    : 32
Person Income                 : 95000
Person Home Ownership         : MORTGAGE
Person Emp Length             : 8.0
Loan Intent                   : VENTURE
Loan Grade                    : A
Loan Amnt                     : 12000
Loan Int Rate                 : 6.5
Loan Percent Income           : 0.12
Cb Person Default On File     : N
Cb Person Cred Hist Length    : 10
--------------------------------------------------
Underwriting Outcome          : APPROVED (Low Default Risk)
Default Probability Estimate   : 0.00%
==================================================
```

---

## Setup & Running Instructions

### Prerequisites
Make sure Python 3.10+ is installed along with the required libraries. You can install all dependencies via pip:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn notebook
```

### Run the Notebook
Launch your Jupyter client from the root folder:

```bash
jupyter notebook
```

Open `credit_risk_prediction.ipynb` in the browser or VS Code. The notebook has been pre-executed, so you will see all code cell outputs, metrics tables, and visualizations (ROC Curves, Feature Importances, EDA plots) immediately. You can re-run all cells to verify or experiment with other configurations.
