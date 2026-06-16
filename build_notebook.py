import json
import os

def create_notebook():
    notebook = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.11"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

    # Add Cell 1: Introduction (Markdown)
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Credit Risk & Loan Default Prediction\n",
            "\n",
            "This project predicts whether a loan applicant will default (`loan_status` = 1) based on credit bureau profile data such as age, income, and loan amount. We clean the dataset, set up preprocessing pipelines, handle target class imbalance, and compare Logistic Regression, Random Forest, and XGBoost models."
        ]
    })

    # Add Cell 2: Setup and Imports (Code)
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import requests\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "\n",
            "from sklearn.model_selection import train_test_split\n",
            "from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder\n",
            "from sklearn.compose import ColumnTransformer\n",
            "from sklearn.linear_model import LogisticRegression\n",
            "from sklearn.ensemble import RandomForestClassifier\n",
            "from xgboost import XGBClassifier\n",
            "\n",
            "from imblearn.over_sampling import SMOTE\n",
            "from imblearn.pipeline import Pipeline as ImbPipeline\n",
            "from sklearn.pipeline import Pipeline as SkPipeline\n",
            "\n",
            "from sklearn.metrics import (\n",
            "    accuracy_score, precision_score, recall_score, f1_score,\n",
            "    roc_auc_score, roc_curve, classification_report, confusion_matrix\n",
            ")\n",
            "\n",
            "# Visual theme settings for high-end aesthetic\n",
            "sns.set_theme(style=\"whitegrid\")\n",
            "plt.rcParams.update({\n",
            "    'font.size': 11,\n",
            "    'axes.labelsize': 12,\n",
            "    'axes.titlesize': 14,\n",
            "    'xtick.labelsize': 10,\n",
            "    'ytick.labelsize': 10,\n",
            "    'figure.titlesize': 16,\n",
            "    'figure.dpi': 120\n",
            "})\n",
            "print(\"Setup completed successfully.\")"
        ]
    })

    # Add Cell 3: Data Sourcing (Markdown)
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 1: Loading the Dataset\n",
            "First, let's load the data. I'm downloading the Credit Risk dataset directly from a GitHub URL where the Kaggle dataset is hosted. I'll download it and save it in a folder called 'data' so it loads quickly next time."
        ]
    })

    # Add Cell 4: Data Sourcing (Code)
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "os.makedirs('data', exist_ok=True)\n",
            "data_path = 'data/credit_risk_dataset.csv'\n",
            "url = \"https://raw.githubusercontent.com/PhilChodrow/ml-notes/main/data/credit-risk/credit_risk_dataset.csv\"\n",
            "\n",
            "if not os.path.exists(data_path):\n",
            "    print(\"Downloading credit risk dataset...\")\n",
            "    response = requests.get(url)\n",
            "    with open(data_path, 'wb') as f:\n",
            "        f.write(response.content)\n",
            "    print(\"Download completed.\")\n",
            "else:\n",
            "    print(\"Dataset located in local cache.\")\n",
            "\n",
            "df = pd.read_csv(data_path)\n",
            "print(f\"DataFrame Dimensions: {df.shape[0]} rows, {df.shape[1]} columns\")\n",
            "display(df.head())"
        ]
    })

    # Add Cell 5: EDA - Markdown (Markdown)
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 2: Exploratory Data Analysis (EDA)\n",
            "Now let's explore our dataset! I want to check how many defaults we have in the data (to see how bad the class imbalance is). I will also plot histograms of applicant income and loan amounts, and see how default rates change depending on home ownership status, the purpose of the loan, and the credit grade."
        ]
    })

    # Add Cell 6: EDA - Class Distribution & Missing Values (Code)
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print(\"--- Data Types and Missing Counts ---\")\n",
            "print(df.info())\n",
            "\n",
            "print(\"\\n--- Missing Value Proportions ---\")\n",
            "missing_counts = df.isnull().sum()\n",
            "missing_percent = 100 * missing_counts / len(df)\n",
            "missing_table = pd.DataFrame({\n",
            "    'Missing Count': missing_counts,\n",
            "    'Percentage (%)': missing_percent\n",
            "})\n",
            "display(missing_table[missing_table['Missing Count'] > 0])\n",
            "\n",
            "print(\"\\n--- Target Variable Distribution (loan_status) ---\")\n",
            "target_counts = df['loan_status'].value_counts()\n",
            "target_percent = df['loan_status'].value_counts(normalize=True) * 100\n",
            "target_table = pd.DataFrame({\n",
            "    'Count': target_counts,\n",
            "    'Percentage (%)': target_percent\n",
            "})\n",
            "target_table.index = ['No Default (0)', 'Default (1)']\n",
            "display(target_table)"
        ]
    })

    # Add Cell 7: EDA - Distributions Visualizations (Code)
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "fig, axes = plt.subplots(2, 2, figsize=(15, 12))\n",
            "\n",
            "# 1. Target count plot\n",
            "sns.countplot(x='loan_status', data=df, ax=axes[0, 0], palette='viridis', hue='loan_status', legend=False)\n",
            "axes[0, 0].set_title('Distribution of Loan Defaults')\n",
            "axes[0, 0].set_xticklabels(['No Default (0)', 'Default (1)'])\n",
            "axes[0, 0].set_xlabel('Loan Status')\n",
            "axes[0, 0].set_ylabel('Number of Applicants')\n",
            "\n",
            "# 2. Income distribution (excluding extreme outliers for visual clarity)\n",
            "income_99pct = np.percentile(df['person_income'], 99)\n",
            "sns.histplot(x='person_income', data=df[df['person_income'] <= income_99pct], kde=True, ax=axes[0, 1], color='#2b5c8f', bins=30)\n",
            "axes[0, 1].set_title('Income Distribution (Up to 99th Percentile)')\n",
            "axes[0, 1].set_xlabel('Annual Income ($)')\n",
            "axes[0, 1].set_ylabel('Density')\n",
            "\n",
            "# 3. Loan amount distribution\n",
            "sns.histplot(x='loan_amnt', data=df, kde=True, ax=axes[1, 0], color='#d95f02', bins=30)\n",
            "axes[1, 0].set_title('Loan Amount Distribution')\n",
            "axes[1, 0].set_xlabel('Loan Amount ($)')\n",
            "axes[1, 0].set_ylabel('Density')\n",
            "\n",
            "# 4. Loan % of Income distribution\n",
            "sns.histplot(x='loan_percent_income', data=df, kde=True, ax=axes[1, 1], color='#7570b3', bins=30)\n",
            "axes[1, 1].set_title('Loan as % of Annual Income')\n",
            "axes[1, 1].set_xlabel('Ratio')\n",
            "axes[1, 1].set_ylabel('Density')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    })

    # Add Cell 8: EDA - Categorical Analysis (Code)
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "fig, axes = plt.subplots(3, 1, figsize=(11, 15))\n",
            "\n",
            "# 1. Default Rate by Home Ownership\n",
            "home_def = df.groupby('person_home_ownership', observed=False)['loan_status'].mean().reset_index().sort_values('loan_status')\n",
            "sns.barplot(x='person_home_ownership', y='loan_status', data=home_def, ax=axes[0], palette='Blues_d', hue='person_home_ownership', legend=False)\n",
            "axes[0].set_title('Default Rate by Home Ownership')\n",
            "axes[0].set_ylabel('Default Proportion')\n",
            "axes[0].set_xlabel('Home Ownership')\n",
            "\n",
            "# 2. Default Rate by Loan Intent\n",
            "intent_def = df.groupby('loan_intent', observed=False)['loan_status'].mean().reset_index().sort_values('loan_status')\n",
            "sns.barplot(x='loan_intent', y='loan_status', data=intent_def, ax=axes[1], palette='Oranges_d', hue='loan_intent', legend=False)\n",
            "axes[1].set_title('Default Rate by Loan Intent')\n",
            "axes[1].set_ylabel('Default Proportion')\n",
            "axes[1].set_xlabel('Loan Purpose')\n",
            "\n",
            "# 3. Default Rate by Loan Grade\n",
            "grade_def = df.groupby('loan_grade', observed=False)['loan_status'].mean().reset_index().sort_values('loan_grade')\n",
            "sns.barplot(x='loan_grade', y='loan_status', data=grade_def, ax=axes[2], palette='Reds_d', hue='loan_grade', legend=False)\n",
            "axes[2].set_title('Default Rate by Loan Grade')\n",
            "axes[2].set_ylabel('Default Proportion')\n",
            "axes[2].set_xlabel('Loan Grade')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    })

    # Add Cell 9: Data Cleaning - Markdown (Markdown)
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 3: Data Cleaning and Outliers\n",
            "\n",
            "### Outliers in the Data:\n",
            "- I checked the data and found some weird values. For example, some people have an age of 144 or 123, and some people have worked for 123 years! That's impossible, so I will filter them out (age <= 100, employment length <= 60, and employment length must make sense for their age—assuming people don't start working before age 14).\n",
            "\n",
            "### Imputing Missing Values:\n",
            "- For `person_emp_length` (employment length), I will fill missing values with the median value of the training set.\n",
            "- For `loan_int_rate` (interest rate), interest rates are strongly related to the credit grade (A, B, C, D...). Instead of just using a single overall average to fill missing rates, I'll calculate the median interest rate for each grade on the training set, and use those to impute the missing values. This prevents data leakage and makes much more sense!"
        ]
    })

    # Add Cell 10: Data Cleaning & Train/Test Split (Code)
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 1. Clean outliers\n",
            "print(f\"Initial data shape: {df.shape}\")\n",
            "df_cleaned = df[df['person_age'] <= 100].copy()\n",
            "df_cleaned = df_cleaned[df_cleaned['person_emp_length'] <= 60]\n",
            "df_cleaned = df_cleaned[df_cleaned['person_emp_length'] <= (df_cleaned['person_age'] - 14)]\n",
            "print(f\"Shape after cleaning outliers: {df_cleaned.shape}\")\n",
            "\n",
            "# 2. Separate Features and Target\n",
            "X = df_cleaned.drop(columns=['loan_status'])\n",
            "y = df_cleaned['loan_status']\n",
            "\n",
            "# 3. Split data before computing imputations to prevent leakage\n",
            "X_train, X_test, y_train, y_test = train_test_split(\n",
            "    X, y, test_size=0.2, random_state=42, stratify=y\n",
            ")\n",
            "print(f\"Training set shape: {X_train.shape}\")\n",
            "print(f\"Testing set shape: {X_test.shape}\")\n",
            "\n",
            "# 4. Fit imputations on Train set only\n",
            "emp_length_median_train = X_train['person_emp_length'].median()\n",
            "grade_int_medians_train = X_train.groupby('loan_grade')['loan_int_rate'].median().to_dict()\n",
            "global_int_median_train = X_train['loan_int_rate'].median() # Fallback\n",
            "\n",
            "def apply_imputations(df_to_impute):\n",
            "    df_out = df_to_impute.copy()\n",
            "    # Fill employment length\n",
            "    df_out['person_emp_length'] = df_out['person_emp_length'].fillna(emp_length_median_train)\n",
            "    # Fill interest rate by grade mapping\n",
            "    grade_rates = df_out['loan_grade'].map(grade_int_medians_train).fillna(global_int_median_train)\n",
            "    df_out['loan_int_rate'] = df_out['loan_int_rate'].fillna(grade_rates)\n",
            "    return df_out\n",
            "\n",
            "X_train_imputed = apply_imputations(X_train)\n",
            "X_test_imputed = apply_imputations(X_test)\n",
            "\n",
            "print(f\"\\nRemaining nulls in Train: {X_train_imputed.isnull().sum().sum()}\")\n",
            "print(f\"Remaining nulls in Test: {X_test_imputed.isnull().sum().sum()}\")"
        ]
    })

    # Add Cell 11: Feature Pipelines - Markdown (Markdown)
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 4: Building a Preprocessing Pipeline\n",
            "I will set up a `ColumnTransformer` to handle the data preprocessing. This makes sure all columns are preprocessed and scaled correctly before we train our models:\n",
            "1. **Numerical Features**: Scaled using `StandardScaler` (this is very important for Logistic Regression, though tree models don't strictly need it).\n",
            "2. **Categorical Features**: Encoded using `OneHotEncoder(drop='first')` for columns like home ownership status and loan intent.\n",
            "3. **Ordinal Features (`loan_grade`)**: Since credit grades (A, B, C, D, E, F, G) have a natural order (A is safest, G is highest risk), I will use `OrdinalEncoder` to map them to numbers (0 to 6) so the models can understand the hierarchy."
        ]
    })

    # Add Cell 12: Pipeline Definition (Code)
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "numeric_cols = [\n",
            "    'person_age', 'person_income', 'person_emp_length', \n",
            "    'loan_amnt', 'loan_int_rate', 'loan_percent_income', \n",
            "    'cb_person_cred_hist_length'\n",
            "]\n",
            "categorical_cols = ['person_home_ownership', 'loan_intent', 'cb_person_default_on_file']\n",
            "ordinal_cols = ['loan_grade']\n",
            "\n",
            "# Define Preprocessing Pipeline\n",
            "preprocessor = ColumnTransformer(\n",
            "    transformers=[\n",
            "        ('num', StandardScaler(), numeric_cols),\n",
            "        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols),\n",
            "        ('ord', OrdinalEncoder(\n",
            "            categories=[['A', 'B', 'C', 'D', 'E', 'F', 'G']],\n",
            "            handle_unknown='use_encoded_value',\n",
            "            unknown_value=-1\n",
            "        ), ordinal_cols)\n",
            "    ]\n",
            ")\n",
            "print(\"Preprocessing ColumnTransformer built successfully.\")"
        ]
    })

    # Add Cell 13: Modeling - Markdown (Markdown)
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 5: Training Models and Handling Imbalance\n",
            "\n",
            "Since only about 22% of applicants in our training set actually default, the dataset is imbalanced. If we don't address this, the model might just predict 'No Default' for everyone and get ~78% accuracy. I will train three models and try three different techniques to handle this class imbalance:\n",
            "\n",
            "1. **Logistic Regression with SMOTE**: I will use SMOTE to oversample defaults. I'm using `imblearn.pipeline.Pipeline` to make sure SMOTE is only applied on training folds during fitting, so we don't leak information from our validation data.\n",
            "2. **Random Forest with Class Weights**: I'll set `class_weight='balanced'` to tell Random Forest to penalize mistakes on the default class more heavily.\n",
            "3. **XGBoost Classifier with scale_pos_weight**: I will set `scale_pos_weight` based on the ratio of non-defaults to defaults in our training split so the model balances the loss function dynamically."
        ]
    })

    # Add Cell 14: Modeling Code (Code)
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Compute scale_pos_weight dynamically for XGBoost\n",
            "neg_count = (y_train == 0).sum()\n",
            "pos_count = (y_train == 1).sum()\n",
            "ratio_weight = neg_count / pos_count\n",
            "print(f\"Target class balance: {neg_count} non-defaults, {pos_count} defaults\")\n",
            "print(f\"XGBoost scale_pos_weight: {ratio_weight:.3f}\")\n",
            "\n",
            "# 1. Logistic Regression Pipeline with SMOTE\n",
            "lr_model = ImbPipeline([\n",
            "    ('preprocessor', preprocessor),\n",
            "    ('smote', SMOTE(random_state=42)),\n",
            "    ('classifier', LogisticRegression(max_iter=1000, random_state=42))\n",
            "])\n",
            "\n",
            "# 2. Random Forest Pipeline with Class Weights\n",
            "rf_model = SkPipeline([\n",
            "    ('preprocessor', preprocessor),\n",
            "    ('classifier', RandomForestClassifier(class_weight='balanced', random_state=42, n_estimators=100, n_jobs=-1))\n",
            "])\n",
            "\n",
            "# 3. XGBoost Pipeline with scale_pos_weight\n",
            "xgb_model = SkPipeline([\n",
            "    ('preprocessor', preprocessor),\n",
            "    ('classifier', XGBClassifier(\n",
            "        scale_pos_weight=ratio_weight,\n",
            "        random_state=42,\n",
            "        eval_metric='logloss',\n",
            "        n_jobs=-1\n",
            "    ))\n",
            "])\n",
            "\n",
            "models = {\n",
            "    'Logistic Regression': lr_model,\n",
            "    'Random Forest': rf_model,\n",
            "    'XGBoost': xgb_model\n",
            "}\n",
            "\n",
            "# Fit all models\n",
            "for name, pipeline in models.items():\n",
            "    print(f\"Training {name}...\")\n",
            "    pipeline.fit(X_train_imputed, y_train)\n",
            "print(\"All models trained successfully.\")"
        ]
    })

    # Add Cell 15: Evaluation - Markdown (Markdown)
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 6: Model Evaluation on Test Data\n",
            "Now I will evaluate the models on the test split. In credit risk, **Recall** is very important because the bank wants to catch as many defaults as possible, even if it means some false alarms (predicting default when they won't). I'll print the classification reports and look at Accuracy, Precision, Recall, F1, and the ROC-AUC score."
        ]
    })

    # Add Cell 16: Evaluation Table (Code)
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "evaluation_results = []\n",
            "predictions_probs = {}\n",
            "\n",
            "for name, pipeline in models.items():\n",
            "    y_pred = pipeline.predict(X_test_imputed)\n",
            "    y_prob = pipeline.predict_proba(X_test_imputed)[:, 1]\n",
            "    predictions_probs[name] = y_prob\n",
            "    \n",
            "    # Calculate metrics\n",
            "    accuracy = accuracy_score(y_test, y_pred)\n",
            "    precision = precision_score(y_test, y_pred)\n",
            "    recall = recall_score(y_test, y_pred)\n",
            "    f1 = f1_score(y_test, y_pred)\n",
            "    auc = roc_auc_score(y_test, y_prob)\n",
            "    \n",
            "    evaluation_results.append({\n",
            "        'Model': name,\n",
            "        'Accuracy': accuracy,\n",
            "        'Precision': precision,\n",
            "        'Recall': recall,\n",
            "        'F1-Score': f1,\n",
            "        'ROC-AUC': auc\n",
            "    })\n",
            "    \n",
            "    print(f\"=== Classification Report for {name} ===\")\n",
            "    print(classification_report(y_test, y_pred))\n",
            "    print(\"=\"*50 + \"\\n\")\n",
            "\n",
            "results_df = pd.DataFrame(evaluation_results)\n",
            "print(\"Comparative Performance Metrics Table:\")\n",
            "display(results_df.style.highlight_max(\n",
            "    subset=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'], \n",
            "    color='#ccebc5', \n",
            "    axis=0\n",
            "))"
        ]
    })

    # Add Cell 17: ROC Curve Plot (Code)
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plt.figure(figsize=(10, 8))\n",
            "\n",
            "for name, y_prob in predictions_probs.items():\n",
            "    fpr, tpr, _ = roc_curve(y_test, y_prob)\n",
            "    auc_val = roc_auc_score(y_test, y_prob)\n",
            "    plt.plot(fpr, tpr, label=f\"{name} (AUC = {auc_val:.4f})\", linewidth=2)\n",
            "\n",
            "plt.plot([0, 1], [0, 1], 'k--', label='Baseline / Random Guess (AUC = 0.5000)', linewidth=1.5)\n",
            "plt.xlim([0.0, 1.0])\n",
            "plt.ylim([0.0, 1.05])\n",
            "plt.xlabel('False Positive Rate (FPR)')\n",
            "plt.ylabel('True Positive Rate (TPR)')\n",
            "plt.title('ROC Curves Comparison')\n",
            "plt.legend(loc=\"lower right\")\n",
            "plt.show()"
        ]
    })

    # Add Cell 18: Feature Importance Analysis (Markdown)
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 7: Feature Importance Analysis\n",
            "Let's see what features are most important for our models! \n",
            "- For **Logistic Regression**, I'll check the size of the coefficients (since features are standardized, larger absolute coefficients mean they have a bigger impact).\n",
            "- For **Random Forest** and **XGBoost**, I'll plot the feature importances to see which columns were used most to split the decision trees."
        ]
    })

    # Add Cell 19: Feature Importance Plot (Code)
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Retrieve features names out from the preprocessor\n",
            "preprocessor_fitted = models['Random Forest'].named_steps['preprocessor']\n",
            "raw_feature_names = preprocessor_fitted.get_feature_names_out()\n",
            "\n",
            "# Clean feature names for clean visual presentation (remove transformer prefixes like 'num__')\n",
            "clean_feature_names = [f.split('__')[1] if '__' in f else f for f in raw_feature_names]\n",
            "\n",
            "# 1. Logistic Regression Coefficients\n",
            "lr_coefs = models['Logistic Regression'].named_steps['classifier'].coef_[0]\n",
            "lr_coef_df = pd.DataFrame({'Feature': clean_feature_names, 'Coef': lr_coefs})\n",
            "lr_coef_df['AbsCoef'] = lr_coef_df['Coef'].abs()\n",
            "lr_coef_df = lr_coef_df.sort_values('AbsCoef', ascending=False).head(10)\n",
            "\n",
            "# 2. Random Forest Importance\n",
            "rf_importances = models['Random Forest'].named_steps['classifier'].feature_importances_\n",
            "rf_imp_df = pd.DataFrame({'Feature': clean_feature_names, 'Importance': rf_importances})\n",
            "rf_imp_df = rf_imp_df.sort_values('Importance', ascending=False).head(10)\n",
            "\n",
            "# 3. XGBoost Importance\n",
            "xgb_importances = models['XGBoost'].named_steps['classifier'].feature_importances_\n",
            "xgb_imp_df = pd.DataFrame({'Feature': clean_feature_names, 'Importance': xgb_importances})\n",
            "xgb_imp_df = xgb_imp_df.sort_values('Importance', ascending=False).head(10)\n",
            "\n",
            "# Plot side by side\n",
            "fig, axes = plt.subplots(3, 1, figsize=(12, 18))\n",
            "\n",
            "sns.barplot(x='Coef', y='Feature', data=lr_coef_df, ax=axes[0], palette='coolwarm', hue='Feature', legend=False)\n",
            "axes[0].set_title('Top 10 Feature Coefficients - Logistic Regression')\n",
            "axes[0].set_xlabel('Coefficient Value')\n",
            "axes[0].set_ylabel('Features')\n",
            "\n",
            "sns.barplot(x='Importance', y='Feature', data=rf_imp_df, ax=axes[1], palette='viridis', hue='Feature', legend=False)\n",
            "axes[1].set_title('Top 10 Feature Importances - Random Forest')\n",
            "axes[1].set_xlabel('Importance Score')\n",
            "axes[1].set_ylabel('Features')\n",
            "\n",
            "sns.barplot(x='Importance', y='Feature', data=xgb_imp_df, ax=axes[2], palette='magma', hue='Feature', legend=False)\n",
            "axes[2].set_title('Top 10 Feature Importances - XGBoost')\n",
            "axes[2].set_xlabel('Importance Score')\n",
            "axes[2].set_ylabel('Features')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    })

    # Add Cell 20: Scoring - Markdown (Markdown)
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 8: Predicting Risk for New Applicants\n",
            "Finally, I'll write a Python function that takes a new applicant's profile (as a dictionary), puts it into a Pandas DataFrame, and passes it through the trained pipeline to predict their probability of default and give an approval decision."
        ]
    })

    # Add Cell 21: Inference pipeline function & predictions (Code)
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def score_applicant(applicant_data, pipeline_model):\n",
            "    \"\"\"\n",
            "    Applies preprocessing and predicts credit default class and risk probability.\n",
            "    \"\"\"\n",
            "    df_appl = pd.DataFrame([applicant_data])\n",
            "    pred_class = pipeline_model.predict(df_appl)[0]\n",
            "    pred_prob = pipeline_model.predict_proba(df_appl)[0, 1]\n",
            "    \n",
            "    status = \"REJECTED (High Default Risk)\" if pred_class == 1 else \"APPROVED (Low Default Risk)\"\n",
            "    text_color = \"\\033[91m\" if pred_class == 1 else \"\\033[92m\"\n",
            "    reset_color = \"\\033[0m\"\n",
            "    \n",
            "    print(\"=\"*50)\n",
            "    print(\"         CREDIT UNDERWRITING INFECT ASSESSMENT       \")\n",
            "    print(\"=\"*50)\n",
            "    for feature, val in applicant_data.items():\n",
            "        feat_name = feature.replace('_', ' ').title()\n",
            "        print(f\"{feat_name:<30}: {val}\")\n",
            "    print(\"-\"*50)\n",
            "    print(f\"Underwriting Outcome          : {text_color}{status}{reset_color}\")\n",
            "    print(f\"Default Probability Estimate   : {pred_prob:.2%}\")\n",
            "    print(\"=\"*50)\n",
            "    return pred_class, pred_prob\n",
            "\n",
            "# 1. High creditworthiness applicant\n",
            "applicant_a = {\n",
            "    'person_age': 32,\n",
            "    'person_income': 95000,\n",
            "    'person_home_ownership': 'MORTGAGE',\n",
            "    'person_emp_length': 8.0,\n",
            "    'loan_intent': 'VENTURE',\n",
            "    'loan_grade': 'A',\n",
            "    'loan_amnt': 12000,\n",
            "    'loan_int_rate': 6.5,\n",
            "    'loan_percent_income': 0.12,\n",
            "    'cb_person_default_on_file': 'N',\n",
            "    'cb_person_cred_hist_length': 10\n",
            "}\n",
            "\n",
            "# 2. Risky credit profile applicant\n",
            "applicant_b = {\n",
            "    'person_age': 22,\n",
            "    'person_income': 30000,\n",
            "    'person_home_ownership': 'RENT',\n",
            "    'person_emp_length': 1.0,\n",
            "    'loan_intent': 'PERSONAL',\n",
            "    'loan_grade': 'E',\n",
            "    'loan_amnt': 18000,\n",
            "    'loan_int_rate': 16.5,\n",
            "    'loan_percent_income': 0.60,\n",
            "    'cb_person_default_on_file': 'Y',\n",
            "    'cb_person_cred_hist_length': 2\n",
            "}\n",
            "\n",
            "print(\"Testing Underwriting Scoring with the XGBoost Pipeline:\\n\")\n",
            "score_applicant(applicant_a, models['XGBoost'])\n",
            "print(\"\\n\")\n",
            "score_applicant(applicant_b, models['XGBoost'])"
        ]
    })

    # Save to file
    notebook_file = os.path.join(r"d:\github\Credit Risk  Loan Default Prediction", "credit_risk_prediction.ipynb")
    with open(notebook_file, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1)
    print(f"Jupyter Notebook successfully written to {notebook_file}")

if __name__ == "__main__":
    create_notebook()
