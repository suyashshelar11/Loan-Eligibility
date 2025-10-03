# Loan Eligibility Prediction 🏦

This project focuses on predicting loan eligibility (`Loan_Status`) based on various applicant and loan features. It utilizes multiple classification algorithms—**Logistic Regression**, **Decision Tree**, **Random Forest**, and **Gaussian Naive Bayes**—to compare their effectiveness on the dataset.

## 💾 Data Description

The analysis uses the `loan-train.csv` dataset, with the target variable being the binary `Loan_Status`.

### Target Variable
* **`Loan_Status`**: The prediction target, mapped as:
    * `Y` (Yes) $\rightarrow$ **1** (Loan Approved)
    * `N` (No) $\rightarrow$ **0** (Loan Rejected)

***

## 🛠️ Methodology Summary

The machine learning pipeline involved several key stages:

### 1. Data Preprocessing
* **Missing Value Imputation**: Missing values in categorical features (e.g., `Gender`, `Married`, `Credit_History`) were imputed using the **mode**. Missing `LoanAmount` values were filled using the **median**.
* **Feature Engineering**:
    * A new feature, **`Total_Income`**, was created by summing `ApplicantIncome` and `CoapplicantIncome`.
    * Log transformations (**`LoanAmount_log`** and **`TotalIncome_log`**) were applied to improve the distribution of continuous income and loan amount variables.
* **Feature Selection**: Original income and loan amount features (`ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Total_Income`) and the `Loan_ID` were dropped.

### 2. Encoding and Scaling
* **One-Hot Encoding**: Remaining categorical features were converted into numerical dummy variables (`pd.get_dummies`).
* **Feature Alignment**: Columns were strictly aligned between the training and testing sets to ensure consistency.
* **Standardization**: All numerical features were scaled using `StandardScaler` to have a mean of 0 and a standard deviation of 1.

### 3. Model Training and Evaluation
* The data was split into **80% training** and **20% testing** using a stratified approach (`stratify=Y_target`).
* Four different classification models were trained and evaluated on the test set using three metrics: **Accuracy**, **F1-Score**, and **ROC AUC**.

***

## 📊 Results Summary

The model performance was evaluated on the held-out test set (20% of the data).

| Model Name | Accuracy | F1-Score | ROC AUC |
| :--- | :--- | :--- | :--- |
| **Logistic Regression** | 85.37% | 0.9032 | 0.7704 |
| **Decision Tree** | 72.36% | 0.7901 | 0.7054 |
| **Random Forest (Tuned)** | 85.37% | 0.9032 | 0.7704 |
| **Naive Bayes** | 85.37% | 0.9032 | 0.7704 |

**Observation:**

The results indicate that **Logistic Regression**, **Random Forest (Tuned)**, and **Naive Bayes** achieved identical performance across all three key evaluation metrics: Accuracy, F1-Score, and ROC AUC.
