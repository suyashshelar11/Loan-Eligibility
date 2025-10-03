# --- 1. Data Loading and Initial Split ---

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

df = pd.read_csv('loan-train.csv')
submission_features = pd.read_csv('loan-test.csv') 

X_data = df.drop('Loan_Status', axis=1)
Y_target = df['Loan_Status']

X_train_split, X_test_split, Y_train, Y_test = train_test_split(
    X_data, Y_target, test_size=0.2, random_state=42, stratify=Y_target
)

Y_train = Y_train.map({'Y': 1, 'N': 0}).astype(int)
Y_test = Y_test.map({'Y': 1, 'N': 0}).astype(int)

# --- 2. Preprocessing Function ---

def process_data(data_frame):
    df_proc = data_frame.copy()
    
    for col in ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Credit_History', 'Loan_Amount_Term']:
        df_proc[col] = df_proc[col].fillna(df_proc[col].mode()[0])
        
    df_proc['LoanAmount'] = df_proc['LoanAmount'].fillna(df_proc['LoanAmount'].median())

    df_proc['Total_Income'] = df_proc['ApplicantIncome'] + df_proc['CoapplicantIncome']
    
    df_proc['LoanAmount_log'] = np.log(df_proc['LoanAmount']) 
    df_proc['TotalIncome_log'] = np.log(df_proc['Total_Income'])

    df_proc.drop(['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_ID', 'Total_Income'], 
                 axis=1, inplace=True, errors='ignore')
    
    return df_proc

df_train = process_data(X_train_split)
df_test = process_data(X_test_split)

# --- 3. Categorical Encoding and Alignment ---

X_train = pd.get_dummies(df_train, drop_first=True)
X_test = pd.get_dummies(df_test, drop_first=True)

train_cols = X_train.columns

missing_cols = set(train_cols) - set(X_test.columns)
for col in missing_cols:
    X_test[col] = 0

X_test = X_test[train_cols]

# --- 4. Feature Scaling (Standardization) ---

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 5. Model Training and Evaluation ---

model_metrics = {} 

def evaluate_and_store(name, Y_true, Y_pred):
    acc = accuracy_score(Y_true, Y_pred)
    f1 = f1_score(Y_true, Y_pred)
    auc = roc_auc_score(Y_true, Y_pred)
    
    model_metrics[name] = {'Accuracy': acc, 'F1': f1, 'AUC': auc}
    
    # Print results row
    print(f"| {name:<30}| {acc * 100:.2f}% | {f1:.4f} | {auc:.4f} |")


print("| Model Name                         | Accuracy | F1-Score | ROC AUC |")
print("|" + "-" * 75 + "|")


# Logistic Regression
lr_model = LogisticRegression(random_state=42, max_iter=200)
lr_model.fit(X_train_scaled, Y_train)
Y_pred_lr = lr_model.predict(X_test_scaled)
evaluate_and_store('Logistic Regression', Y_test, Y_pred_lr)


# Decision Tree
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train_scaled, Y_train)
Y_pred_dt = dt_model.predict(X_test_scaled)
evaluate_and_store('Decision Tree', Y_test, Y_pred_dt)


# Random Forest
rf_model = RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=5, random_state=42)
rf_model.fit(X_train_scaled, Y_train)
Y_pred_rf = rf_model.predict(X_test_scaled)
evaluate_and_store('Random Forest (Tuned)', Y_test, Y_pred_rf)


# Naive Bayes
nb_model = GaussianNB()
nb_model.fit(X_train_scaled, Y_train)
Y_pred_nb = nb_model.predict(X_test_scaled)
evaluate_and_store('Naive Bayes', Y_test, Y_pred_nb)

print("-" * 77)





