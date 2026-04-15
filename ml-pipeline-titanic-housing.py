# ml_pipeline.py
# ------------------------------------------------------
# End-to-end ML workflow:
# 1. Titanic dataset (classification)
# 2. California Housing dataset (regression)
# Includes cleaning, encoding, splitting, training, evaluation, and visualization

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import fetch_california_housing

# -------------------------------
# 1. Titanic Dataset (Classification)
# -------------------------------

print("\n=== Titanic Classification ===")

# Load Titanic dataset
titanic = sns.load_dataset("titanic")

# Clean data
titanic = titanic.drop(columns=["deck", "embark_town", "alive"])
titanic = titanic.dropna()

# Encode categorical features
for col in titanic.select_dtypes(include=["object", "category"]).columns:
    le = LabelEncoder()
    titanic[col] = le.fit_transform(titanic[col])

# Features and target
X_titanic = titanic.drop("survived", axis=1)
y_titanic = titanic["survived"]

# Split data
X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(
    X_titanic, y_titanic, test_size=0.2, random_state=42, stratify=y_titanic
)

# Train multiple models
classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "SVM": SVC(),
    "Decision Tree": DecisionTreeClassifier()
}

for name, model in classifiers.items():
    model.fit(X_train_t, y_train_t)
    preds = model.predict(X_test_t)
    acc = accuracy_score(y_test_t, preds)
    print(f"{name}: Accuracy = {acc:.3f}")
    print(classification_report(y_test_t, preds, zero_division=0))

# Feature importance (Random Forest)
rf_titanic = classifiers["Random Forest"]
importances = pd.Series(rf_titanic.feature_importances_, index=X_titanic.columns)

# Plot feature importance
plt.figure(figsize=(8,5))
sns.barplot(
    x=importances.sort_values(ascending=False).head(10).values,
    y=importances.sort_values(ascending=False).head(10).index,
    color="skyblue"   # use a single color instead of palette
)
plt.title("Top 10 Titanic Survival Predictors")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# -------------------------------
# 2. California Housing (Regression)
# -------------------------------

print("\n=== California Housing Regression ===")

# Load dataset
housing = fetch_california_housing(as_frame=True)
X_housing = housing.data
y_housing = housing.target

# Scale features
scaler = StandardScaler()
X_housing_scaled = scaler.fit_transform(X_housing)

# Split data
X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(
    X_housing_scaled, y_housing, test_size=0.2, random_state=42
)

# Train multiple regression models
regressors = {
    "Linear Regression": LinearRegression(),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=100)
}

for name, model in regressors.items():
    model.fit(X_train_h, y_train_h)
    preds = model.predict(X_test_h)
    mse = mean_squared_error(y_test_h, preds)
    r2 = r2_score(y_test_h, preds)
    print(f"{name}: MSE = {mse:.3f}, R2 = {r2:.3f}")

# Feature importance (Random Forest)
rf_housing = regressors["Random Forest Regressor"]
importances_h = pd.Series(rf_housing.feature_importances_, index=housing.data.columns)

# Plot feature importance
plt.figure(figsize=(8,5))
sns.barplot(
    x=importances_h.sort_values(ascending=False).head(10).values,
    y=importances_h.sort_values(ascending=False).head(10).index,
    color="salmon"
)
plt.title("Top 10 Housing Price Predictors")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()
