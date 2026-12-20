import pandas as pd

import os
import joblib
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

df = pd.read_csv(
    "data/processed/feature_engineered_customer_churn.csv"
)

X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"].map({"No": 0, "Yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["str", "category"]
).columns.tolist()

numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_pipeline, numerical_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

print("Data preparation completed successfully!")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

from sklearn.linear_model import LogisticRegression

logistic_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

logistic_model.fit(X_train, y_train)

print("\nLogistic Regression model trained successfully!")

y_pred = logistic_model.predict(X_test)

y_prob = logistic_model.predict_proba(X_test)[:, 1]

print("\n--- LOGISTIC REGRESSION PREDICTIONS ---")

print("First 10 actual values:")
print(y_test.head(10).values)

print("\nFirst 10 predicted values:")
print(y_pred[:10])

print("\nFirst 10 churn probabilities:")
print(y_prob[:10])

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)


print("\n--- LOGISTIC REGRESSION EVALUATION ---")

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

random_forest_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight="balanced",
        random_state=42
    ))
])

random_forest_model.fit(X_train, y_train)

print("\nRandom Forest model trained successfully!")

rf_pred = random_forest_model.predict(X_test)

rf_prob = random_forest_model.predict_proba(X_test)[:, 1]

print("\n--- RANDOM FOREST PREDICTIONS ---")

print("First 10 actual values:")
print(y_test.head(10).values)

print("\nFirst 10 predicted values:")
print(rf_pred[:10])

print("\nFirst 10 churn probabilities:")
print(rf_prob[:10])

rf_accuracy = accuracy_score(y_test, rf_pred)
rf_precision = precision_score(y_test, rf_pred)
rf_recall = recall_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)

rf_cm = confusion_matrix(y_test, rf_pred)

print("\n--- RANDOM FOREST EVALUATION ---")

print("Accuracy:", rf_accuracy)
print("Precision:", rf_precision)
print("Recall:", rf_recall)
print("F1 Score:", rf_f1)

print("\nConfusion Matrix:")
print(rf_cm)

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

lr_roc_auc = roc_auc_score(y_test, y_prob)

rf_roc_auc = roc_auc_score(y_test, rf_prob)

print("\n--- ROC-AUC COMPARISON ---")

print("Logistic Regression ROC-AUC:", lr_roc_auc)

print("Random Forest ROC-AUC:", rf_roc_auc)

lr_roc_auc = roc_auc_score(y_test, y_prob)
rf_roc_auc = roc_auc_score(y_test, rf_prob)

print("\n--- ROC-AUC COMPARISON ---")

print("Logistic Regression ROC-AUC:", lr_roc_auc)
print("Random Forest ROC-AUC:", rf_roc_auc)

lr_fpr, lr_tpr, _ = roc_curve(y_test, y_prob)

rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)

plt.figure(figsize=(8, 6))

plt.plot(
    lr_fpr,
    lr_tpr,
    label=f"Logistic Regression (AUC = {lr_roc_auc:.3f})"
)

plt.plot(
    rf_fpr,
    rf_tpr,
    label=f"Random Forest (AUC = {rf_roc_auc:.3f})"
)

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Guessing")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")

plt.legend()
plt.grid()
plt.show()

rf_classifier = random_forest_model.named_steps["classifier"]

feature_names = random_forest_model.named_steps[
    "preprocessor"
].get_feature_names_out()

importances = rf_classifier.feature_importances_

feature_importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

feature_importance_df = feature_importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n--- TOP 15 IMPORTANT FEATURES ---")
print(feature_importance_df.head(15))

plt.figure(figsize=(10, 7))

plt.barh(
    feature_importance_df.head(15)["Feature"][::-1],
    feature_importance_df.head(15)["Importance"][::-1]
)

plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Top 15 Features Influencing Churn Prediction")
plt.tight_layout()
plt.show()

lr_train_accuracy = logistic_model.score(X_train, y_train)
lr_test_accuracy = logistic_model.score(X_test, y_test)

rf_train_accuracy = random_forest_model.score(X_train, y_train)
rf_test_accuracy = random_forest_model.score(X_test, y_test)

print("\n--- OVERFITTING ANALYSIS ---")

print("\nLogistic Regression:")
print("Training Accuracy:", lr_train_accuracy)
print("Testing Accuracy:", lr_test_accuracy)

print("\nRandom Forest:")
print("Training Accuracy:", rf_train_accuracy)
print("Testing Accuracy:", rf_test_accuracy)

os.makedirs("models", exist_ok=True)

joblib.dump(
    logistic_model,
    "models/logistic_regression_model.pkl"
)

joblib.dump(
    random_forest_model,
    "models/random_forest_model.pkl"
)

print("\n--- MODEL SAVING COMPLETED ---")
print("Logistic Regression model saved successfully!")
print("Random Forest model saved successfully!")