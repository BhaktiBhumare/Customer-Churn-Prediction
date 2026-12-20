
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")

df = pd.read_csv(DATA_PATH)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
)

missing_records = df[df["TotalCharges"].isnull()]

print("\n--- RECORDS WITH MISSING TOTAL CHARGES ---")
print(missing_records.to_string(index=False))

print("\n--- TENURE OF THESE CUSTOMERS ---")
print(missing_records["tenure"].value_counts())

categorical_columns = df.select_dtypes(include=["object", "str"]).columns

print("\n--- UNIQUE CATEGORICAL VALUES ---")

for column in categorical_columns:
    print(f"\n{column}:")
    print(df[column].unique())

print("\n--- NUMERICAL COLUMN SUMMARY ---")
print(df[["tenure", "MonthlyCharges", "TotalCharges"]].describe())

print("\n--- CUSTOMER ID CHECK ---")
print("Unique customer IDs:", df["customerID"].nunique())
print("Total records:", len(df))
