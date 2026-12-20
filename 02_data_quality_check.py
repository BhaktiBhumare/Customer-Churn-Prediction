
import pandas as pd
from pathlib import Path

# Step 1: Load the original dataset
DATA_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")

df = pd.read_csv(DATA_PATH)

# Step 2: Convert TotalCharges into numeric format
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
)

# Step 3: Find records with missing TotalCharges
missing_records = df[df["TotalCharges"].isnull()]

print("\n--- RECORDS WITH MISSING TOTAL CHARGES ---")
print(missing_records.to_string(index=False))

# Step 4: Check tenure for these customers
print("\n--- TENURE OF THESE CUSTOMERS ---")
print(missing_records["tenure"].value_counts())

# Step 5: Check unique values in categorical columns
categorical_columns = df.select_dtypes(include=["object", "str"]).columns

print("\n--- UNIQUE CATEGORICAL VALUES ---")

for column in categorical_columns:
    print(f"\n{column}:")
    print(df[column].unique())

# Step 6: Check numerical ranges
print("\n--- NUMERICAL COLUMN SUMMARY ---")
print(df[["tenure", "MonthlyCharges", "TotalCharges"]].describe())

# Step 7: Check customer ID uniqueness
print("\n--- CUSTOMER ID CHECK ---")
print("Unique customer IDs:", df["customerID"].nunique())
print("Total records:", len(df))
