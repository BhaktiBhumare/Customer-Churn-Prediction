
import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
PROCESSED_PATH = Path("data/processed/cleaned_customer_churn.csv")

df = pd.read_csv(RAW_PATH)

print("Original dataset shape:", df.shape)

text_columns = df.select_dtypes(include=["object", "str"]).columns

for column in text_columns:
    df[column] = df[column].str.strip()

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# These 11 customers all have tenure = 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

duplicate_count = df.duplicated().sum()

print("Duplicate records found:", duplicate_count)

if duplicate_count > 0:
    df = df.drop_duplicates()


print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nTotalCharges data type:")
print(df["TotalCharges"].dtype)

PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(PROCESSED_PATH, index=False)

print("\n--- CLEANING COMPLETED ---")
print("Final dataset shape:", df.shape)
print("Total missing values:", df.isnull().sum().sum())
print("Total duplicate records:", df.duplicated().sum())
print("Cleaned dataset saved at:", PROCESSED_PATH)
