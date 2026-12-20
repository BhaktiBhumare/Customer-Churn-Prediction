
import pandas as pd
from pathlib import Path

# STEP 1: Define file paths
RAW_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
PROCESSED_PATH = Path("data/processed/cleaned_customer_churn.csv")

# STEP 2: Load original dataset
df = pd.read_csv(RAW_PATH)

print("Original dataset shape:", df.shape)

# STEP 3: Remove unnecessary spaces from text columns
text_columns = df.select_dtypes(include=["object", "str"]).columns

for column in text_columns:
    df[column] = df[column].str.strip()

# STEP 4: Convert TotalCharges into numeric format
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# STEP 5: Replace missing TotalCharges with zero
# These 11 customers all have tenure = 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# STEP 6: Check duplicate records
duplicate_count = df.duplicated().sum()

print("Duplicate records found:", duplicate_count)

if duplicate_count > 0:
    df = df.drop_duplicates()

# STEP 7: Check missing values after cleaning
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# STEP 8: Check TotalCharges data type
print("\nTotalCharges data type:")
print(df["TotalCharges"].dtype)

# STEP 9: Save cleaned dataset
PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(PROCESSED_PATH, index=False)

# STEP 10: Final verification
print("\n--- CLEANING COMPLETED ---")
print("Final dataset shape:", df.shape)
print("Total missing values:", df.isnull().sum().sum())
print("Total duplicate records:", df.duplicated().sum())
print("Cleaned dataset saved at:", PROCESSED_PATH)
