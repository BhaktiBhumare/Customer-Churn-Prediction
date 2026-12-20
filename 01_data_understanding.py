
import pandas as pd
from pathlib import Path

# 1. Define the dataset path
DATA_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# 2. Load the dataset
df = pd.read_csv(DATA_PATH)

# 3. Display first five records
print("\n--- FIRST FIVE RECORDS ---")
print(df.head())

# 4. Check dataset dimensions
print("\n--- DATASET SHAPE ---")
print(df.shape)

# 5. Check column names
print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

# 6. Check data types and non-null values
print("\n--- DATASET INFORMATION ---")
df.info()

# 7. Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe(include="all"))

# 8. Check missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 9. Check blank values in TotalCharges
print("\n--- BLANK TOTAL CHARGES ---")
print(df["TotalCharges"].astype(str).str.strip().eq("").sum())

# 10. Check duplicate records
print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

# 11. Check target distribution
print("\n--- CHURN DISTRIBUTION ---")
print(df["Churn"].value_counts())

print("\n--- CHURN PERCENTAGE ---")
print(df["Churn"].value_counts(normalize=True) * 100)
