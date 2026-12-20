
import pandas as pd

# Step 1: Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_customer_churn.csv")

print("\n--- ORIGINAL DATASET SHAPE ---")
print(df.shape)

# Step 2: Create TenureGroup feature
df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["New", "Short-term", "Medium-term", "Long-term"]
)

# Step 3: Create NumberOfServices feature

service_columns = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]

# Count services marked as Yes
df["NumberOfServices"] = (
    df[service_columns] == "Yes"
).sum(axis=1)

# Count internet service separately
df["NumberOfServices"] += (
    df["InternetService"] != "No"
).astype(int)

# Step 4: Display newly created features
print("\n--- TENURE GROUP DISTRIBUTION ---")
print(df["TenureGroup"].value_counts())

print("\n--- NUMBER OF SERVICES DISTRIBUTION ---")
print(df["NumberOfServices"].value_counts().sort_index())

# Step 5: Display sample records
print("\n--- FEATURE ENGINEERING RESULT ---")

print(
    df[
        ["customerID", "tenure", "TenureGroup",
         "NumberOfServices", "Churn"]
    ].head(10)
)

# Step 6: Save feature-engineered dataset
df.to_csv(
    "data/processed/feature_engineered_customer_churn.csv",
    index=False
)

print("\n--- FEATURE ENGINEERING COMPLETED ---")
print("Final dataset shape:", df.shape)
print("New dataset saved successfully!")
