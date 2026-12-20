# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/processed/cleaned_customer_churn.csv")


print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- CHURN COUNT ---")
print(df["Churn"].value_counts())

# Calculate churn percentages
print("\n--- CHURN PERCENTAGE ---")
churn_percentage = df["Churn"].value_counts(normalize=True) * 100
print(churn_percentage)

# Create a bar chart
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Churn")

plt.title("Customer Churn Distribution")
plt.xlabel("Customer Churn")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()

# Create a pie chart
plt.figure(figsize=(6, 6))

plt.pie(
    df["Churn"].value_counts(),
    labels=df["Churn"].value_counts().index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Customer Churn Percentage")
plt.show()

print("EDA Analysis Started Successfully!")

import pandas as pd

df = pd.read_csv("data/processed/cleaned_customer_churn.csv")

print("\nDataset Shape:")
print(df.shape)

print("\nChurn Distribution:")
print(df["Churn"].value_counts())


# ==========================================
# STEP 5.2: CUSTOMER TENURE VS CHURN
# ==========================================

# 1. Display average tenure for each churn group
print("\n--- AVERAGE TENURE BY CHURN ---")

average_tenure = df.groupby("Churn")["tenure"].mean()

print(average_tenure)

# 2. Display median tenure for each churn group
print("\n--- MEDIAN TENURE BY CHURN ---")

median_tenure = df.groupby("Churn")["tenure"].median()

print(median_tenure)

# 3. Create histogram
plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="tenure",
    hue="Churn",
    bins=30,
    kde=True,
    element="step"
)

plt.title("Customer Tenure Distribution by Churn")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()

# 4. Create box plot
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="tenure"
)

plt.title("Customer Tenure vs Customer Churn")
plt.xlabel("Customer Churn")
plt.ylabel("Tenure (Months)")

plt.tight_layout()
plt.show()


# ==========================================
# STEP 5.3: CONTRACT TYPE VS CUSTOMER CHURN
# ==========================================

# 1. Count customers by contract and churn
print("\n--- CONTRACT TYPE VS CHURN COUNT ---")

contract_count = pd.crosstab(
    df["Contract"],
    df["Churn"]
)

print(contract_count)

# 2. Calculate churn percentage for each contract
print("\n--- CHURN PERCENTAGE BY CONTRACT ---")

contract_churn_percentage = (
    pd.crosstab(
        df["Contract"],
        df["Churn"],
        normalize="index"
    ) * 100
)

print(contract_churn_percentage)

# 3. Create count plot
plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="Contract",
    hue="Churn"
)

plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()

# 4. Create churn percentage chart
plt.figure(figsize=(9, 5))

contract_churn_percentage["Yes"].plot(
    kind="bar"
)

plt.title("Churn Percentage by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Percentage (%)")
plt.xticks(rotation=0)

plt.tight_layout()
plt.show()


# ==========================================
# STEP 5.4: MONTHLY CHARGES VS CUSTOMER CHURN
# ==========================================

# 1. Calculate average monthly charges
print("\n--- AVERAGE MONTHLY CHARGES BY CHURN ---")

average_charges = df.groupby("Churn")["MonthlyCharges"].mean()

print(average_charges)

# 2. Calculate median monthly charges
print("\n--- MEDIAN MONTHLY CHARGES BY CHURN ---")

median_charges = df.groupby("Churn")["MonthlyCharges"].median()

print(median_charges)

# 3. Create box plot
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges"
)

plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Customer Churn")
plt.ylabel("Monthly Charges")

plt.tight_layout()
plt.show()

# 4. Create histogram
plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="MonthlyCharges",
    hue="Churn",
    bins=30,
    kde=True,
    element="step"
)

plt.title("Monthly Charges Distribution by Churn")
plt.xlabel("Monthly Charges")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()


# ==========================================
# STEP 5.5: PAYMENT METHOD VS CUSTOMER CHURN
# ==========================================

# 1. Count customers by payment method and churn
print("\n--- PAYMENT METHOD VS CHURN COUNT ---")

payment_count = pd.crosstab(
    df["PaymentMethod"],
    df["Churn"]
)

print(payment_count)

# 2. Calculate churn percentage for each payment method
print("\n--- CHURN PERCENTAGE BY PAYMENT METHOD ---")

payment_churn_percentage = (
    pd.crosstab(
        df["PaymentMethod"],
        df["Churn"],
        normalize="index"
    ) * 100
)

print(payment_churn_percentage.round(2))

# 3. Create count plot
plt.figure(figsize=(11, 6))

sns.countplot(
    data=df,
    x="PaymentMethod",
    hue="Churn"
)

plt.title("Customer Churn by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Number of Customers")
plt.xticks(rotation=20, ha="right")

plt.tight_layout()
plt.show()

# 4. Create churn percentage chart
plt.figure(figsize=(10, 5))

payment_churn_percentage["Yes"].plot(
    kind="bar"
)

plt.title("Churn Percentage by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Churn Percentage (%)")
plt.xticks(rotation=20, ha="right")

plt.tight_layout()
plt.show()


# ==========================================
# STEP 5.6: INTERNET SERVICE VS CUSTOMER CHURN
# ==========================================

# 1. Count customers by internet service and churn
print("\n--- INTERNET SERVICE VS CHURN COUNT ---")

internet_count = pd.crosstab(
    df["InternetService"],
    df["Churn"]
)

print(internet_count)

# 2. Calculate churn percentage
print("\n--- CHURN PERCENTAGE BY INTERNET SERVICE ---")

internet_churn_percentage = (
    pd.crosstab(
        df["InternetService"],
        df["Churn"],
        normalize="index"
    ) * 100
)

print(internet_churn_percentage.round(2))

# 3. Create count plot
plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="InternetService",
    hue="Churn"
)

plt.title("Customer Churn by Internet Service")
plt.xlabel("Internet Service")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()

# 4. Create churn percentage chart
plt.figure(figsize=(8, 5))

internet_churn_percentage["Yes"].plot(kind="bar")

plt.title("Churn Percentage by Internet Service")
plt.xlabel("Internet Service")
plt.ylabel("Churn Percentage (%)")
plt.xticks(rotation=0)

plt.tight_layout()
plt.show()

