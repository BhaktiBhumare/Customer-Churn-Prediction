import pandas as pd

# Load the feature-engineered dataset
df = pd.read_csv("data/processed/feature_engineered_customer_churn.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# Separate input features (X) and target variable (y)

X = df.drop(columns=["Churn", "customerID"])

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

print("\nInput features shape:", X.shape)
print("Target variable shape:", y.shape)

print("\nTarget variable distribution:")
print(y.value_counts())

from sklearn.model_selection import train_test_split

# Split dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display dataset shapes

print("\n--- TRAIN TEST SPLIT ---")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)


# Verify churn distribution in training and testing datasets

print("\n--- TRAINING DATA CHURN DISTRIBUTION ---")

print(y_train.value_counts())
print("\nTraining churn percentage:")
print(y_train.value_counts(normalize=True) * 100)


print("\n--- TESTING DATA CHURN DISTRIBUTION ---")

print(y_test.value_counts())
print("\nTesting churn percentage:")
print(y_test.value_counts(normalize=True) * 100)

# Identify numerical and categorical columns

numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["str", "category"]
).columns.tolist()


print("\n--- FEATURE TYPE IDENTIFICATION ---")

print("\nNumerical Features:")
print(numerical_columns)

print("\nTotal Numerical Features:", len(numerical_columns))

print("\nCategorical Features:")
print(categorical_columns)

print("\nTotal Categorical Features:", len(categorical_columns))


from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Numerical preprocessing pipeline

numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing pipeline

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine numerical and categorical pipelines

preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_pipeline, numerical_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

print("\nPreprocessing pipeline created successfully!")

# Fit and transform training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data
X_test_processed = preprocessor.transform(X_test)


print("\n--- PREPROCESSING COMPLETED ---")

print("Original training shape:", X_train.shape)
print("Processed training shape:", X_train_processed.shape)

print("Original testing shape:", X_test.shape)
print("Processed testing shape:", X_test_processed.shape)