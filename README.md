Intelligent Customer Churn Prediction & Business Decision Support System

1. Project Overview

Customer churn refers to the situation where customers stop using a company's products or services.

This project aims to develop an Intelligent Customer Churn Prediction and Business Decision Support System using Machine Learning.

The system analyzes customer information, service subscriptions, contract details, and billing information to predict whether a customer is likely to leave the company.

It also provides churn probability, customer risk levels, and business recommendations to help companies make better customer retention decisions.

2. Business Problem

Customer churn is a major challenge for subscription-based businesses. Losing existing customers can affect business revenue and growth.

Identifying customers who are likely to leave helps businesses take timely retention measures.

This project addresses the problem by:

Analyzing historical customer data.

Identifying patterns associated with customer churn.

Building machine learning models to predict customer churn.

Displaying churn probability and risk levels.

Providing actionable customer retention recommendations through an interactive dashboard.

## 3. Dataset Description

This project uses the IBM Telco Customer Churn dataset, which contains customer information from a telecommunications company.

**Dataset Source:** [IBM Telco Customer Churn Dataset – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

### Dataset Details

- Total Records: 7,043 customers
- Total Original Features: 20 input features
- Target Variable: Churn
- Problem Type: Binary Classification

### Important Features

| Feature | Description |
|---|---|
| gender | Customer gender |
| SeniorCitizen | Whether the customer is a senior citizen |
| Partner | Whether the customer has a partner |
| Dependents | Whether the customer has dependents |
| tenure | Number of months the customer has stayed |
| InternetService | Type of internet service |
| Contract | Customer contract type |
| MonthlyCharges | Monthly amount charged |
| TotalCharges | Total amount charged |
| PaymentMethod | Customer payment method |
| Churn | Whether the customer left the company |

### Target Variable

The target variable is **Churn**:

- Yes – Customer has left the company.
- No – Customer has continued using the service.

The dataset is used to train and evaluate machine learning classification models.