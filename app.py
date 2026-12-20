
import pandas as pd
import joblib
import streamlit as st


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# ==========================================
# 2. LOAD TRAINED MACHINE LEARNING MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("models/random_forest_model.pkl")


random_forest_model = load_model()


# ==========================================
# 3. INITIALIZE PREDICTION HISTORY
# ==========================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


# ==========================================
# 4. APPLICATION TITLE
# ==========================================

st.title("Intelligent Customer Churn Prediction")

st.subheader(
    "Customer Churn Prediction & Business Decision Support System"
)

st.write(
    "This application predicts whether a customer is likely to leave "
    "the company using machine learning."
)

st.divider()


# ==========================================
# 5. CUSTOMER INFORMATION
# ==========================================

st.header("Customer Information")

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    partner = st.selectbox(
        "Has Partner?",
        ["Yes", "No"]
    )


with col2:

    dependents = st.selectbox(
        "Has Dependents?",
        ["Yes", "No"]
    )

    tenure = st.number_input(
        "Customer Tenure (Months)",
        min_value=0,
        max_value=72,
        value=12
    )

    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )


st.divider()


# ==========================================
# 6. SERVICE AND SUBSCRIPTION INFORMATION
# ==========================================

st.header("Service and Subscription Information")

col3, col4 = st.columns(2)

with col3:

    if phone_service == "Yes":

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No"]
        )

    else:

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No phone service"],
            disabled=True
        )


    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )


    if internet_service == "No":

        online_security = st.selectbox(
            "Online Security",
            ["No internet service"],
            disabled=True
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["No internet service"],
            disabled=True
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["No internet service"],
            disabled=True
        )

    else:

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No"]
        )


with col4:

    if internet_service == "No":

        tech_support = st.selectbox(
            "Tech Support",
            ["No internet service"],
            disabled=True
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["No internet service"],
            disabled=True
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["No internet service"],
            disabled=True
        )

    else:

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No"]
        )


    contract = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )


st.divider()


# ==========================================
# 7. BILLING AND PAYMENT INFORMATION
# ==========================================

st.header("Billing and Payment Information")

col5, col6 = st.columns(2)

with col5:

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )


with col6:

    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=200.0,
        value=70.0,
        step=1.0
    )

    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        value=840.0,
        step=10.0
    )


st.divider()


# ==========================================
# 8. CUSTOMER CHURN PREDICTION
# ==========================================

st.header("Customer Churn Prediction")

if st.button("Predict Customer Churn", type="primary"):

    # --------------------------------------
    # INPUT VALIDATION
    # --------------------------------------

    errors = []

    if phone_service == "No" and multiple_lines != "No phone service":

        errors.append(
            "Invalid Multiple Lines selection for Phone Service."
        )


    internet_services = [
        online_security,
        online_backup,
        device_protection,
        tech_support,
        streaming_tv,
        streaming_movies
    ]

    if internet_service == "No":

        if any(
            service != "No internet service"
            for service in internet_services
        ):

            errors.append(
                "Internet-related services must be "
                "'No internet service' when Internet Service is No."
            )

    else:

        if any(
            service == "No internet service"
            for service in internet_services
        ):

            errors.append(
                "Select Yes or No for internet-related services."
            )


    if tenure == 0 and total_charges > 0:

        errors.append(
            "Total Charges should be zero when customer tenure is zero."
        )

    if tenure > 0 and total_charges == 0:

        errors.append(
            "Total Charges should be greater than zero "
            "when customer tenure is greater than zero."
        )


    # --------------------------------------
    # DISPLAY ERRORS OR CONTINUE
    # --------------------------------------

    if errors:

        st.error("Please correct the following input errors:")

        for error in errors:
            st.error(error)

    else:

        # ----------------------------------
        # CALCULATE ENGINEERED FEATURES
        # ----------------------------------

        if tenure <= 12:
            tenure_group = "New"

        elif tenure <= 24:
            tenure_group = "Short-term"

        elif tenure <= 48:
            tenure_group = "Medium-term"

        else:
            tenure_group = "Long-term"


        service_columns = [
            phone_service,
            multiple_lines,
            online_security,
            online_backup,
            device_protection,
            tech_support,
            streaming_tv,
            streaming_movies
        ]

        number_of_services = service_columns.count("Yes")

        if internet_service != "No":
            number_of_services += 1


        # ----------------------------------
        # PREPARE CUSTOMER INPUT DATA
        # ----------------------------------

        customer_data = pd.DataFrame([{

            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "TenureGroup": tenure_group,
            "NumberOfServices": number_of_services

        }])


        # ----------------------------------
        # GENERATE PREDICTION
        # ----------------------------------

        prediction = random_forest_model.predict(
            customer_data
        )[0]

        probability = random_forest_model.predict_proba(
            customer_data
        )[0][1]


        # ----------------------------------
        # RISK CLASSIFICATION
        # ----------------------------------

        if probability < 0.30:

            risk_level = "Low Risk"

            recommendation = (
                "Maintain regular customer engagement. "
                "Continue providing good service and support."
            )

        elif probability < 0.70:

            risk_level = "Medium Risk"

            recommendation = (
                "Monitor customer satisfaction and service usage. "
                "Consider offering personalized support."
            )

        else:

            risk_level = "High Risk"

            recommendation = (
                "Prioritize customer retention outreach. "
                "Understand customer concerns and consider "
                "a suitable retention offer."
            )


        # ----------------------------------
        # SAVE PREDICTION HISTORY
        # ----------------------------------

        prediction_record = {

            "Customer Tenure": f"{tenure} months",

            "Contract Type": contract,

            "Monthly Charges": f"${monthly_charges:.2f}",

            "Churn Probability": f"{probability * 100:.2f}%",

            "Risk Level": risk_level,

            "Prediction": (
                "Churn" if prediction == 1 else "Stay"
            )

        }

        st.session_state.prediction_history.append(
            prediction_record
        )


        # ----------------------------------
        # EXTRACT TOP IMPORTANT FEATURES
        # ----------------------------------

        preprocessor = random_forest_model.named_steps["preprocessor"]

        classifier = random_forest_model.named_steps["classifier"]

        feature_names = preprocessor.get_feature_names_out()

        feature_importance = pd.DataFrame({

            "Feature": feature_names,

            "Importance": classifier.feature_importances_

        })

        top_features = feature_importance.sort_values(
            by="Importance",
            ascending=False
        ).head(5)


        # ----------------------------------
        # CUSTOMER PROFILE SUMMARY
        # ----------------------------------

        st.divider()

        st.subheader("Customer Profile Summary")

        summary_col1, summary_col2, summary_col3 = st.columns(3)

        with summary_col1:

            st.metric(
                "Customer Tenure",
                f"{tenure} months"
            )

            st.metric(
                "Contract Type",
                contract
            )

        with summary_col2:

            st.metric(
                "Monthly Charges",
                f"${monthly_charges:.2f}"
            )

            st.metric(
                "Internet Service",
                internet_service
            )

        with summary_col3:

            st.metric(
                "Total Charges",
                f"${total_charges:.2f}"
            )

            st.metric(
                "Number of Services",
                number_of_services
            )


        # ==================================
        # 9. DISPLAY PREDICTION RESULTS
        # ==================================

        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            label="Churn Probability",
            value=f"{probability * 100:.2f}%"
        )


        st.write("### Customer Risk Level")

        if risk_level == "Low Risk":
            st.success("Low Churn Risk")

        elif risk_level == "Medium Risk":
            st.warning("Medium Churn Risk")

        else:
            st.error("High Churn Risk")


        st.write("### Churn Probability Indicator")

        st.progress(float(probability))


        st.write("### Business Recommendation")

        st.info(recommendation)


        if prediction == 1:

            st.error(
                "The model predicts that this customer is likely to churn."
            )

        else:

            st.success(
                "The model predicts that this customer is likely to stay."
            )


        # ----------------------------------
        # DISPLAY TOP CHURN FACTORS
        # ----------------------------------

        st.divider()

        st.subheader("Top Factors Influencing Customer Churn")

        st.write(
            "These are the five most important features "
            "used by the trained Random Forest model."
        )

        display_features = top_features.copy()

        display_features["Importance (%)"] = (
            display_features["Importance"] * 100
        )

        display_features["Feature"] = (
            display_features["Feature"]
            .str.replace("num__", "", regex=False)
            .str.replace("cat__", "", regex=False)
            .str.replace("_", " ", regex=False)
        )

        display_features = display_features.sort_values(
            by="Importance (%)",
            ascending=True
        )

        st.bar_chart(
            display_features,
            x="Feature",
            y="Importance (%)",
            horizontal=True,
            height=300
        )

        st.caption(
            "Higher values indicate greater overall predictive "
            "importance. These values do not establish causation."
        )


# ==========================================
# 10. CUSTOMER CHURN DASHBOARD
# ==========================================

st.divider()

st.header("Customer Churn Dashboard")

if st.session_state.prediction_history:

    dashboard_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    # --------------------------------------
    # CALCULATE DASHBOARD METRICS
    # --------------------------------------

    total_customers = len(dashboard_df)

    churn_customers = (
        dashboard_df["Prediction"] == "Churn"
    ).sum()

    retained_customers = (
        dashboard_df["Prediction"] == "Stay"
    ).sum()

    churn_probabilities = (
        dashboard_df["Churn Probability"]
        .str.replace("%", "", regex=False)
        .astype(float)
    )

    average_churn_probability = churn_probabilities.mean()


    # --------------------------------------
    # DISPLAY DASHBOARD METRICS
    # --------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Total Customers Analyzed",
            total_customers
        )

    with col2:

        st.metric(
            "Predicted Churn Customers",
            churn_customers
        )

    with col3:

        st.metric(
            "Predicted Retained Customers",
            retained_customers
        )

    with col4:

        st.metric(
            "Average Churn Probability",
            f"{average_churn_probability:.2f}%"
        )


    # --------------------------------------
    # CUSTOMER CHURN DISTRIBUTION CHART
    # --------------------------------------

    st.subheader("Customer Churn Prediction Distribution")

    # Always display both categories, even when count is zero.

    prediction_counts = (
        dashboard_df["Prediction"]
        .value_counts()
        .reindex(["Churn", "Stay"], fill_value=0)
    )

    prediction_chart = pd.DataFrame({

        "Prediction": [
            "Predicted Churn",
            "Predicted Stay"
        ],

        "Customer Count": [
            int(prediction_counts["Churn"]),
            int(prediction_counts["Stay"])
        ]

    })

    st.bar_chart(
        prediction_chart,
        x="Prediction",
        y="Customer Count",
        horizontal=True,
        height=250
    )

    st.caption(
        "This chart displays the number of customers "
        "predicted to churn and customers predicted to stay. "
        "Results represent predictions made during this session."
    )


else:

    st.info(
        "Generate customer predictions to view dashboard statistics."
    )


# ==========================================
# 11. CUSTOMER PREDICTION HISTORY
# ==========================================

st.divider()

st.header("Customer Prediction History")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    st.write(
        f"Total Predictions: {len(history_df)}"
    )


    # --------------------------------------
    # DOWNLOAD PREDICTION HISTORY AS CSV
    # --------------------------------------

    csv_data = history_df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Download Prediction History",
        data=csv_data,
        file_name="customer_prediction_history.csv",
        mime="text/csv"
    )


    # --------------------------------------
    # CLEAR PREDICTION HISTORY
    # --------------------------------------

    if st.button("Clear Prediction History"):

        st.session_state.prediction_history = []

        st.rerun()


else:

    st.info(
        "No prediction history available yet. "
        "Enter customer information and generate a prediction."
    )
