import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ==========================================
# Load Models
# ==========================================

linear_model = joblib.load("linear_model.pkl")
logistic_model = joblib.load("logistic_model.pkl")
knn_model = joblib.load("knn_model.pkl")
nb_model = joblib.load("naive_bayes_model.pkl")

linear_scaler = joblib.load("linear_scaler.pkl")
scaler = joblib.load("scaler.pkl")

linear_columns = joblib.load("linear_columns.pkl")
columns = joblib.load("columns.pkl")

# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Performance Prediction System")

st.write("Predict Student Math Score and Pass/Fail using Machine Learning.")

# ==========================================
# Sidebar
# ==========================================

model = st.sidebar.selectbox(
    "Select Machine Learning Model",
    (
        "Linear Regression",
        "Logistic Regression",
        "KNN",
        "Naive Bayes"
    )
)

st.header("Enter Student Details")

# ==========================================
# Input Fields
# ==========================================

gender = st.selectbox(
    "Gender",
    ["female", "male"]
)

race = st.selectbox(
    "Race / Ethnicity",
    [
        "group A",
        "group B",
        "group C",
        "group D",
        "group E"
    ]
)

education = st.selectbox(
    "Parental Level of Education",
    [
        "some high school",
        "high school",
        "some college",
        "associate's degree",
        "bachelor's degree",
        "master's degree"
    ]
)

lunch = st.selectbox(
    "Lunch",
    [
        "standard",
        "free/reduced"
    ]
)

test = st.selectbox(
    "Test Preparation Course",
    [
        "none",
        "completed"
    ]
)

reading = st.number_input(
    "Reading Score",
    0,
    100
)

writing = st.number_input(
    "Writing Score",
    0,
    100
)

# ==========================================
# Create Input Data
# ==========================================

input_data = pd.DataFrame({
    "gender": [gender],
    "race/ethnicity": [race],
    "parental level of education": [education],
    "lunch": [lunch],
    "test preparation course": [test],
    "reading score": [reading],
    "writing score": [writing]
})

# ==========================================
# Linear Regression Prediction
# ==========================================

if model == "Linear Regression":

    input_encoded = pd.get_dummies(input_data)

    input_encoded = input_encoded.reindex(
        columns=linear_columns,
        fill_value=0
    )

    input_scaled = linear_scaler.transform(input_encoded)

    if st.button("Predict Math Score"):

        prediction = linear_model.predict(input_scaled)

        st.success(
            f"📘 Predicted Math Score : {prediction[0]:.2f}"
        )

# ==========================================
# Classification Models
# ==========================================

else:

    # Average Column
    average = (reading + writing) / 2

    input_data["Average"] = average

    input_encoded = pd.get_dummies(input_data)

    input_encoded = input_encoded.reindex(
        columns=columns,
        fill_value=0
    )

    input_scaled = scaler.transform(input_encoded)

    if st.button("Predict Result"):

        if model == "Logistic Regression":
            prediction = logistic_model.predict(input_scaled)

        elif model == "KNN":
            prediction = knn_model.predict(input_scaled)

        else:
            prediction = nb_model.predict(input_scaled)

        if prediction[0] == 1:
            st.success("✅ Student is Likely to PASS")

        else:
            st.error("❌ Student is Likely to FAIL")