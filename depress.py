#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("model.pkl")

st.set_page_config(page_title="Student Depression Dataset", page_icon="🧠")

st.title("🧠 Student Depression Dataset")

st.write("Enter the feature values below to predict the diagnosis.")

# User Inputs
Health_condition = st.number_input("Health_condition", min_value=0.0, format="%.4f")
Relationship_status = st.number_input("Relationship_status", min_value=0.0, format="%.4f")
friend_circle = st.number_input("friend_circle", min_value=0.0, format="%.4f")
CGPA = st.number_input("CGPA", min_value=0.0, format="%.4f")
Family_background = st.number_input("Family_background", min_value=0.0, format="%.4f")
Living_style = st.number_input("Living_style", min_value=0.0, format="%.4f")
Age = st.number_input("Age", min_value=0.0, format="%.4f")
Home_division = st.number_input("Home_division", min_value=0.0, format="%.4f")
Cost_without_study = st.number_input("Cost_without_study", min_value=0.0, format="%.4f")
Current_semester = st.number_input("Current_semester", min_value=0.0, format="%.4f")
Gender = st.number_input("Gender", min_value=0.0, format="%.4f")
Marital_status = st.number_input("Marital_status", min_value=0.0, format="%.4f")

if st.button("Drepression Predictor"):

    input_data = np.array([[
        Health_condition,
        Relationship_status,
        friend_circle,
        CGPA,
        Family_background,
        Living_style,
        Age,
        Home_division,
        Cost_without_study,
        Current_semester,
        Gender,
        Marital_status
    ]])

    # Predict
    prediction = model.predict(input_data)

    # Display Result
    if prediction[0] == "Yes" or prediction[0] == 1:
        st.error("🔴 Depressed")
    else:
        st.success("🟢 All Okay")
