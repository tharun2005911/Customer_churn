import streamlit as st
import pandas as pd
import pickle
import numpy as np
#load model
import os
import pickle

model_path = os.path.join(os.path.dirname(__file__), "churn_model.pkl")

with open(model_path, "rb") as f:
    model = pickle.load(f)

st.set_page_config(page_title="Churn Analytics Pro", layout="wide")

st.title("Customer Churn Intelligence Dashboard")
st.markdown("Predict the likelihood of customer cancellation using machine learning")

#--SIDEBAR:Single Prediction--
st.sidebar.header("Individual Customer Analysis")
tenure = st.sidebar.slider("Tenure (in months)", 0, 72, 12)
monthly_charges = st.sidebar.number_input("Monthly Charges ($)",0,200,79)
contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

#simple mapping for individual prediction
#(in a production app, you'd use a saved LabelEncoder/OnehotEncoder)
contract_value = (
    0 if contract == "Month-to-month"
    else 1 if contract == "One year"
    else 2
)

input_data = np.array([
    [tenure, monthly_charges, contract_value] + [0] * 16
])
if st.sidebar.button("Predict Churn"):
    prediction = model.predict(input_data)
    prob = model.predict_proba(input_data)[0][1]
    if prediction[0]==1:
        st.sidebar.error(f"High Risk: {prob:.2%} chance of Churn")
    else:
        st.sidebar.success(f"Low Risk: {prob:.2%} chance of Churn")

#---MAIN PAGE:bulk predicion---
st.subheader("Bulk Prediction")
upload_file = st.file_uploader(
    "Upload customer CSV file for batch processing",
    type=["csv"]
)
if upload_file:
    data = pd.read_csv(upload_file)
    #ensure data preprocessing matches training here
    #predictions = model.predict(processed_data)
    st.write("Results Preview:")
    st.dataframe(data.head())
    st.download_button("Download Processed Results", "results.csv", "text/csv")