import pickle
import pandas as pd
import streamlit as st
CUTOFF = 0.20987654320987653 # decision tree cutoff from the notebook
with open("my_model.pkl", "rb") as f:
    model = pickle.load(f)
st.title("Loan Approval Predictor")
reason = st.selectbox("Reason", ['cover_an_unexpected_cost', 'credit_card_refinancing', 'debt_conslidation', 'home_improvement', 'major_purchase', 'other'])
fico = st.selectbox("FICO score group", ['excellent', 'fair', 'good', 'poor', 'very_good'])
status = st.selectbox("Employment status", ['full_time', 'part_time', 'unemployed'])
sector = st.selectbox("Employment sector", ['Unknown', 'communication_services', 'consumer_discretionary', 'consumer_staples', 'energy', 'financials', 'health_care', 'industrials', 'information_technology', 'materials', 'real_estate', 'utilities'])
lender = st.selectbox("Lender", ['A', 'B', 'C'])
amount = st.number_input("Requested loan amount", min_value=0, value=44000)
income = st.number_input("Monthly gross income", min_value=0, value=5153)
housing = st.number_input("Monthly housing payment", min_value=0, value=1659)
bankrupt = st.checkbox("Ever bankrupt or foreclosed")
if st.button("Predict"):
    row = pd.DataFrame([{
        "Requested_Loan_Amount": amount,
        "Monthly_Gross_Income": income,
        "Monthly_Housing_Payment": housing,
        "Ever_Bankrupt_or_Foreclose": int(bankrupt),
        "Reason": reason,
        "Fico_Score_group": fico,
        "Employment_Status": status,
        "Employment_Sector": sector,
        "Lender": lender,
    }])
    row = pd.get_dummies(row, dtype=int)
    row = row.reindex(columns=model.feature_names_in_, fill_value=0)
    prob = model.predict_proba(row)[0, 1]
    st.write(f"Approval probability: {prob:.1%}")
    st.write("Prediction: " + ("Approved" if prob >= CUTOFF else "Denied"))
