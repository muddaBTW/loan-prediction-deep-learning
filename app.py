import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# load model and scaler
model = load_model('loan_model.h5')
scaler = joblib.load('scaler.pkl')

st.title('Loan approval prediction')

education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])
income = st.number_input("Annual Income")
loan_amount = st.number_input("Loan Amount")
loan_term = st.number_input("Loan Term")
cibil = st.number_input("CIBIL Score")
res_assets = st.number_input("Residential Assets Value")
com_assets = st.number_input("Commercial Assets Value")
lux_assets = st.number_input("Luxury Assets Value")
bank_assets = st.number_input("Bank Assets Value")

if st.button('Predict'):
    edu = 1 if education == 'Graduate' else 0
    emp = 1 if self_employed == 'Yes' else 0

    input_data = np.array([[edu, emp, income, loan_amount, loan_term, cibil,
                            res_assets, com_assets, lux_assets, bank_assets]])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    if prediction[0][0] > 0.5:
        st.success("You are approved")
        st.write(prediction[0][0])

    else:
        st.error("You are not approved")
        st.write(prediction[0][0])
