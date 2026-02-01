# 🧠 Loan Approval Prediction using Deep Learning (ANN)

This project uses an **Artificial Neural Network (ANN)** to predict whether a loan application will be **Approved** or **Rejected** based on financial, credit, and asset information.

A complete end-to-end ML pipeline is implemented — from preprocessing to deployment using **Streamlit**.

---

## 🚀 Features

✔ Data preprocessing and cleaning  
✔ Categorical encoding  
✔ Feature scaling using StandardScaler  
✔ ANN model with ReLU activation  
✔ Dropout for overfitting prevention  
✔ Early Stopping for optimal training  
✔ Model evaluation on unseen test data  
✔ Streamlit web app for real-time predictions  

---

## 📊 Dataset

Loan Approval Dataset (Kaggle):  
👉 https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset

The dataset includes:

- Education  
- Employment status  
- Annual income  
- Loan amount & term  
- CIBIL score  
- Residential, commercial, luxury, and bank assets  
- Loan approval status (Target)

---

## 🧠 Model Architecture

Input Layer → 10 features  
Hidden Layer 1 → 10 neurons (ReLU)  
Dropout → 0.2  
Hidden Layer 2 → 8 neurons (ReLU)  
Dropout → 0.2  
Output Layer → 1 neuron (Sigmoid)

---

## 🖥 Streamlit App

Users can enter financial and asset details to get instant loan approval predictions.

Run locally:

```bash
streamlit run app.py
