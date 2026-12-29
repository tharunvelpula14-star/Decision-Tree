import streamlit as st
import numpy as np
import joblib

# --------------------------------------------------
# Load Model
# --------------------------------------------------
model = joblib.load("decision_tree_model.pkl")

st.set_page_config(page_title="Loan Risk Prediction", layout="centered")

st.title("Decision Tree – Loan Risk Prediction")
st.write("Multi-Class Classification using Decision Tree")

# --------------------------------------------------
# Sidebar Inputs
# --------------------------------------------------
st.sidebar.header("Enter Customer Details")

age = st.sidebar.slider("Age", 18, 75, 35)
income = st.sidebar.number_input("Annual Income", 10000, 1000000, 50000)
loan_amount = st.sidebar.number_input("Loan Amount", 50000, 3000000, 300000)
credit_score = st.sidebar.slider("Credit Score", 300, 850, 650)
employment_years = st.sidebar.slider("Employment Years", 0, 45, 5)

# --------------------------------------------------
# Prediction
# --------------------------------------------------
if st.sidebar.button("Predict Risk Category"):
    input_data = np.array([
        age,
        income,
        loan_amount,
        credit_score,
        employment_years
    ]).reshape(1, -1)

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")
    st.success(f"Risk Category: {prediction}")

    # --------------------------------------------------
    # Layman Explanation
    # --------------------------------------------------
    st.subheader("How the Decision Tree Decided")
    st.write("""
    - Credit Score and Loan Amount play the biggest role  
    - Higher income and stable employment reduce risk  
    - Decision Tree uses yes/no rules to classify customers  
    """)

# --------------------------------------------------
# Footer (Interview Ready)
# --------------------------------------------------
st.markdown("---")
st.markdown("""
**Interview Talking Points**
- Decision Trees do not need scaling  
- Hyperparameter tuning controls overfitting  
- Balanced dataset makes accuracy reliable  
- Feature importance improves explainability  
""")
