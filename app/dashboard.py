import streamlit as st
import pandas as pd
import pickle
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="🔮",
    layout="wide"
)

st.title("🔮 Customer Churn Prediction System")
st.markdown("Predict which customers are likely to churn")
st.divider()

@st.cache_resource
def load_model():
    with open('models/best_xgb_tuned.pkl', 'rb') as f:
        model = pickle.load(f)
    return model

model = load_model()
st.success("✅ Model loaded successfully!")

# Sidebar inputs
st.sidebar.header("📋 Customer Details")
senior        = st.sidebar.selectbox("Senior Citizen", ["No", "Yes"])
gender        = st.sidebar.selectbox("Gender", ["Male", "Female"])
partner       = st.sidebar.selectbox("Has Partner", ["No", "Yes"])
dependents    = st.sidebar.selectbox("Has Dependents", ["No", "Yes"])
tenure        = st.sidebar.slider("Tenure (months)", 0, 72, 12)
phone         = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
multiple      = st.sidebar.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
internet      = st.sidebar.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
security      = st.sidebar.selectbox("Online Security", ["No", "Yes", "No internet service"])
backup        = st.sidebar.selectbox("Online Backup", ["No", "Yes", "No internet service"])
device        = st.sidebar.selectbox("Device Protection", ["No", "Yes", "No internet service"])
tech          = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"])
tv            = st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
movies        = st.sidebar.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
contract      = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
paperless     = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
payment       = st.sidebar.selectbox("Payment Method", [
                    "Electronic check", "Mailed check",
                    "Bank transfer (automatic)", "Credit card (automatic)"])
monthly       = st.sidebar.slider("Monthly Charges ($)", 0, 120, 65)
total         = st.sidebar.number_input("Total Charges ($)", 0.0, 10000.0,
                    float(tenure * monthly))

st.sidebar.divider()

if st.sidebar.button("🔮 Predict Churn", type="primary"):

    input_dict = {
        'SeniorCitizen':                          1 if senior == "Yes" else 0,
        'tenure':                                 tenure,
        'MonthlyCharges':                         monthly,
        'TotalCharges':                           total,
        'gender_Male':                            1 if gender == "Male" else 0,
        'Partner_Yes':                            1 if partner == "Yes" else 0,
        'Dependents_Yes':                         1 if dependents == "Yes" else 0,
        'PhoneService_Yes':                       1 if phone == "Yes" else 0,
        'MultipleLines_No phone service':         1 if multiple == "No phone service" else 0,
        'MultipleLines_Yes':                      1 if multiple == "Yes" else 0,
        'InternetService_Fiber optic':            1 if internet == "Fiber optic" else 0,
        'InternetService_No':                     1 if internet == "No" else 0,
        'OnlineSecurity_No internet service':     1 if security == "No internet service" else 0,
        'OnlineSecurity_Yes':                     1 if security == "Yes" else 0,
        'OnlineBackup_No internet service':       1 if backup == "No internet service" else 0,
        'OnlineBackup_Yes':                       1 if backup == "Yes" else 0,
        'DeviceProtection_No internet service':   1 if device == "No internet service" else 0,
        'DeviceProtection_Yes':                   1 if device == "Yes" else 0,
        'TechSupport_No internet service':        1 if tech == "No internet service" else 0,
        'TechSupport_Yes':                        1 if tech == "Yes" else 0,
        'StreamingTV_No internet service':        1 if tv == "No internet service" else 0,
        'StreamingTV_Yes':                        1 if tv == "Yes" else 0,
        'StreamingMovies_No internet service':    1 if movies == "No internet service" else 0,
        'StreamingMovies_Yes':                    1 if movies == "Yes" else 0,
        'Contract_One year':                      1 if contract == "One year" else 0,
        'Contract_Two year':                      1 if contract == "Two year" else 0,
        'PaperlessBilling_Yes':                   1 if paperless == "Yes" else 0,
        'PaymentMethod_Credit card (automatic)':  1 if payment == "Credit card (automatic)" else 0,
        'PaymentMethod_Electronic check':         1 if payment == "Electronic check" else 0,
        'PaymentMethod_Mailed check':             1 if payment == "Mailed check" else 0,
    }

    input_df = pd.DataFrame([input_dict])
    prob = model.predict_proba(input_df)[0][1]

    # Results
    st.subheader("📊 Prediction Results")
    col1, col2, col3 = st.columns(3)
    col1.metric("Churn Probability", f"{prob:.1%}")
    col2.metric("Risk Level",
        "HIGH 🔴" if prob > 0.85 else "MEDIUM 🟡" if prob > 0.4 else "LOW 🟢")
    col3.metric("Prediction",
        "WILL CHURN 🔴" if prob > 0.75 else "WILL STAY 🟢")

    st.divider()
    st.subheader("💡 Recommended Action")
    if prob > 0.7:
        st.error("🚨 Immediate retention call + discount offer!")
    elif prob > 0.4:
        st.warning("⚠️ Proactive check-in email recommended!")
    else:
        st.success("✅ Low risk — standard monthly monitoring.")

    st.divider()
    st.subheader("⚠️ Risk Factors")
    col1, col2 = st.columns(2)
    with col1:
        st.write("🔴 High Risk" if contract == "Month-to-month" else "🟢 Safe", "— Contract Type")
        st.write("🔴 High Risk" if tenure < 12 else "🟢 Safe", "— Tenure")
        st.write("🔴 High Risk" if internet == "Fiber optic" else "🟢 Safe", "— Internet Service")
    with col2:
        st.write("🔴 High Risk" if monthly > 65 else "🟢 Safe", "— Monthly Charges")
        st.write("🔴 High Risk" if security == "No" else "🟢 Safe", "— Online Security")
        st.write("🔴 High Risk" if payment == "Electronic check" else "🟢 Safe", "— Payment Method")

else:
    st.info("👈 Fill in customer details and click **Predict Churn**")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", "7,032")
    col2.metric("Churn Rate", "26.6%")
    col3.metric("Best Model AUC", "0.9387")
    col4.metric("Features Used", "30")