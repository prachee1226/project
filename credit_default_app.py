import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score
import numpy as np

# Load the dataset
url = "UCI_Credit_Card.csv"
column_names = ['ID', 'LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE', 'PAY_0', 'PAY_2', 
                'PAY_3', 'PAY_4', 'PAY_5', 'DEFAULT']
data = pd.read_csv(url, header=1, names=column_names)

# Features and target variable
X = data[['LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE', 'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5']]
y = data['DEFAULT']  # Target variable indicating default status

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Function to evaluate and train the chosen model
@st.cache_resource
def evaluate_model(model_name):
    if model_name == 'Linear Regression':
        model = LinearRegression()
    elif model_name == 'Random Forest':
        model = RandomForestRegressor(random_state=42)
    elif model_name == 'Gradient Boosting':
        model = GradientBoostingRegressor(random_state=42)
    elif model_name == 'Logistic Regression':
        model = LogisticRegression(random_state=42, max_iter=1000)
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # For classification accuracy (treat values > 0.5 as 'default' (1) and <= 0.5 as 'non-default' (0))
    if model_name == 'Logistic Regression':
        y_pred_class = np.where(y_pred > 0.5, 1, 0)  # Apply 0.5 threshold to probabilities
    else:
        y_pred_class = np.where(y_pred > 0.5, 1, 0)  # Convert regression outputs to binary classification
    
    accuracy = accuracy_score(y_test, y_pred_class)
    
    # Evaluate the model
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    return model, accuracy, mse, mae, r2

# --- Streamlit App UI ---
import streamlit as st
import numpy as np

# Page Configuration
st.set_page_config(
    page_title="💳 Credit Default Prediction System",
    page_icon="💰",
    layout="wide"
)

# Custom CSS for Styling
st.markdown("""
    <style>
        .main {
            background-color: #F9FAFB;
        }
        h1 {
            color: #2C3E50;
            text-align: center;
            font-family: 'Helvetica Neue', sans-serif;
        }
        h3 {
            color: #34495E;
            font-family: 'Helvetica Neue', sans-serif;
        }
        .metric-container {
            text-align: center;
            padding: 20px;
            border-radius: 15px;
            background: linear-gradient(145deg, #E8F6F3, #FDFEFE);
            box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
        }
        .prediction-box {
            padding: 25px;
            border-radius: 15px;
            margin-top: 25px;
            text-align: center;
            font-size: 18px;
            color: white;
        }
    </style>
""", unsafe_allow_html=True)

# --- HEADER ---
st.markdown("<h1>💳 Credit Default Prediction System</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:gray; font-size:17px;'>An intelligent system to predict customer credit card defaults using machine learning models.</p>", unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)

# --- SIDEBAR ---
st.sidebar.header("⚙️ Model Configuration")
model_name = st.sidebar.radio(
    "Select a Machine Learning Model:",
    ('Linear Regression', 'Random Forest', 'Gradient Boosting'),
    help="Choose which model you want to evaluate and use for prediction."
)

# --- MODEL EVALUATION ---
model, accuracy, mse, mae, r2 = evaluate_model(model_name)

st.subheader("📊 Model Evaluation Summary")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"<div class='metric-container'><h3>Accuracy</h3><h2>{accuracy*100:.2f}%</h2></div>", unsafe_allow_html=True)
with col2:
    st.markdown(f"<div class='metric-container'><h3>MSE</h3><h2>{mse:.4f}</h2></div>", unsafe_allow_html=True)
with col3:
    st.markdown(f"<div class='metric-container'><h3>MAE</h3><h2>{mae:.4f}</h2></div>", unsafe_allow_html=True)
with col4:
    st.markdown(f"<div class='metric-container'><h3>R² Score</h3><h2>{r2:.4f}</h2></div>", unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

# --- INPUT FORM ---
st.subheader("🧾 Enter Customer Information")

col1, col2 = st.columns(2)

with col1:
    limit_bal = st.number_input("💰 Credit Limit (LIMIT_BAL)", min_value=1000, value=10000)
    sex = st.selectbox("👤 Gender (SEX)", options=[1, 2], format_func=lambda x: 'Male' if x == 1 else 'Female')
    education = st.selectbox("🎓 Education Level", options=[1, 2, 3, 4],
                             format_func=lambda x: ['Graduate School', 'University', 'High School', 'Others'][x-1])
    marriage = st.selectbox("💍 Marital Status", options=[1, 2, 3],
                            format_func=lambda x: ['Married', 'Single', 'Others'][x-1])
    age = st.slider("🎂 Age", min_value=18, max_value=100, value=30)

with col2:
    pay_0 = st.number_input("📆 Payment Status (PAY_0)", min_value=-2, max_value=8, value=0)
    pay_2 = st.number_input("📆 Payment Status (PAY_1)", min_value=-2, max_value=8, value=0)
    pay_3 = st.number_input("📆 Payment Status (PAY_2)", min_value=-2, max_value=8, value=0)
    pay_4 = st.number_input("📆 Payment Status (PAY_3)", min_value=-2, max_value=8, value=0)
    pay_5 = st.number_input("📆 Payment Status (PAY_4)", min_value=-2, max_value=8, value=0)

st.markdown("<hr>", unsafe_allow_html=True)

# --- PREDICTION SECTION ---
# --- PREDICTION SECTION ---
if st.button("🚀 Predict Default Probability"):
    user_input = np.array([limit_bal, sex, education, marriage, age, pay_0, pay_2, pay_3, pay_4, pay_5]).reshape(1, -1)
    
    if model_name == 'Logistic Regression':
        prediction_prob = model.predict_proba(user_input)[0][1]
    else:
        prediction_prob = model.predict(user_input)[0]

    default_percentage = prediction_prob * 100
    non_default_percentage = (1 - prediction_prob) * 100

    if prediction_prob > 0.5:
        st.markdown(f"""
        <div class='prediction-box' style='background: linear-gradient(135deg, #E74C3C, #C0392B);'>
            <h2>❌ High Default Risk</h2>
            <p>Predicted Default Probability: <b>{default_percentage:.2f}%</b></p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class='prediction-box' style='background: linear-gradient(135deg, #27AE60, #1E8449);'>
            <h2>✅ Low Default Risk</h2>
            <p>Predicted Non-Default Probability: <b>{non_default_percentage:.2f}%</b></p>
        </div>
        """, unsafe_allow_html=True)

