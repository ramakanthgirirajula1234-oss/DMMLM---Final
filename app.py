import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load('gradient_boosting_model.pkl')

# Set up the Streamlit app title and description
st.title("Heart Disease Prediction App")
st.write("Enter the patient's details to predict the likelihood of heart disease.")

# Create input fields for the features
age = st.number_input("Age", min_value=0, max_value=120, value=50)
sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Male" if x == 1 else "Female")
chest_pain_type = st.selectbox("Chest Pain Type", options=[0, 1, 2, 3], format_func=lambda x: ["ASY", "ATA", "NAP", "TA"][x])
resting_bp = st.number_input("Resting Blood Pressure", min_value=0, max_value=200, value=120)
cholesterol = st.number_input("Cholesterol", min_value=0, max_value=600, value=200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
resting_ecg = st.selectbox("Resting ECG", options=[0, 1, 2], format_func=lambda x: ["LVH", "Normal", "ST"][x])
max_hr = st.number_input("Maximum Heart Rate Achieved", min_value=0, max_value=220, value=150)
exercise_angina = st.selectbox("Exercise Induced Angina", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
oldpeak = st.number_input("Oldpeak", min_value=-5.0, max_value=10.0, value=0.0)
st_slope = st.selectbox("ST Slope", options=[0, 1, 2], format_func=lambda x: ["Down", "Flat", "Up"][x])


# Create a button to make predictions
if st.button("Predict Heart Disease"):
    # Prepare the input data as a pandas DataFrame
    input_data = pd.DataFrame([[age, sex, chest_pain_type, resting_bp, cholesterol, fasting_bs, resting_ecg, max_hr, exercise_angina, oldpeak, st_slope]],
                              columns=['Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope'])

    # Make the prediction
    prediction = model.predict(input_data)

    # Display the prediction result
    if prediction[0] == 1:
        st.error("Based on the provided information, the model predicts the presence of Heart Disease.")
    else:
        st.success("Based on the provided information, the model predicts no Heart Disease.")
