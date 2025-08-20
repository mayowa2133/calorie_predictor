# app.py

import streamlit as st
import pandas as pd
import joblib

# --- Load the Model and Columns ---
# This is done once when the app starts
try:
    model_data = joblib.load('src/calorie_predictor_model.pkl')
    model = model_data['model']
    model_columns = model_data['columns']
except FileNotFoundError:
    st.error("Model file not found. Please run `src/model.py` to train and save the model.")
    st.stop()

# --- Streamlit App Interface ---
st.title("Calorie Loss Predictor")
st.write("""
Enter your activity details to predict the number of calories burned. 
This model was trained on a synthetic dataset for demonstration purposes.
""")

# --- User Input Widgets ---
# Use columns to organize the layout
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 80, 25)
    weight = st.slider("Weight (kg)", 40, 120, 70)
    duration = st.slider("Duration (minutes)", 5, 120, 30)

with col2:
    heart_rate = st.slider("Heart Rate (bpm)", 60, 180, 120)
    gender = st.selectbox("Gender", ["Male", "Female"])
    activity_type = st.selectbox("Activity Type", ["Running", "Walking", "Cycling", "Swimming", "Weightlifting"])

# --- Prediction Logic ---
if st.button("Predict Calories Burned"):
    # 1. Create a DataFrame from the user's input
    input_data = {
        'Duration': [duration],
        'Heart_Rate': [heart_rate],
        'Age': [age],
        'Weight': [weight],
        'Gender_Male': [1 if gender == "Male" else 0],
        'Activity_Type_Cycling': [1 if activity_type == "Cycling" else 0],
        'Activity_Type_Running': [1 if activity_type == "Running" else 0],
        'Activity_Type_Swimming': [1 if activity_type == "Swimming" else 0],
        'Activity_Type_Walking': [1 if activity_type == "Walking" else 0],
        'Activity_Type_Weightlifting': [1 if activity_type == "Weightlifting" else 0]
    }
    input_df = pd.DataFrame(input_data)
    
    # 2. Reorder columns to match the model's training order
    # This is a crucial step!
    input_df = input_df[model_columns]

    # 3. Make the prediction
    prediction = model.predict(input_df)
    
    # 4. Display the result
    st.success(f"Predicted Calories Burned: {prediction[0]:.2f} kcal")