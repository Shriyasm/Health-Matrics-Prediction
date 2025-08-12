import streamlit as st
import pickle
import numpy as np

# Load the pre-trained pipeline/model
model = pickle.load(open('pipe.pkl', 'rb'))

# Title and Description
st.title("Health Metrics Prediction")
st.write("This app predicts Systolic, Diastolic, Stress Level, and Heart Rate based on user inputs.")

# Collecting user input
age = st.number_input("Age", min_value=0, max_value=120, value=30)
sleep_duration = st.slider("Sleep Duration (hours)", 0, 12, 7)
physical_activity = st.slider("Physical Activity Level (1-10)", 1, 10, 5)
stress_level = st.slider("Stress Level (1-10)", 1, 10, 5)
daily_steps = st.number_input("Daily Steps", min_value=0, max_value=10, value=10)

# Prepare the input data as a 2D array for prediction with 5 features
input_data = np.array([[age, sleep_duration, physical_activity, stress_level, daily_steps]])

# Make predictions when the button is clicked
if st.button("Predict"):
    try:
        prediction = model.predict(input_data)

        # Assuming your model predicts multiple outputs at once, extract them as needed
        st.subheader("Predicted Health Metrics")
        st.write(f"Systolic: {prediction[0][0]}")
        st.write(f"Diastolic: {prediction[0][1]}")
        st.write(f"Stress Level: {prediction[0][2]}")
        st.write(f"Heart Rate: {prediction[0][3]}")

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
