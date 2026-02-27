import streamlit as st
import joblib
import pandas as pd

# Load model
model = joblib.load("grade_model.pkl")
scaler = joblib.load("scaler.pkl")  # remove if not used

st.title("🎓 Student Grade Prediction App")

st.write("Enter student details:")

# Input fields
age = st.number_input("Age", 10, 25)
gender = st.selectbox("Gender", [0, 1])
ethnicity = st.selectbox("Ethnicity", [0, 1, 2, 3])
parental_education = st.selectbox("Parental Education", [0, 1, 2, 3])
study_time = st.number_input("Study Time Weekly (hrs)", 0, 50)
absences = st.number_input("Absences", 0, 100)
tutoring = st.selectbox("Tutoring", [0, 1])
parental_support = st.selectbox("Parental Support", [0, 1, 2, 3])
extracurricular = st.selectbox("Extracurricular", [0, 1])
sports = st.selectbox("Sports", [0, 1])
music = st.selectbox("Music", [0, 1])
volunteering = st.selectbox("Volunteering", [0, 1])

if st.button("Predict Grade"):

    input_data = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Ethnicity": ethnicity,
        "ParentalEducation": parental_education,
        "StudyTimeWeekly": study_time,
        "Absences": absences,
        "Tutoring": tutoring,
        "ParentalSupport": parental_support,
        "Extracurricular": extracurricular,
        "Sports": sports,
        "Music": music,
        "Volunteering": volunteering
    }])

    # Apply scaling if used
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    grade_map = {0:"A", 1:"B", 2:"C", 3:"D"}

    st.success(f"Predicted Grade: {grade_map[prediction[0]]}")