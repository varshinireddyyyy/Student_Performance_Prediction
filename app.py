
import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# Page settings
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# Load dataset and train model
data = pd.read_csv("student_data.csv")

X = data[[
    "Hours_Studied",
    "Attendance",
    "Previous_Score",
    "Sleep_Hours"
]]

y = data["Final_Result"]

model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

# Website heading
st.title("🎓 Student Performance Prediction System")
st.write("Enter student details to predict the final result.")

st.divider()

# Input fields
st.subheader("Enter Student Details")

hours = st.number_input(
    "Study Hours per Day",
    min_value=0.0,
    max_value=24.0,
    value=5.0
)

attendance = st.number_input(
    "Attendance Percentage",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)

previous = st.number_input(
    "Previous Exam Score",
    min_value=0.0,
    max_value=100.0,
    value=60.0
)

sleep = st.number_input(
    "Sleep Hours",
    min_value=0.0,
    max_value=24.0,
    value=7.0
)

# Prediction button
if st.button("Predict Student Result"):

    new_student = pd.DataFrame([{
        "Hours_Studied": hours,
        "Attendance": attendance,
        "Previous_Score": previous,
        "Sleep_Hours": sleep
    }])

    result = model.predict(new_student)[0]

    st.subheader("Prediction Result")

    if result == "Pass":
        st.success("🎉 Predicted Result: PASS")
    else:
        st.error("Predicted Result: FAIL")

    st.caption(
        "This is a demonstration prediction based on the sample dataset."
    )
