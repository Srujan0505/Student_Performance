
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

model = joblib.load("student_performance_model.pkl")

st.title("🎓 Student Performance Prediction")

st.write(
    "Predict student academic performance "
    "using Machine Learning."
)

st.divider()

st.subheader("Enter Student Details")

col1, col2 = st.columns(2)

with col1:
    g1 = st.number_input(
        "First Period Grade (G1)",
        min_value=0,
        max_value=20,
        value=10
    )

    studytime = st.selectbox(
        "Weekly Study Time",
        [1, 2, 3, 4]
    )

    failures = st.selectbox(
        "Previous Failures",
        [0, 1, 2, 3]
    )

    medu = st.selectbox(
        "Mother's Education",
        [0, 1, 2, 3, 4]
    )

with col2:
    g2 = st.number_input(
        "Second Period Grade (G2)",
        min_value=0,
        max_value=20,
        value=10
    )

    absences = st.number_input(
        "Number of Absences",
        min_value=0,
        max_value=100,
        value=0
    )

    fedu = st.selectbox(
        "Father's Education",
        [0, 1, 2, 3, 4]
    )

    goout = st.selectbox(
        "Going Out Frequency",
        [1, 2, 3, 4, 5]
    )

st.divider()

if st.button("Predict Student Performance", use_container_width=True):

    input_data = pd.DataFrame(
        [[g1, g2, studytime, absences,
          failures, medu, fedu, goout]],
        columns=[
            'G1', 'G2', 'studytime', 'absences',
            'failures', 'Medu', 'Fedu', 'goout'
        ]
    )

    prediction = model.predict(input_data)[0]

    prediction = max(0, min(20, prediction))

    st.subheader("Prediction Result")

    st.metric(
        "Predicted Final Grade",
        f"{prediction:.2f} / 20"
    )

    if prediction >= 15:
        st.success("High Performance")

    elif prediction >= 10:
        st.info("Average Performance")

    else:
        st.warning("Needs Improvement")

    st.caption(
        "Prediction generated using a trained "
        "Random Forest Machine Learning model."
    )

st.divider()

st.caption(
    "Developed using Python, Streamlit and Machine Learning."
)
