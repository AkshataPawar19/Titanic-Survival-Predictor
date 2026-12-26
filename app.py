from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]
MODEL_PATH = Path(__file__).parent / "model.joblib"

st.set_page_config(page_title="Titanic Survival Predictor")
st.title("Titanic Survival Predictor")
st.write("Choose the passenger details to estimate survival.")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file is missing. Please upload model.joblib.")
    st.stop()
except Exception:
    st.error("The model could not be loaded. Check the model and package versions.")
    st.stop()

pclass = st.selectbox("Ticket class", [1, 2, 3])
sex = st.radio("Sex", ["Female", "Male"], horizontal=True)
age = st.slider("Age (years)", 0, 80, 30)
fare = st.slider("Ticket fare", 0.0, 600.0, 30.0, 1.0)

if st.button("Predict"):
    row = pd.DataFrame(
        [[pclass, 1 if sex == "Female" else 0, age, fare]],
        columns=FEATURES
    )

    try:
        probabilities = model.predict_proba(row)[0]
        survival_index = list(model.classes_).index(1)
        chance = probabilities[survival_index]
        st.metric("Estimated chance of survival", f"{chance:.1%}")
    except (ValueError, TypeError, IndexError):
        st.error("Prediction failed. Check the inputs and model features.")

st.caption(
    "Educational example: a Decision Tree trained on historical "
    "Titanic passenger data. The estimate is not advice."
)
