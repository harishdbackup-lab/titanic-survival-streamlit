from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from schema import FEATURES

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Titanic Survival Explorer", page_icon="🚢", layout="centered")

@st.cache_resource
def load_model():
    # Load only the trusted model bundled with this app.
    return joblib.load(ROOT / "model.joblib")

model = load_model()
st.title("Titanic Survival Explorer")
st.write("Explore how a decision tree predicts survival for a hypothetical passenger.")
st.caption("Use hypothetical values only. No names or contact details are collected.")

with st.sidebar:
    st.header("Passenger settings")
    pclass = st.select_slider("Ticket class", options=[1, 2, 3], value=3)
    age = st.slider("Age (years)", 0, 80, 28)
    sibsp = st.slider("Siblings / spouses aboard", 0, 8, 0)
    parch = st.slider("Parents / children aboard", 0, 6, 0)
    fare = st.slider("Fare (historical pounds)", 0.0, 512.0, 15.0, 0.5)
    sex = st.selectbox("Recorded sex", ["male", "female"])
    embarked = st.selectbox("Embarkation port", ["S", "C", "Q"],
                            format_func=lambda x: {"S":"Southampton", "C":"Cherbourg", "Q":"Queenstown"}[x])

row = {"pclass": pclass, "age": age, "sibsp": sibsp, "parch": parch,
       "fare": fare, "sex": sex, "embarked": embarked}
if not (1 <= pclass <= 3 and 0 <= age <= 80 and 0 <= sibsp <= 8
        and 0 <= parch <= 6 and 0 <= fare <= 512 and sex in {"male", "female"}
        and embarked in {"S", "C", "Q"}):
    st.error("Please choose valid passenger settings.")
    st.stop()
inputs = pd.DataFrame([row], columns=FEATURES)
prediction = int(model.predict(inputs)[0])
probability = float(model.predict_proba(inputs)[0, list(model.classes_).index(1)])

st.subheader("Live prediction")
st.metric("Predicted outcome", "Survived" if prediction == 1 else "Did not survive")
st.metric("Estimated survival probability", f"{probability:.1%}")
st.progress(probability)
st.caption("The probability is the surviving fraction in the tree leaf. It may be poorly calibrated.")
with st.expander("View model details"):
    st.write("A depth-4 decision tree trained on the Seaborn Titanic dataset.")
    st.write("Held-out accuracy was 77.65% on 179 passengers. Results vary by split.")
    st.write("Historical data reflects social inequalities and one disaster. This is an educational demonstration.")
