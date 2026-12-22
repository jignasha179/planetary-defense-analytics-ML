
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Planetary Defense Analytics",
    page_icon="🪐",
    layout="wide"
)

st.title("🪐 Planetary Defense Analytics")
st.write(
    "Classifying and Predicting Asteroid Properties"
)

page = st.sidebar.selectbox(
    "Navigation",
    [
        "Dashboard",
        "PHA Classification",
        "Diameter Regression"
    ]
)

if page == "Dashboard":
    st.header("Asteroid Analytics Dashboard")
    st.write("Explore NASA asteroid data and model predictions.")

elif page == "PHA Classification":
    st.header("Potentially Hazardous Asteroid Classification")
    st.info("PHA prediction interface will be added here.")

elif page == "Diameter Regression":
    st.header("Asteroid Diameter Prediction")
    st.info("Diameter prediction interface will be added here.")
