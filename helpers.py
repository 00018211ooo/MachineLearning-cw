import joblib
import pandas as pd
import streamlit as st

NUM_FEATURES = ["GrossApproval", "guarantee_share", "InitialInterestRate",
                "TermInMonths", "JobsSupported", "is_franchise"]
CAT_FEATURES = ["industry", "BusinessType", "BusinessAge", "ProcessingMethod",
                "FixedorVariableInterestInd", "RevolverStatus", "CollateralInd", "ProjectState"]
FEATURES = NUM_FEATURES + CAT_FEATURES


@st.cache_data
def load_data():
    return pd.read_csv("data/loans_clean.csv", dtype={c: str for c in CAT_FEATURES})


@st.cache_resource
def load_model(name):
    return joblib.load(f"models/{name}.joblib")