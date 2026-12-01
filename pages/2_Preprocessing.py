import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler
from helpers import load_data, NUM_FEATURES, CAT_FEATURES

st.title("Data Preparation")
df = load_data()

st.table(pd.DataFrame({
    "Step": ["Raw file", "Keep known outcomes", "Remove errors and duplicates",
             "New columns", "Remove leakage", "Scale numbers", "Encode categories"],
    "What was done": [
        "403,644 loans, 42 columns",
        "Paid in full or charged off only: 82,802 loans",
        "0% interest, 0-month term, duplicates: 82,725 loans left",
        "is_franchise, guarantee_share, industry (first 2 digits of NAICS)",
        "Dropped payoff date, charge-off date, charge-off amount, approval year",
        "StandardScaler on number columns",
        "One-hot encoding on category columns",
    ]}))

st.subheader("See what scaling does")
col = st.selectbox("Number column", NUM_FEATURES)
values = df[[col]]
if st.checkbox("Apply scaling"):
    values = pd.DataFrame(StandardScaler().fit_transform(values), columns=[col])
st.dataframe(values.describe().T)

st.subheader("See what one-hot encoding does")
cat = st.selectbox("Category column", CAT_FEATURES)
st.dataframe(pd.get_dummies(df[cat].head(8)))