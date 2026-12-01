import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import train_test_split
from helpers import load_data, load_model, FEATURES

st.title("Model Evaluation")

results = pd.read_csv("data/model_results.csv", index_col="Model")
st.subheader("Scorecard on 16,545 hidden loans")
st.dataframe(results)
st.bar_chart(results["ROC AUC"])

df = load_data()
_, X_test, _, y_test = train_test_split(
    df[FEATURES], df["charged_off"], test_size=0.2, stratify=df["charged_off"], random_state=42)

names = {"Random Forest": "random_forest", "Decision Tree": "decision_tree",
         "Logistic Regression": "logistic_regression"}
choice = st.selectbox("Model", list(names))
model = load_model(names[choice])

left, right = st.columns(2)
fig, ax = plt.subplots()
ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=ax, colorbar=False)
left.pyplot(fig)

fig, ax = plt.subplots()
RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
right.pyplot(fig)