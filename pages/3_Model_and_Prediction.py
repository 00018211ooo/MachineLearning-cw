import pandas as pd
import streamlit as st
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from helpers import load_data, load_model, FEATURES

st.title("Model Training and Prediction")
df = load_data()

st.subheader("Train a decision tree yourself")
depth = st.slider("Maximum depth of the tree", 2, 15, 8)
if st.button("Train"):
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["charged_off"], test_size=0.2, stratify=df["charged_off"], random_state=42)
    pipe = clone(load_model("decision_tree")).set_params(model__max_depth=depth)
    pipe.fit(X_train, y_train)
    auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
    st.metric("ROC AUC on hidden loans", f"{auc:.3f}")

st.subheader("Predict one loan")
names = {"Random Forest": "random_forest", "Decision Tree": "decision_tree",
         "Logistic Regression": "logistic_regression"}
model = load_model(names[st.selectbox("Model", list(names))])

c1, c2, c3 = st.columns(3)
loan = {
    "GrossApproval": c1.number_input("Loan amount ($)", 1000, 5000000, 150000, step=1000),
    "guarantee_share": c2.slider("Share guaranteed by SBA", 0.0, 1.0, 0.75),
    "InitialInterestRate": c3.number_input("Interest rate (%)", 0.1, 20.0, 7.0),
    "TermInMonths": c1.number_input("Term (months)", 1, 360, 120),
    "JobsSupported": c2.number_input("Jobs supported", 0, 600, 5),
    "is_franchise": int(c3.checkbox("Franchise")),
}
for col in [c for c in FEATURES if c not in loan]:
    loan[col] = st.selectbox(col, sorted(df[col].dropna().unique()))

if st.button("Predict"):
    prob = model.predict_proba(pd.DataFrame([loan])[FEATURES])[0, 1]
    st.metric("Estimated risk score for charge-off", f"{prob:.1%}")
    st.caption("A relative risk score from balanced training, not an exact probability.")