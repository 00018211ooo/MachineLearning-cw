import streamlit as st
from helpers import load_data

st.set_page_config(page_title="SBA Loan Risk", layout="wide")
df = load_data()

st.title("SBA 7(a) Loan Risk Dashboard")
st.write("Which US government-backed small business loans are likely to fail? "
         "Data: SBA 7(a) FOIA file, loans approved from fiscal year 2020 with a known outcome.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Loans analysed", f"{len(df):,}")
c2.metric("Charge-off rate", f"{df['charged_off'].mean():.1%}")
c3.metric("Median loan size", f"${df['GrossApproval'].median():,.0f}")
c4.metric("Median interest rate", f"{df['InitialInterestRate'].median():.2f}%")

group = st.selectbox("Show charge-off rate by",
                     ["BusinessAge", "BusinessType", "industry", "ProjectState", "ProcessingMethod"])
st.bar_chart(df.groupby(group)["charged_off"].mean().sort_values(ascending=False).head(15))
st.caption("Use the menu on the left for data exploration, preparation, models and evaluation.")