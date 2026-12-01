import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from helpers import load_data

st.title("Data Exploration")
df = load_data()

st.subheader("Sample of the loans")
st.dataframe(df.head(50))

st.subheader("Summary statistics")
st.dataframe(df.describe())

num_cols = ["GrossApproval", "guarantee_share", "InitialInterestRate", "TermInMonths", "JobsSupported"]
col = st.selectbox("Pick a number column", num_cols)

left, right = st.columns(2)
fig, ax = plt.subplots()
sns.histplot(df[col], bins=40, ax=ax)
left.pyplot(fig)

fig, ax = plt.subplots()
sns.boxplot(data=df, x="charged_off", y=col, ax=ax)
right.pyplot(fig)

st.subheader("Correlation matrix")
fig, ax = plt.subplots()
sns.heatmap(df[num_cols + ["charged_off"]].corr(), annot=True, fmt=".2f",
            cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
st.pyplot(fig)