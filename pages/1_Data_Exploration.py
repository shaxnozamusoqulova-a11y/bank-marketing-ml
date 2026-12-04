import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from utils import load_raw

st.title("Data Exploration")
df = load_raw()

st.write("Shape:", df.shape)
st.dataframe(df.head(10))
st.subheader("Summary statistics")
st.dataframe(df.describe().round(2))
st.write("Missing values:", int(df.isna().sum().sum()),
         "| Duplicates:", int(df.duplicated().sum()))

st.subheader("Target balance")
fig, ax = plt.subplots(figsize=(4, 3))
sns.countplot(data=df, x="y", ax=ax)
st.pyplot(fig)

st.subheader("Distribution of a numeric feature")
num_cols = df.select_dtypes(include="number").columns.tolist()
col = st.selectbox("Feature", num_cols)
fig, ax = plt.subplots(figsize=(6, 3))
sns.histplot(data=df, x=col, hue="y", bins=30, ax=ax)
st.pyplot(fig)

st.subheader("Subscription rate by category")
cat_cols = df.select_dtypes(include=["object", "string"]).columns.drop("y").tolist()
cat = st.selectbox("Category", cat_cols)
rate = df.groupby(cat)["y"].apply(lambda s: (s == "yes").mean()).sort_values()
st.bar_chart(rate)

st.subheader("Correlation heatmap (numeric features)")
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
st.pyplot(fig)
