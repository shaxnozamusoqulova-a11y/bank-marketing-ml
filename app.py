import streamlit as st
from utils import load_raw

st.set_page_config(page_title="Bank Marketing ML", layout="wide")
st.title("Predicting Term-Deposit Subscription")
st.write("Module 6COSC017C – Machine Learning and Data Analytics (CW1)")

st.subheader("Research question")
st.write("Which client and contact features predict whether a client subscribes to a "
         "term deposit, and how do class imbalance and the leaky 'call duration' "
         "feature affect model reliability?")

df = load_raw()
c1, c2, c3 = st.columns(3)
c1.metric("Records", f"{df.shape[0]:,}")
c2.metric("Features", df.shape[1] - 1)
c3.metric("Subscribed (yes)", f"{(df['y'] == 'yes').mean():.1%}")

st.subheader("Dataset")
st.write("UCI Bank Marketing (direct marketing campaigns of a Portuguese bank). "
         "Source: https://archive.ics.uci.edu/dataset/222")
st.info("Use the pages in the left sidebar: Data Exploration, Preprocessing, "
        "Model Training, Evaluation and Prediction.")
