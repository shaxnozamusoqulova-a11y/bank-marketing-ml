import pandas as pd
import streamlit as st
from utils import load_raw, prepare, train_best

st.title("Predict for a New Client")
df = load_raw().drop(columns=["duration", "y"])
X_train, _, _, _ = prepare()
name = st.selectbox("Model", ["Random Forest", "Logistic Regression", "Decision Tree"])
model = train_best(name)

row = {}
cols = st.columns(3)
for i, c in enumerate([c for c in df.columns]):
    box = cols[i % 3]
    if df[c].dtype.kind in "if":
        row[c] = box.number_input(c, value=float(df[c].median()))
    else:
        row[c] = box.selectbox(c, sorted(df[c].unique()))
row["was_contacted_before"] = int(row["pdays"] != -1)
row["pdays"] = 0 if row["pdays"] == -1 else row["pdays"]
if st.button("Predict"):
    X_new = pd.DataFrame([row])[X_train.columns]
    p = model.predict_proba(X_new)[0, 1]
    st.metric("Probability of subscribing", f"{p:.1%}")
    st.write("Prediction:", "YES" if p >= 0.5 else "NO")
