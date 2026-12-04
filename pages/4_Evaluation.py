import pandas as pd
import streamlit as st
from utils import BEST_PARAMS, evaluate, prepare, train_best

st.title("Model Comparison (tuned hyperparameters)")
_, X_test, _, y_test = prepare()
rows = {}
for name in BEST_PARAMS:
    rows[name] = evaluate(train_best(name), X_test, y_test)
res = pd.DataFrame(rows).T
st.dataframe(res.round(3))
st.bar_chart(res[["Precision", "Recall", "F1", "AUC"]])
st.markdown("""
**Reading the table:** accuracy is misleading with ~12% positives, so the final model is
chosen mainly by F1 and AUC, with recall also considered because missing a likely
subscriber is costly in marketing.
""")
