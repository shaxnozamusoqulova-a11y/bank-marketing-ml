import streamlit as st
from utils import prepare

st.title("Preprocessing Choices")
st.markdown("""
- **Drop `duration`**: call length is only known after the call, so it would leak the outcome.
- **Target encoding**: `y` becomes 1 (yes) / 0 (no).
- **New feature `was_contacted_before`**: from `pdays` (-1 means never contacted); `pdays` -1 is set to 0.
- **One-hot encoding** for categorical columns (no artificial order between categories).
- **Standardisation** for Logistic Regression only (scale-sensitive); trees do not need it.
- **Stratified split** keeps the ~12% 'yes' share in both train and test sets.
- **Class weights = balanced** handle the class imbalance.
""")
test_size = st.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
X_train, X_test, y_train, y_test = prepare(test_size)
c1, c2 = st.columns(2)
c1.metric("Training rows", f"{len(X_train):,}")
c2.metric("Test rows", f"{len(X_test):,}")
st.write("Share of 'yes' in train:", round(float(y_train.mean()), 3),
         "| in test:", round(float(y_test.mean()), 3))
st.dataframe(X_train.head())
