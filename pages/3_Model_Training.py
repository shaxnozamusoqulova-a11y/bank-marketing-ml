import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from utils import build_model, evaluate, prepare

st.title("Model Training and Inference")
X_train, X_test, y_train, y_test = prepare()

name = st.selectbox("Algorithm", ["Logistic Regression", "Decision Tree", "Random Forest"])
if name == "Logistic Regression":
    params = {"C": st.select_slider("C (inverse regularisation)", [0.01, 0.1, 1, 10], value=0.1)}
elif name == "Decision Tree":
    params = {"max_depth": st.slider("max_depth", 2, 15, 5),
              "min_samples_leaf": st.slider("min_samples_leaf", 1, 100, 10)}
else:
    params = {"n_estimators": st.slider("n_estimators", 50, 300, 100, 50),
              "max_depth": st.slider("max_depth", 3, 20, 10),
              "min_samples_leaf": st.slider("min_samples_leaf", 1, 50, 5)}

if st.button("Train model"):
    with st.spinner("Training..."):
        model = build_model(name, params, X_train).fit(X_train, y_train)
    st.session_state["model"] = (name, model)

if "model" in st.session_state:
    name, model = st.session_state["model"]
    st.success(f"Trained: {name}")
    st.dataframe({k: [round(v, 3)] for k, v in evaluate(model, X_test, y_test).items()})
    c1, c2 = st.columns(2)
    fig, ax = plt.subplots(figsize=(4, 3))
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=ax)
    c1.pyplot(fig)
    fig, ax = plt.subplots(figsize=(4, 3))
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
    c2.pyplot(fig)
