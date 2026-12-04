"""Shared helpers for the Bank Marketing Streamlit app."""
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = "bank-full.csv"


@st.cache_data
def load_raw():
    return pd.read_csv(DATA_PATH, sep=";")


@st.cache_data
def prepare(test_size=0.2, seed=42):
    """Same preprocessing as the notebook."""
    data = load_raw().drop(columns=["duration"])          # leakage
    data["y"] = (data["y"] == "yes").astype(int)
    data["was_contacted_before"] = (data["pdays"] != -1).astype(int)
    data["pdays"] = data["pdays"].replace(-1, 0)
    X, y = data.drop(columns="y"), data["y"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    return X_train, X_test, y_train, y_test


def column_groups(X):
    cat = X.select_dtypes(include=["object", "string"]).columns.tolist()
    num = X.select_dtypes(include="number").columns.tolist()
    return num, cat


def build_model(name, params, X):
    num, cat = column_groups(X)
    onehot = OneHotEncoder(handle_unknown="ignore")
    if name == "Logistic Regression":
        prep = ColumnTransformer([("num", StandardScaler(), num), ("cat", onehot, cat)])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=params["C"])
    elif name == "Decision Tree":
        prep = ColumnTransformer([("num", "passthrough", num), ("cat", onehot, cat)])
        clf = DecisionTreeClassifier(class_weight="balanced", random_state=42,
                                     max_depth=params["max_depth"],
                                     min_samples_leaf=params["min_samples_leaf"])
    else:
        prep = ColumnTransformer([("num", "passthrough", num), ("cat", onehot, cat)])
        clf = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1,
                                     n_estimators=params["n_estimators"],
                                     max_depth=params["max_depth"],
                                     min_samples_leaf=params["min_samples_leaf"])
    return Pipeline([("prep", prep), ("clf", clf)])


# Best hyperparameters found with GridSearchCV in the notebook
# (update these after you run the notebook on the full data)
BEST_PARAMS = {
    "Logistic Regression": {"C": 0.1},
    "Decision Tree": {"max_depth": 8, "min_samples_leaf": 50},
    "Random Forest": {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 5},
}


def evaluate(model, X_test, y_test):
    from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {"Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "AUC": roc_auc_score(y_test, proba)}


@st.cache_resource
def train_best(name):
    X_train, X_test, y_train, y_test = prepare()
    model = build_model(name, BEST_PARAMS[name], X_train).fit(X_train, y_train)
    return model
