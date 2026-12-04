import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from utils import prepare, train_best

st.title("Who to Call First")
st.write("The bank can only call so many clients. This page ranks clients by "
         "the Random Forest's predicted chance of subscribing and shows what "
         "calling the top of the list would achieve.")


@st.cache_resource
def get_scored():
    _, X_test, _, y_test = prepare()
    model = train_best("Random Forest")
    out = X_test.copy()
    out["probability"] = model.predict_proba(X_test)[:, 1]
    out["subscribed"] = np.asarray(y_test)
    out = out.sort_values("probability", ascending=False).reset_index(drop=True)
    return model, list(X_test.columns), out


def importance_by_variable(model, columns):
    names = model[:-1].get_feature_names_out()
    imp = model[-1].feature_importances_
    totals = {}
    for nm, v in zip(names, imp):
        base = nm.split("__")[-1]
        matches = [c for c in columns if base == c or base.startswith(c + "_")]
        key = max(matches, key=len) if matches else base
        totals[key] = totals.get(key, 0) + v
    return pd.Series(totals).sort_values(ascending=False)


model, input_cols, scored = get_scored()

n = st.slider("How many clients can your team call?", 50, 2000, 500, step=50)
c1, c2 = st.columns(2)
cost = c1.number_input("Cost of one call (EUR, assumption)", min_value=0.0, value=2.0)
value = c2.number_input("Profit from one subscription (EUR, assumption)", min_value=0.0, value=40.0)

top = scored.head(n)
hits = int(top["subscribed"].sum())
total = int(scored["subscribed"].sum())
base_rate = total / len(scored)
hit_rate = hits / n
profit = hits * value - n * cost
random_profit = n * base_rate * value - n * cost

m1, m2, m3 = st.columns(3)
m1.metric("Subscribers reached", f"{hits} of {total}", f"{hits / total:.0%} of all subscribers", delta_color="off")
m2.metric("Hit rate", f"{hit_rate:.1%}", f"{hit_rate / base_rate:.1f}x better than random calls", delta_color="off")
m3.metric("Estimated profit (EUR)", f"{profit:,.0f}", f"{profit - random_profit:,.0f} more than random", delta_color="off")

cols = [c for c in ["probability", "job", "age", "balance", "contact", "poutcome", "subscribed"] if c in top.columns]
st.subheader(f"Top {n} clients to call")
st.dataframe(top[cols].round(3), use_container_width=True)
st.download_button("Download this call list (CSV)", top[cols].round(3).to_csv(index=False).encode("utf-8"),
                   file_name="call_list.csv", mime="text/csv")
st.caption("Computed on the held-out test set (9,043 clients). 'subscribed' is the true outcome, "
           "shown only to check the ranking; in real use it would not be known in advance. "
           "Costs and profit are example assumptions you can change.")

st.subheader("What drives the prediction?")
try:
    imp = importance_by_variable(model, input_cols).head(10)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(imp.index, imp.values, color="#D9822B")
    ax.set_xlabel("Share of the Random Forest's decisions (feature importance)")
    st.pyplot(fig)
    st.caption("Importance shows which variables the model relies on most. It does not prove "
               "that a variable causes subscription.")
except Exception:
    st.info("Feature importance is not available for this model.")
