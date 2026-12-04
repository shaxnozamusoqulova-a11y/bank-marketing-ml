import numpy as np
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
    return out.sort_values("probability", ascending=False).reset_index(drop=True)


scored = get_scored()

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
st.caption("Computed on the held-out test set (9,043 clients). 'subscribed' is the true outcome, "
           "shown only to check the ranking; in real use it would not be known in advance. "
           "Costs and profit are example assumptions you can change.")
