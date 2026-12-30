"""Demo: expected claims, claim cost and pure premium of one motor policy.

    uv sync --extra app
    uv run streamlit run streamlit_app.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from claims import frequency as fr  # noqa: E402
from claims import severity as sv  # noqa: E402
from claims.data import CATEGORICAL, FEATURES, build_policies, claims_table, clean, load_tables  # noqa: E402
from claims.plots import BLUE, GREY, INK  # noqa: E402

st.set_page_config(page_title="Motor claim risk", layout="wide")

PROFILES = {
    "Average driver": dict(DrivAge=45, BonusMalus=50, VehAge=6, VehPower=6, Density=400),
    "Young driver": dict(DrivAge=20, BonusMalus=100, VehAge=8, VehPower=5, Density=1500),
    "Several past claims": dict(DrivAge=38, BonusMalus=120, VehAge=4, VehPower=7, Density=3000),
}


def money(x: float) -> str:
    return f"{x:,.0f}".replace(",", "'") + " EUR"


@st.cache_resource(show_spinner="First start: download the data and train the models (about one minute)")
def train():
    freq, sev = load_tables()
    df = clean(build_policies(freq, sev))
    claims = claims_table(df, sev)
    frequency = fr.fit_model("LightGBM", df)
    factor = fr.balance(frequency.predict(df[FEATURES]), df["Claims"].to_numpy(), df["Exposure"].to_numpy())
    severity = sv.SeverityModel().fit(claims)
    premium = factor * frequency.predict(df[FEATURES]) * severity.predict(df)
    limits = np.quantile(claims["ClaimAmount"], [0.5, 0.9, 0.99])
    return df, frequency, factor, severity, premium, limits


df, frequency, factor, severity, portfolio, limits = train()

st.title("What does this policy cost on average?")
left, right = st.columns([1, 2], gap="large")

with left:
    start = PROFILES[st.selectbox("Start from", list(PROFILES))]
    policy = {
        "DrivAge": st.slider("Age of the driver", 18, 90, start["DrivAge"]),
        "BonusMalus": st.slider("Bonus-malus (50 is best, 100 is the entry level)", 50, 150, start["BonusMalus"]),
        "VehAge": st.slider("Age of the vehicle", 0, 25, start["VehAge"]),
        "VehPower": st.slider("Power class", 4, 15, start["VehPower"]),
    }
    density = st.number_input("Inhabitants per km²", 1, 27_000, start["Density"])
    for column in CATEGORICAL:
        levels = df[column].cat.categories
        policy[column] = st.selectbox({"VehBrand": "Brand group", "VehGas": "Fuel", "Region": "Region"}[column], levels,
                                      index=int(np.argmax(levels == df[column].mode()[0])))

row = pd.DataFrame([{**policy, "LogDensity": np.log(density)}])[FEATURES]
for column in CATEGORICAL:
    row[column] = pd.Categorical(row[column], categories=df[column].cat.categories)
rate = factor * float(frequency.predict(row)[0])
cost = float(severity.predict(row)[0])
premium = rate * cost
rank = np.average(portfolio < premium, weights=df["Exposure"])

with right:
    a, b, c = st.columns(3)
    a.metric("Claims per year", f"{rate:.3f}", f"one in {1 / rate:.0f} years", delta_color="off")
    b.metric("Average cost of a claim", money(cost))
    c.metric("Pure premium per year", money(premium), f"higher than {rank:.0%} of the portfolio", delta_color="off")

    fig, ax = plt.subplots(figsize=(8, 3.2))
    bins = np.linspace(0, np.quantile(portfolio, 0.99), 60)
    ax.hist(portfolio, bins=bins, weights=df["Exposure"], color=BLUE, alpha=0.5)
    ax.axvline(premium, color=INK, lw=2)
    ax.set(xlabel="Pure premium (EUR per year)", ylabel="Policy years", title="This policy in the portfolio")
    ax.tick_params(colors=GREY)
    st.pyplot(fig)

    st.markdown(
        f"Half of all claims cost less than {money(limits[0])}, 90% less than {money(limits[1])} and 99% less than "
        f"{money(limits[2])}. The policy features explain below 1% of the differences in claim cost, so these limits "
        "are the same for every policy."
    )
    st.caption(
        "Pure premium is the expected claim cost. It contains no costs, no margin and no safety loading. "
        "Data: freMTPL2, French motor liability insurance. The model is a demonstration and no tariff."
    )
