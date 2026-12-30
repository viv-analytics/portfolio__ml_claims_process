"""Figures for the notebooks, in one style."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

FIGURES = Path(__file__).resolve().parents[2] / "reports" / "figures"
RESULTS = Path(__file__).resolve().parents[2] / "reports" / "results"
INK, BLUE, ORANGE, GREY = "#27304F", "#4C5FD5", "#D96C2C", "#9AA1B5"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": GREY, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlesize": 12, "legend.frameon": False,
})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    return fig


def block(policies, n_first=40_000, size=1_000):
    d = policies.head(n_first)
    k = np.arange(len(d)) // size
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(k.max() + 1) + .5
    ax.step(x, 100 * (d["ClaimNb"] > 0).groupby(k).mean(), where="mid", color=ORANGE, lw=2, label="Published claim count")
    ax.step(x, 100 * (d["Claims"] > 0).groupby(k).mean(), where="mid", color=BLUE, lw=2, label="Claims with an amount")
    ax.set(title="Every one of the first 9'387 policies has a claim", xlabel="Policies in file order (thousands)",
           ylabel="Policies with a claim (%)", ylim=(0, 104))
    ax.legend()
    return save(fig, "01_block")


def explained_bars(table):
    t = 100 * table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, .62 * len(t) + 1.3))
    ax.barh(t.index, t.explained, color=BLUE, height=.55)
    ax.errorbar(t.explained, range(len(t)), xerr=[t.explained - t.low, t.high - t.explained], fmt="none", ecolor=INK, lw=1.5)
    for i, r in enumerate(t.itertuples()):
        ax.annotate(f"{r.explained:.1f}%", (r.high, i), xytext=(6, -4), textcoords="offset points")
    ax.set(xlabel="Share of the Poisson deviance explained (%)", title="Boosting finds more than the GLM")
    return save(fig, "02_explained")


def calibration(tables: dict, unit="Claims per year", scale=1.0, name="02_calibration", title=None):
    fig, axes = plt.subplots(1, len(tables), figsize=(4.8 * len(tables), 4.4), sharey=True, squeeze=False)
    top = scale * max(t["high"].max() for t in tables.values()) * 1.05
    for ax, (label, t) in zip(axes[0], tables.items()):
        ax.plot([0, top], [0, top], color=GREY, ls="--", lw=1)
        ax.errorbar(scale * t.predicted, scale * t.actual, yerr=[scale * (t.actual - t.low), scale * (t.high - t.actual)],
                    fmt="o", color=BLUE)
        ax.set(title=label, xlabel=f"Predicted: {unit.lower()}")
    axes[0][0].set_ylabel(f"Actual: {unit.lower()}")
    if title:
        fig.suptitle(title, x=.01, ha="left", fontweight="bold")
    return save(fig, name)


def shapes(curves: dict):
    fig, axes = plt.subplots(1, len(curves), figsize=(4 * len(curves), 3.6), sharey=True)
    for ax, (feature, (x, lines)) in zip(axes, curves.items()):
        for (model, y), c in zip(lines.items(), [ORANGE, BLUE]):
            ax.plot(x, y, color=c, lw=2, label=model)
        ax.axhline(1, color=GREY, lw=1, ls="--")
        ax.set(xlabel=feature)
    axes[0].set_ylabel("Relative claim frequency")
    axes[0].set_title("Same story, different corners")
    axes[-1].legend()
    return save(fig, "02_shapes")


def severity(amounts, standard):
    x = np.asarray(amounts)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.logspace(1, 5, 90)
    a.hist([x[~standard], x[standard]], bins=bins, stacked=True, color=[BLUE, ORANGE],
           label=["Ordinary claims", "Four standard amounts"])
    a.set(xscale="log", xlabel="Claim amount (EUR)", ylabel="Claims", title="40% of claims cost one of four amounts")
    a.legend()
    s = np.sort(x)[::-1]
    b.plot(100 * np.arange(1, len(s) + 1) / len(s), 100 * np.cumsum(s) / s.sum(), color=BLUE, lw=2)
    one = 100 * s[: len(s) // 100].sum() / s.sum()
    b.plot(1, one, "o", color=ORANGE, ms=8)
    b.annotate(f"top 1% of claims: {one:.0f}% of the cost", (1, one), xytext=(12, -4), textcoords="offset points")
    b.set(xlabel="Share of claims, largest first (%)", ylabel="Share of the total cost (%)", title="A few claims carry the cost")
    return save(fig, "03_severity")


def premium_lift(table):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.bar(table.index, table.predicted, color=BLUE, alpha=.3, width=.7, label="Predicted")
    ax.errorbar(table.index, table.actual, yerr=[table.actual - table.low, table.high - table.actual], fmt="o",
                color=ORANGE, label="Actual, 95% interval")
    ax.set(xlabel="Tenth of the portfolio, lowest predicted cost first", ylabel="Claim cost per year (EUR)",
           xticks=table.index, title="Does each risk group pay for itself?")
    ax.legend(loc="upper left")
    return save(fig, "04_premium_lift")
