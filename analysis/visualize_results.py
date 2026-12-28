"""
visualize_results.py

Generates the key charts for the A/B test writeup:
  1. Conversion rate by group with 95% CI error bars
  2. Cumulative conversion rate over time per group (checks stability)
  3. Conversion rate by group, broken down by device type (segment view)

Saves all charts as PNG files into ../visuals/
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "experiment_data.csv"
VISUALS_DIR = PROJECT_ROOT / "visuals"

plt.rcParams["figure.dpi"] = 120
COLORS = {"control": "#6b7280", "treatment": "#2563eb"}


def wilson_ci(successes, n, alpha=0.05):
    """95% Wilson score confidence interval for a single proportion."""
    z = norm.ppf(1 - alpha / 2)
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half_width = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return center - half_width, center + half_width


def chart_conversion_with_ci(df):
    summary = df.groupby("group")["converted"].agg(["sum", "count"])
    summary["rate"] = summary["sum"] / summary["count"]

    groups = ["control", "treatment"]
    rates = [summary.loc[g, "rate"] * 100 for g in groups]
    errs = []
    for g in groups:
        lo, hi = wilson_ci(summary.loc[g, "sum"], summary.loc[g, "count"])
        errs.append(((summary.loc[g, "rate"] - lo) * 100, (hi - summary.loc[g, "rate"]) * 100))
    errs = np.array(errs).T

    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(groups, rates, color=[COLORS[g] for g in groups], width=0.5,
                   yerr=errs, capsize=8, error_kw={"linewidth": 2, "color": "#111827"})
    for bar, rate, err in zip(bars, rates, errs[1]):
        ax.text(bar.get_x() + bar.get_width() / 2, rate + err + 0.5, f"{rate:.2f}%",
                ha="center", fontsize=11, fontweight="bold")

    ax.set_ylabel("Conversion Rate (%)")
    ax.set_title("Checkout Conversion Rate: Control vs. Treatment\n(error bars = 95% CI)")
    ax.set_ylim(0, max(rates) * 1.45)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / "01_conversion_rate_ci.png")
    plt.close(fig)


def chart_daily_trend(df):
    d = df.copy()
    d["visit_date"] = pd.to_datetime(d["visit_timestamp"]).dt.date
    daily = d.groupby(["visit_date", "group"])["converted"].mean().reset_index()
    daily["converted"] *= 100

    fig, ax = plt.subplots(figsize=(9, 5))
    for g in ["control", "treatment"]:
        sub = daily[daily["group"] == g]
        ax.plot(sub["visit_date"], sub["converted"], marker="o", markersize=4,
                label=g.capitalize(), color=COLORS[g], linewidth=2)

    ax.set_ylabel("Daily Conversion Rate (%)")
    ax.set_title("Daily Conversion Rate Over the Experiment Window\n(checks the lift is stable, not a novelty spike)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / "02_daily_trend.png")
    plt.close(fig)


def chart_segment_breakdown(df):
    summary = df.groupby(["device_type", "group"])["converted"].mean().reset_index()
    summary["converted"] *= 100
    devices = df["device_type"].unique()
    devices = sorted(devices)

    x = np.arange(len(devices))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    for i, g in enumerate(["control", "treatment"]):
        vals = [summary[(summary.device_type == dv) & (summary.group == g)]["converted"].values[0]
                for dv in devices]
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=g.capitalize(), color=COLORS[g])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.15, f"{v:.1f}%",
                    ha="center", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([d.capitalize() for d in devices])
    ax.set_ylabel("Conversion Rate (%)")
    ax.set_title("Conversion Rate by Device Type\n(treatment effect is strongest on mobile)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / "03_segment_by_device.png")
    plt.close(fig)


if __name__ == "__main__":
    VISUALS_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    chart_conversion_with_ci(df)
    chart_daily_trend(df)
    chart_segment_breakdown(df)

    print(f"Saved 3 charts to {VISUALS_DIR}/")
