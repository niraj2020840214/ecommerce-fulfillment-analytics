import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_fulfillment_by_mode(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4))
    modes = ["Same-Day", "Express", "Standard"]
    modes = [m for m in modes if m in df["ship_mode"].unique()]
    data = [df.loc[df["ship_mode"] == m, "total_fulfillment_days"].to_numpy() for m in modes]

    bp = ax.boxplot(data, tick_labels=modes, patch_artist=True, showfliers=True)
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_title("Fulfillment Time Distribution by Shipping Mode", fontsize=12, fontweight="bold")
    ax.set_ylabel("Total Fulfillment Days")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def plot_category_return_rates(cat_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4))
    cats = cat_df["category"]
    ret_rates = cat_df["return_rate_pct"]
    late_rates = cat_df["late_rate_pct"]

    x = np.arange(len(cats))
    width = 0.38

    ax.bar(x - width / 2, ret_rates, width, label="Return Rate (%)", color="#E45756")
    ax.bar(x + width / 2, late_rates, width, label="Late Delivery Rate (%)", color="#4C78A8")

    ax.set_title("Return Rate vs. Late Delivery Rate by Category", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=20, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def plot_monthly_trends(df: pd.DataFrame):
    monthly = (
        df.groupby("order_month", as_index=False)
        .agg(
            avg_delay=("delay_days", "mean"),
            return_rate=("is_returned", lambda s: np.mean(s) * 100),
        )
        .sort_values("order_month")
    )

    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(monthly["order_month"], monthly["return_rate"], marker="o", color="#E45756", label="Return Rate (%)")
    ax1.set_ylabel("Return Rate (%)", color="#E45756")
    ax1.tick_params(axis="x", rotation=35)

    ax2 = ax1.twinx()
    ax2.plot(monthly["order_month"], monthly["avg_delay"], marker="s", linestyle="--", color="#4C78A8", label="Avg Delay (Days)")
    ax2.set_ylabel("Average Delay (Days)", color="#4C78A8")

    ax1.set_title("Monthly Return Rate & Delivery Delay Trend", fontsize=12, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


def plot_delay_impact(bucket_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(bucket_df["delay_days"], bucket_df["return_rate_pct"], marker="o", linewidth=2, color="#72B7B2")
    ax.fill_between(bucket_df["delay_days"], bucket_df["return_rate_pct"], alpha=0.2, color="#72B7B2")
    ax.set_title("Return Rate Escalation by Delivery Delay (Days)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Delivery Delay Beyond Promised SLA (Days)")
    ax.set_ylabel("Return Rate (%)")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig