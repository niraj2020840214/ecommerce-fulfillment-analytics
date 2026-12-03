import numpy as np
import pandas as pd


def compute_kpi_summary(df: pd.DataFrame) -> dict:
    fulfillment = df["total_fulfillment_days"].to_numpy()
    return {
        "total_orders": int(len(df)),
        "mean_fulfillment_days": float(np.mean(fulfillment)),
        "median_fulfillment_days": float(np.median(fulfillment)),
        "std_fulfillment_days": float(np.std(fulfillment, ddof=1)),
        "iqr_fulfillment_days": float(np.percentile(fulfillment, 75) - np.percentile(fulfillment, 25)),
        "late_delivery_rate_pct": float(np.mean(df["is_late"].to_numpy()) * 100),
        "overall_return_rate_pct": float(np.mean(df["is_returned"].to_numpy()) * 100),
        "revenue_at_risk_inr": float(df.loc[df["is_returned"] == 1, "order_value_inr"].sum()),
    }


def detect_fulfillment_outliers(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    vals = df["total_fulfillment_days"].to_numpy()
    q1, q3 = np.percentile(vals, [25, 75])
    iqr = q3 - q1
    upper_bound = float(q3 + 1.5 * iqr)
    outliers = df[df["total_fulfillment_days"] > upper_bound].sort_values(
        by="total_fulfillment_days", ascending=False
    )
    return outliers, upper_bound


def category_performance_table(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby("category", as_index=False)
        .agg(
            orders=("order_id", "count"),
            avg_fulfillment_days=("total_fulfillment_days", "mean"),
            median_fulfillment_days=("total_fulfillment_days", "median"),
            late_rate_pct=("is_late", lambda s: np.mean(s) * 100),
            return_rate_pct=("is_returned", lambda s: np.mean(s) * 100),
            avg_order_value=("order_value_inr", "mean"),
        )
        .sort_values(by="return_rate_pct", ascending=False)
    )
    return grouped.round(2)


def region_warehouse_matrix(df: pd.DataFrame) -> pd.DataFrame:
    pivot = pd.pivot_table(
        df,
        values="delay_days",
        index="region",
        columns="ship_mode",
        aggfunc="mean",
        fill_value=0.0,
    )
    return pivot.round(2)


def delay_vs_return_analysis(df: pd.DataFrame) -> dict:
    on_time_ret = float(df.loc[df["is_late"] == 0, "is_returned"].mean() * 100)
    late_ret = float(df.loc[df["is_late"] == 1, "is_returned"].mean() * 100)
    corr = float(np.corrcoef(df["delay_days"].to_numpy(), df["is_returned"].to_numpy())[0, 1])

    bucket_df = (
        df.groupby("delay_days", as_index=False)
        .agg(orders=("order_id", "count"), return_rate_pct=("is_returned", lambda s: np.mean(s) * 100))
    )
    bucket_df = bucket_df[bucket_df["orders"] >= 15]

    return {
        "on_time_return_rate_pct": round(on_time_ret, 2),
        "late_return_rate_pct": round(late_ret, 2),
        "lift_pct_points": round(late_ret - on_time_ret, 2),
        "pearson_r": round(corr, 4),
        "delay_bucket_df": bucket_df,
    }
