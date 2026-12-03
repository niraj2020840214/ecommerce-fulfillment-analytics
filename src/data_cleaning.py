import pandas as pd
import numpy as np


def load_and_clean_data(filepath: str = "data/ecommerce_orders.csv") -> pd.DataFrame:
    df = pd.read_csv(filepath)

    # Parse date columns
    for col in ["order_date", "ship_date", "delivery_date"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    # Impute missing discount with median
    df["discount_pct"] = df["discount_pct"].fillna(df["discount_pct"].median())

    # Impute missing ship_date using median processing offset from order_date
    valid_proc = (df["ship_date"] - df["order_date"]).dt.days.median()
    df["ship_date"] = df["ship_date"].fillna(df["order_date"] + pd.to_timedelta(valid_proc, unit="D"))

    # Drop rows still missing order_date or delivery_date
    df = df.dropna(subset=["order_date", "delivery_date"]).copy()

    # Feature engineering
    df["processing_days"] = (df["ship_date"] - df["order_date"]).dt.days.clip(lower=0)
    df["transit_days"] = (df["delivery_date"] - df["ship_date"]).dt.days.clip(lower=0)
    df["total_fulfillment_days"] = (df["delivery_date"] - df["order_date"]).dt.days.clip(lower=0)
    df["delay_days"] = np.maximum(0, df["total_fulfillment_days"] - df["promised_days"])
    df["is_late"] = (df["delay_days"] > 0).astype(int)
    df["order_month"] = df["order_date"].dt.to_period("M").astype(str)

    # Price tier segmentation
    df["price_tier"] = pd.cut(
        df["order_value_inr"],
        bins=[0, 800, 2000, np.inf],
        labels=["Budget (<₹800)", "Mid-Range (₹800–₹2k)", "Premium (>₹2k)"],
    )

    return df
