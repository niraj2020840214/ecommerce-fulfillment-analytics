import os
import numpy as np
import pandas as pd


def create_synthetic_dataset(output_path: str = "data/ecommerce_orders.csv", n_orders: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    categories = ["Electronics", "Fashion", "Home & Kitchen", "Beauty", "Sports", "Books"]
    category_weights = [0.22, 0.28, 0.20, 0.12, 0.10, 0.08]
    base_return_prob = {
        "Electronics": 0.14,
        "Fashion": 0.26,
        "Home & Kitchen": 0.11,
        "Beauty": 0.09,
        "Sports": 0.13,
        "Books": 0.05,
    }

    regions = ["North", "South", "East", "West", "Central"]
    warehouses = ["WH-Mumbai", "WH-Bengaluru", "WH-Delhi", "WH-Hyderabad", "WH-Kolkata"]
    ship_modes = ["Standard", "Express", "Same-Day"]
    ship_weights = [0.60, 0.30, 0.10]

    start_date = pd.Timestamp("2026-01-01")
    order_offsets = rng.integers(0, 330, size=n_orders)
    order_dates = start_date + pd.to_timedelta(order_offsets, unit="D")

    chosen_categories = rng.choice(categories, size=n_orders, p=category_weights)
    chosen_regions = rng.choice(regions, size=n_orders)
    chosen_warehouses = rng.choice(warehouses, size=n_orders)
    chosen_modes = rng.choice(ship_modes, size=n_orders, p=ship_weights)

    base_prices = {
        "Electronics": (2500, 1500),
        "Fashion": (1200, 600),
        "Home & Kitchen": (1800, 900),
        "Beauty": (700, 350),
        "Sports": (1500, 750),
        "Books": (450, 200),
    }
    order_values = np.array([
        max(150.0, round(rng.normal(*base_prices[cat]), 2)) for cat in chosen_categories
    ])
    discounts = rng.choice([0, 5, 10, 15, 20, 30], size=n_orders, p=[0.25, 0.20, 0.25, 0.15, 0.10, 0.05])

    # Processing time (days)
    proc_days = rng.choice([1, 2, 3, 4, 5], size=n_orders, p=[0.45, 0.30, 0.15, 0.07, 0.03]).astype(float)

    # Transit time depends on shipping mode + regional bottlenecks
    mode_base = np.where(chosen_modes == "Same-Day", 0, np.where(chosen_modes == "Express", 2, 4))
    region_penalty = np.where(np.isin(chosen_regions, ["East", "Central"]), 1, 0)
    noise = rng.integers(0, 3, size=n_orders)
    outliers = rng.choice([0, 6, 9], size=n_orders, p=[0.94, 0.04, 0.02])
    transit_days = (mode_base + region_penalty + noise + outliers).astype(float)

    ship_dates = order_dates + pd.to_timedelta(proc_days, unit="D")
    delivery_dates = ship_dates + pd.to_timedelta(transit_days, unit="D")

    # Promised SLA days
    promised_days = np.where(chosen_modes == "Same-Day", 1, np.where(chosen_modes == "Express", 4, 7))
    actual_total = proc_days + transit_days
    delay_days = np.maximum(0, actual_total - promised_days)

    # Return probability increases with category baseline, high discount, and delivery delay
    return_probs = np.array([base_return_prob[c] for c in chosen_categories])
    return_probs += np.where(delay_days > 0, 0.14 + 0.03 * np.minimum(delay_days, 5), 0.0)
    return_probs += np.where(discounts >= 20, 0.05, 0.0)
    return_probs = np.clip(return_probs, 0.01, 0.85)
    is_returned = (rng.random(n_orders) < return_probs).astype(int)

    df = pd.DataFrame({
        "order_id": [f"ORD-{100000 + i}" for i in range(n_orders)],
        "order_date": order_dates,
        "ship_date": ship_dates,
        "delivery_date": delivery_dates,
        "promised_days": promised_days,
        "category": chosen_categories,
        "region": chosen_regions,
        "warehouse": chosen_warehouses,
        "ship_mode": chosen_modes,
        "order_value_inr": order_values,
        "discount_pct": discounts,
        "is_returned": is_returned,
    })

    # Inject ~1.5% realistic missing values for cleaning pipeline demonstration
    missing_idx = rng.choice(n_orders, size=int(0.015 * n_orders), replace=False)
    df.loc[missing_idx[: len(missing_idx) // 2], "ship_date"] = pd.NaT
    df.loc[missing_idx[len(missing_idx) // 2 :], "discount_pct"] = np.nan

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    create_synthetic_dataset()
    print("Dataset generated at data/ecommerce_orders.csv")
