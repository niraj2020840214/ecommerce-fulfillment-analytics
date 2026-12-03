import os
import streamlit as st
from src.generate_data import create_synthetic_dataset
from src.data_cleaning import load_and_clean_data
from src.stats_analysis import (
    compute_kpi_summary,
    detect_fulfillment_outliers,
    category_performance_table,
    region_warehouse_matrix,
    delay_vs_return_analysis,
)
from src.visualizations import (
    plot_fulfillment_by_mode,
    plot_category_return_rates,
    plot_monthly_trends,
    plot_delay_impact,
)

st.set_page_config(page_title="E-Commerce Fulfillment & Return Analytics", layout="wide")

DATA_PATH = "data/ecommerce_orders.csv"
if not os.path.exists(DATA_PATH):
    create_synthetic_dataset(DATA_PATH)

df = load_and_clean_data(DATA_PATH)

st.title("E-Commerce Order Fulfillment & Return Rate Analytics")
st.markdown("Statistical diagnostics of shipping delays, regional bottlenecks, and customer return drivers.")

# Sidebar Filters
st.sidebar.header("Filter Orders")
selected_regions = st.sidebar.multiselect(
    "Region", options=sorted(df["region"].unique()), default=sorted(df["region"].unique())
)
selected_categories = st.sidebar.multiselect(
    "Product Category", options=sorted(df["category"].unique()), default=sorted(df["category"].unique())
)
selected_modes = st.sidebar.multiselect(
    "Shipping Mode", options=sorted(df["ship_mode"].unique()), default=sorted(df["ship_mode"].unique())
)

filtered_df = df[
    df["region"].isin(selected_regions)
    & df["category"].isin(selected_categories)
    & df["ship_mode"].isin(selected_modes)
]

if filtered_df.empty:
    st.warning("No orders match the current filter selection. Please adjust the sidebar filters.")
    st.stop()

# KPI Row
kpis = compute_kpi_summary(filtered_df)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Orders", f"{kpis['total_orders']:,}")
c2.metric("Median Fulfillment", f"{kpis['median_fulfillment_days']:.1f} days", f"IQR: {kpis['iqr_fulfillment_days']:.1f}d")
c3.metric("Late Delivery Rate", f"{kpis['late_delivery_rate_pct']:.1f}%")
c4.metric("Overall Return Rate", f"{kpis['overall_return_rate_pct']:.1f}%")
c5.metric("Returned Order Value", f"₹{kpis['revenue_at_risk_inr']:,.0f}")

st.divider()

# Delay vs Return Statistical Callout
delay_stats = delay_vs_return_analysis(filtered_df)
st.subheader("Key Statistical Finding: Delivery Delay vs. Return Rate")
s1, s2, s3, s4 = st.columns(4)
s1.metric("On-Time Return Rate", f"{delay_stats['on_time_return_rate_pct']}%")
s2.metric("Late Delivery Return Rate", f"{delay_stats['late_return_rate_pct']}%")
s3.metric("Return Rate Lift (Late)", f"+{delay_stats['lift_pct_points']} pp")
s4.metric("Delay–Return Correlation (r)", f"{delay_stats['pearson_r']}")

# Charts Grid
col_left, col_right = st.columns(2)
cat_table = category_performance_table(filtered_df)

with col_left:
    st.pyplot(plot_fulfillment_by_mode(filtered_df))
    st.pyplot(plot_monthly_trends(filtered_df))

with col_right:
    st.pyplot(plot_category_return_rates(cat_table))
    st.pyplot(plot_delay_impact(delay_stats["delay_bucket_df"]))

st.divider()

# Tables & Outlier Detection
t1, t2 = st.columns(2)
with t1:
    st.subheader("Category Performance Summary")
    st.dataframe(cat_table, use_container_width=True)

with t2:
    st.subheader("Mean Delay (Days): Region × Shipping Mode")
    st.dataframe(region_warehouse_matrix(filtered_df), use_container_width=True)

outliers_df, upper_bound = detect_fulfillment_outliers(filtered_df)
st.subheader(f"IQR Fulfillment Outliers (> {upper_bound:.1f} days) — {len(outliers_df)} Orders Flagged")
st.dataframe(
    outliers_df[["order_id", "category", "region", "warehouse", "ship_mode", "total_fulfillment_days", "delay_days", "is_returned"]].head(50),
    use_container_width=True,
)
