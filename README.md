# ecommerce-fulfillment-analytics
Analytics and interactive Streamlit dashboard for e-commerce order fulfillment, delivery delays, IQR outlier detection, and customer return rates using NumPy, Pandas, and Matplotlib.

# E-Commerce Order Fulfillment & Return Rate Analytics

## Problem Statement
Investigate order processing times, shipping delays, and return rates across product categories, regions, and fulfillment centers using statistical summaries, outlier detection, and correlation checks in NumPy and Pandas. Create diagnostic plots in Matplotlib and an interactive Streamlit dashboard to filter categories and pinpoint high-return segments.

## Overview
Online retail operations often lose margin and customer trust due to missed delivery SLAs and elevated return rates. Relying on raw averages can hide regional transit bottlenecks or categories where delayed shipments drive higher returns. This project builds an end-to-end analytical pipeline and interactive Streamlit web application to inspect fulfillment durations, detect extreme delivery outliers, measure delay-to-return relationships, and filter performance across slices.

## Key Features
- **Data Cleaning & Feature Engineering (`src/data_cleaning.py`):** Parses order, ship, and delivery timestamps; handles missing values with median imputation; and engineers `processing_days`, `transit_days`, `total_fulfillment_days`, `delay_days`, `is_late`, `order_month`, and `price_tier`.
- **Statistical Analysis & Outlier Detection (`src/stats_analysis.py`):** Computes mean, standard deviation, median, and IQR; flags extreme fulfillment outliers using the $Q_3 + 1.5 \times \text{IQR}$ rule; summarizes category and `Region × Shipping Mode` metrics; and calculates on-time vs. late return lift and Pearson correlation ($r$).
- **Diagnostic Visualizations (`src/visualizations.py`):** Builds Matplotlib plots including shipping-mode fulfillment boxplots, category return vs. late-delivery bar charts, dual-axis monthly trend lines, and delay-escalation return curves.
- **Interactive Dashboard (`app.py`):** Provides live sidebar filters for **Region**, **Product Category**, and **Shipping Mode**, KPI summary cards, diagnostic charts, summary tables, and a table of IQR-flagged outlier orders.

## Project Structure
```text
ecommerce-fulfillment-analytics/
├── data/
│   └── ecommerce_orders.csv
├── src/
│   ├── generate_data.py
│   ├── data_cleaning.py
│   ├── stats_analysis.py
│   └── visualizations.py
├── app.py
├── requirements.txt
└── README.md
