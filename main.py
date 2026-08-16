"""
Unemployment in India - Analysis
=================================
Cleans, explores, and visualizes two unemployment datasets, studies the
impact of Covid-19 on unemployment, looks for seasonal patterns, and
prints a short set of policy-relevant insights.
"""

import os
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
DATA_DIR = "data"
OUTPUT_DIR = "output"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

FILE_1 = os.path.join(DATA_DIR, "Unemployment_in_India.csv")
FILE_2 = os.path.join(DATA_DIR, "Unemployment_Rate_upto_11_2020.csv")

COVID_START = pd.Timestamp("2020-03-01")  # first nationwide lockdown

sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams["figure.figsize"] = (11, 6)


# ----------------------------------------------------------------------
# 1. Load
# ----------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Column names in the source files have stray leading spaces, e.g.
    # " Date", " Frequency" -> strip them.
    df.columns = [c.strip() for c in df.columns]
    return df


# ----------------------------------------------------------------------
# 2. Clean
# ----------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Strip whitespace from all string/object columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()

    # Drop rows that are entirely empty / malformed (some source rows
    # have NaN across every column)
    df = df.dropna(how="all")

    # Parse dates (format is dd-mm-YYYY)
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y", errors="coerce")

    # Numeric columns
    numeric_cols = [
        "Estimated Unemployment Rate (%)",
        "Estimated Employed",
        "Estimated Labour Participation Rate (%)",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows missing the core fields we need
    df = df.dropna(subset=["Date", "Estimated Unemployment Rate (%)", "Region"])

    # Remove exact duplicate rows
    df = df.drop_duplicates()

    # Helper time columns for seasonal analysis
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.strftime("%b")

    return df.reset_index(drop=True)


# ----------------------------------------------------------------------
# 3. Exploration
# ----------------------------------------------------------------------
def explore_data(df: pd.DataFrame, name: str) -> None:
    print(f"\n{'=' * 60}\nEXPLORING: {name}\n{'=' * 60}")
    print(f"Shape: {df.shape}")
    print(f"Date range: {df['Date'].min().date()} -> {df['Date'].max().date()}")
    print(f"Regions covered: {df['Region'].nunique()}")
    print("\nMissing values per column:")
    print(df.isna().sum())
    print("\nSummary statistics:")
    print(df["Estimated Unemployment Rate (%)"].describe().round(2))


# ----------------------------------------------------------------------
# 4. Visualizations
# ----------------------------------------------------------------------
def save_plot(fig, filename: str) -> None:
    path = os.path.join(PLOTS_DIR, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved plot -> {path}")


def plot_national_trend(df: pd.DataFrame) -> None:
    monthly = df.groupby("Date")["Estimated Unemployment Rate (%)"].mean().reset_index()
    fig, ax = plt.subplots()
    ax.plot(monthly["Date"], monthly["Estimated Unemployment Rate (%)"],
            marker="o", color="#2c7fb8")
    ax.axvline(COVID_START, color="red", linestyle="--", label="Covid-19 lockdown (Mar 2020)")
    ax.set_title("Average Unemployment Rate Over Time (India)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Unemployment Rate (%)")
    ax.legend()
    save_plot(fig, "01_national_trend.png")


def plot_covid_impact(df: pd.DataFrame) -> None:
    df = df.copy()
    df["Period"] = df["Date"].apply(lambda d: "Pre-Covid" if d < COVID_START else "Post-Covid")
    fig, ax = plt.subplots()
    sns.boxplot(data=df, x="Period", y="Estimated Unemployment Rate (%)",
                order=["Pre-Covid", "Post-Covid"], ax=ax)
    ax.set_title("Unemployment Rate: Pre-Covid vs Post-Covid")
    save_plot(fig, "02_covid_impact_boxplot.png")


def plot_state_comparison(df: pd.DataFrame) -> None:
    top_states = (
        df.groupby("Region")["Estimated Unemployment Rate (%)"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )
    fig, ax = plt.subplots()
    top_states.plot(kind="barh", ax=ax, color="#e34a33")
    ax.set_title("Top 10 States by Average Unemployment Rate")
    ax.set_xlabel("Average Unemployment Rate (%)")
    ax.invert_yaxis()
    save_plot(fig, "03_top_states.png")


def plot_seasonal_trend(df: pd.DataFrame) -> None:
    monthly_avg = (
        df.groupby("Month")["Estimated Unemployment Rate (%)"]
        .mean()
        .reindex(range(1, 13))
    )
    month_labels = pd.date_range("2020-01-01", periods=12, freq="MS").strftime("%b")
    fig, ax = plt.subplots()
    ax.plot(month_labels, monthly_avg.values, marker="o", color="#31a354")
    ax.set_title("Average Unemployment Rate by Month (Seasonality)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Unemployment Rate (%)")
    save_plot(fig, "04_seasonal_trend.png")


def plot_area_comparison(df: pd.DataFrame) -> None:
    if "Area" not in df.columns:
        return
    fig, ax = plt.subplots()
    sns.boxplot(data=df, x="Area", y="Estimated Unemployment Rate (%)", ax=ax)
    ax.set_title("Unemployment Rate: Rural vs Urban")
    save_plot(fig, "05_rural_vs_urban.png")


def plot_correlation(df: pd.DataFrame) -> None:
    cols = [
        "Estimated Unemployment Rate (%)",
        "Estimated Employed",
        "Estimated Labour Participation Rate (%)",
    ]
    cols = [c for c in cols if c in df.columns]
    fig, ax = plt.subplots()
    sns.heatmap(df[cols].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title("Correlation Between Key Indicators")
    save_plot(fig, "06_correlation_heatmap.png")


# ----------------------------------------------------------------------
# 5. Insights
# ----------------------------------------------------------------------
def generate_insights(df: pd.DataFrame) -> str:
    pre = df[df["Date"] < COVID_START]["Estimated Unemployment Rate (%)"]
    post = df[df["Date"] >= COVID_START]["Estimated Unemployment Rate (%)"]

    pre_mean = pre.mean()
    post_mean = post.mean()
    peak_row = df.loc[df["Estimated Unemployment Rate (%)"].idxmax()]

    worst_states = (
        df.groupby("Region")["Estimated Unemployment Rate (%)"].mean()
        .sort_values(ascending=False).head(5)
    )
    best_states = (
        df.groupby("Region")["Estimated Unemployment Rate (%)"].mean()
        .sort_values().head(5)
    )
    seasonal_peak_month = (
        df.groupby("Month_Name")["Estimated Unemployment Rate (%)"].mean().idxmax()
    )

    lines = [
        "UNEMPLOYMENT IN INDIA - KEY INSIGHTS",
        "=" * 45,
        f"1. Pre-Covid average unemployment rate:  {pre_mean:.2f}%",
        f"2. Post-Covid average unemployment rate: {post_mean:.2f}%",
        f"   -> Change: {post_mean - pre_mean:+.2f} percentage points "
        f"({'increase' if post_mean > pre_mean else 'decrease'})",
        f"3. Peak unemployment rate: {peak_row['Estimated Unemployment Rate (%)']:.2f}% "
        f"in {peak_row['Region']} on {peak_row['Date'].date()}",
        f"4. Highest average unemployment (top 5 states):",
    ]
    for region, val in worst_states.items():
        lines.append(f"     - {region}: {val:.2f}%")
    lines.append("5. Lowest average unemployment (top 5 states):")
    for region, val in best_states.items():
        lines.append(f"     - {region}: {val:.2f}%")
    lines.append(f"6. Month with the highest average unemployment (seasonality): {seasonal_peak_month}")

    if "Area" in df.columns:
        area_avg = df.groupby("Area")["Estimated Unemployment Rate (%)"].mean()
        lines.append("7. Rural vs Urban average unemployment rate:")
        for area, val in area_avg.items():
            lines.append(f"     - {area}: {val:.2f}%")

    lines += [
        "",
        "POLICY-RELEVANT TAKEAWAYS",
        "-" * 45,
        "- The sharp jump around March-April 2020 lines up with the Covid-19 "
        "lockdown, confirming the pandemic caused a severe, short-term shock "
        "to employment rather than a gradual trend.",
        "- Unemployment is unevenly distributed across states, so relief and "
        "job-creation programs targeted at the highest-affected states would "
        "likely be more effective than a uniform national approach.",
        "- Recurring monthly peaks suggest seasonal/agricultural employment "
        "cycles exist independent of Covid-19, useful for timing skill-"
        "development or public-works programs.",
    ]

    return "\n".join(lines)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    print("Loading datasets...")
    df1_raw = load_data(FILE_1)
    df2_raw = load_data(FILE_2)

    print("Cleaning datasets...")
    df1 = clean_data(df1_raw)
    df2 = clean_data(df2_raw)

    explore_data(df1, "Unemployment_in_India.csv")
    explore_data(df2, "Unemployment_Rate_upto_11_2020.csv")

    # Combine common columns from both datasets for a fuller time series
    common_cols = [
        "Region", "Date", "Frequency", "Estimated Unemployment Rate (%)",
        "Estimated Employed", "Estimated Labour Participation Rate (%)",
        "Area", "Year", "Month", "Month_Name",
    ]
    df1_common = df1[[c for c in common_cols if c in df1.columns]]
    df2_common = df2[[c for c in common_cols if c in df2.columns]]
    combined = pd.concat([df1_common, df2_common], ignore_index=True)
    combined = combined.drop_duplicates(subset=["Region", "Date", "Area"])

    # Save cleaned data
    df1.to_csv(os.path.join(OUTPUT_DIR, "cleaned_unemployment_in_india.csv"), index=False)
    df2.to_csv(os.path.join(OUTPUT_DIR, "cleaned_unemployment_upto_2020.csv"), index=False)
    combined.to_csv(os.path.join(OUTPUT_DIR, "combined_cleaned.csv"), index=False)

    print("\nGenerating visualizations...")
    plot_national_trend(combined)
    plot_covid_impact(combined)
    plot_state_comparison(combined)
    plot_seasonal_trend(combined)
    plot_area_comparison(combined)
    plot_correlation(combined)

    print("\nGenerating insights...")
    insights = generate_insights(combined)
    print("\n" + insights)

    with open(os.path.join(OUTPUT_DIR, "insights.txt"), "w") as f:
        f.write(insights)
    print(f"\nInsights saved -> {os.path.join(OUTPUT_DIR, 'insights.txt')}")

    print("\nDone. All outputs are in the 'output/' folder.")


if __name__ == "__main__":
    main()