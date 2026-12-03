"""Exploratory data analysis for the Titanic passenger dataset."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "dataset" / "titanic.csv"
OUTPUT_PATH = ROOT / "visualizations"


def main() -> None:
    """Inspect, clean, analyze, and visualize the Titanic dataset."""
    df = pd.read_csv(DATASET_PATH)
    OUTPUT_PATH.mkdir(exist_ok=True)

    print("FIRST FIVE ROWS")
    print(df.head())
    print("\nDATASET INFORMATION")
    df.info()
    print("\nSTATISTICAL SUMMARY")
    print(df.describe(include="all"))

    missing_report = pd.DataFrame(
        {
            "Missing_Count": df.isna().sum(),
            "Missing_Percentage": (df.isna().mean() * 100).round(2),
        }
    )
    print("\nMISSING VALUE REPORT")
    print(missing_report)
    missing_report.to_csv(OUTPUT_PATH / "missing_values.csv")

    plt.figure(figsize=(12, 6))
    sns.heatmap(df.isna(), cbar=False, cmap="viridis")
    plt.title("Missing Values in Titanic Dataset")
    plt.xlabel("Columns")
    plt.ylabel("Passenger Records")
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / "missing_values_heatmap.png", dpi=150)
    plt.close()

    # Keep the source dataframe unchanged and perform cleaning on a copy.
    df_clean = df.copy()
    print(f"\nDuplicate records before cleaning: {df_clean.duplicated().sum()}")
    age_median = df_clean["Age"].median()
    embarked_mode = df_clean["Embarked"].mode().iloc[0]
    df_clean["Age"] = df_clean["Age"].fillna(age_median)
    df_clean["Embarked"] = df_clean["Embarked"].fillna(embarked_mode)
    df_clean["Cabin"] = df_clean["Cabin"].fillna("Unknown")
    rows_before = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    print(f"Duplicate rows removed: {rows_before - len(df_clean)}")

    comparison = pd.DataFrame(
        {"Original": df.isna().sum(), "Cleaned": df_clean.isna().sum()}
    )
    print("\nMISSING VALUES BEFORE AND AFTER CLEANING")
    print(comparison)
    print("\nCLEANED DATA TYPES")
    print(df_clean.dtypes)
    print(f"\nCleaned dataset shape: {df_clean.shape}")
    print(f"Remaining duplicate rows: {df_clean.duplicated().sum()}")
    comparison.to_csv(OUTPUT_PATH / "cleaning_comparison.csv")

    quartiles = df_clean["Age"].quantile([0.25, 0.5, 0.75])
    q1, median, q3 = quartiles.loc[0.25], quartiles.loc[0.5], quartiles.loc[0.75]
    iqr = q3 - q1
    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr
    age_outliers = df_clean.loc[
        (df_clean["Age"] < lower_limit) | (df_clean["Age"] > upper_limit),
        ["Name", "Age"],
    ]
    print("\nAGE QUARTILES AND POTENTIAL OUTLIERS")
    print(f"Q1: {q1:.2f}; Median: {median:.2f}; Q3: {q3:.2f}; IQR: {iqr:.2f}")
    print(f"Outlier limits: {lower_limit:.2f} to {upper_limit:.2f}")
    print(f"Potential age outliers: {len(age_outliers)}")
    print(age_outliers.head(10))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(x=df_clean["Age"], ax=axes[0], color="#70AD47")
    axes[0].set_title("Passenger Age Outliers")
    axes[0].set_xlabel("Age")
    sns.boxplot(x=df_clean["Fare"], ax=axes[1], color="#ED7D31")
    axes[1].set_title("Passenger Fare Outliers")
    axes[1].set_xlabel("Fare")
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH / "age_fare_boxplots.png", dpi=150)
    plt.close(fig)

    correlation = df_clean.corr(numeric_only=True)
    print("\nCORRELATION MATRIX")
    print(correlation.round(2))
    plt.figure(figsize=(10, 7))
    sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Titanic Dataset Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / "correlation_heatmap.png", dpi=150)
    plt.close()

    gender_report = df_clean.groupby("Sex").agg(
        Total_Passengers=("PassengerId", "count"),
        Survivors=("Survived", "sum"),
        Survival_Rate=("Survived", "mean"),
    )
    gender_report["Survival_Rate"] *= 100
    class_report = df_clean.groupby("Pclass").agg(
        Total_Passengers=("PassengerId", "count"),
        Survivors=("Survived", "sum"),
        Survival_Rate=("Survived", "mean"),
    )
    class_report["Survival_Rate"] *= 100

    df_clean["Age_Group"] = pd.cut(
        df_clean["Age"],
        bins=[0, 12, 18, 35, 60, 100],
        labels=["Child", "Teenager", "Young Adult", "Adult", "Senior"],
        include_lowest=True,
    )
    age_report = df_clean.groupby("Age_Group", observed=True)["Survived"].agg(
        Total_Passengers="count",
        Survivors="sum",
        Survival_Rate="mean",
    )
    age_report["Survival_Rate"] *= 100

    print("\nSURVIVAL REPORT BY GENDER (%)")
    print(gender_report.round(2))
    print("\nSURVIVAL REPORT BY PASSENGER CLASS (%)")
    print(class_report.round(2))
    print("\nSURVIVAL REPORT BY AGE GROUP (%)")
    print(age_report.round(2))

    for report, filename in (
        (gender_report, "gender_analysis.csv"),
        (class_report, "class_analysis.csv"),
        (age_report, "age_analysis.csv"),
    ):
        report.round(2).to_csv(OUTPUT_PATH / filename)

    gender_report["Survival_Rate"].plot(
        kind="bar", color="#4472C4", figsize=(7, 5)
    )
    plt.title("Survival Rate by Gender")
    plt.xlabel("Gender")
    plt.ylabel("Survival Rate (%)")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / "survival_by_gender.png", dpi=150)
    plt.close()

    class_report["Survival_Rate"].plot(
        kind="bar", color="#ED7D31", figsize=(7, 5)
    )
    plt.title("Survival Rate by Passenger Class")
    plt.xlabel("Passenger Class")
    plt.ylabel("Survival Rate (%)")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / "survival_by_class.png", dpi=150)
    plt.close()

    total_passengers = len(df_clean)
    survivors = int(df_clean["Survived"].sum())
    overall_survival_rate = df_clean["Survived"].mean() * 100
    print("\nFINAL TITANIC EDA FINDINGS")
    print(f"Passengers analyzed: {total_passengers}")
    print(f"Survived: {survivors}")
    print(f"Did not survive: {total_passengers - survivors}")
    print(f"Overall survival rate: {overall_survival_rate:.2f}%")
    print(
        "Gender with highest survival rate: "
        f"{gender_report['Survival_Rate'].idxmax()}"
    )
    print(
        "Passenger class with highest survival rate: "
        f"{class_report['Survival_Rate'].idxmax()}"
    )
    print(
        "Age group with highest survival rate: "
        f"{age_report['Survival_Rate'].idxmax()}"
    )

    df_clean.to_csv(OUTPUT_PATH / "cleaned_titanic.csv", index=False)
    print(f"\nAnalysis tables and charts saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
