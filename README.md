# Exploratory Data Analysis on the Titanic Dataset

## Project overview

An end-to-end exploratory data analysis project for the InternCircle Task 1
Titanic dataset. The notebook and Python script inspect data quality, preserve
the raw data while cleaning a working copy, analyze survival patterns, identify
potential outliers, and export charts and result tables.

## Project structure

```text
InternCircle_EDA_Titanic/
├── dataset/
│   └── titanic.csv
├── notebooks/
│   └── titanic_eda.ipynb
├── visualizations/
│   ├── age_analysis.csv
│   ├── class_analysis.csv
│   ├── cleaned_titanic.csv
│   └── gender_analysis.csv
├── day1.py
├── README.md
├── requirements.txt
└── .gitignore
```

The `visualizations/` files are generated when you run the notebook or script.

## Tools

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Jupyter Notebook

## Setup

Use Python 3.9 or newer. From the project root, install all project and notebook
dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the analysis

Run the complete analysis as a Python script:

```bash
python day1.py
```

Or launch Jupyter and open `notebooks/titanic_eda.ipynb`:

```bash
python -m notebook
```

Run the notebook cells from top to bottom. Dataset and output paths are
resolved relative to the project, so the notebook can be opened from either
the project root or the `notebooks/` directory.

## Analysis workflow

1. Load and inspect the dataset using sample rows, shape, data types, and
   descriptive statistics.
2. Measure missing values and visualize their locations.
3. Keep the source dataframe unchanged; create and clean a separate copy.
4. Fill missing ages with the median, missing embarkation ports with the mode,
   and missing cabin values with `Unknown`.
5. Check exact duplicates and compare missing values before and after cleaning.
6. Calculate age quartiles and identify potential IQR outliers without
   deleting them.
7. Explore numeric correlations and survival differences by gender, passenger
   class, and age group.
8. Export cleaned data, analysis tables, and charts to `visualizations/`.

## Generated outputs

The analysis generates `cleaned_titanic.csv`, missing-value and cleaning
comparison tables, survival summaries by gender/class/age group, and PNG charts
for missingness, outliers, correlations, and survival rates.

## Interpretation

The notebook calculates the findings from the checked-in dataset when run.
Survival group differences are descriptive associations and should not be
interpreted as proof of causation. IQR outliers are flagged for investigation,
not removed automatically.

## Internship

- **Organization:** InternCircle
- **Task:** Task 1 – Exploratory Data Analysis
- **Dataset:** Titanic passenger dataset

## Author

Add your name and professional profile before publishing.

## Data Visualizations

### 1. Survival Rate by Gender
![Survival by Gender](visualizations/survival_by_gender.png)

### 2. Survival Rate by Passenger Class
![Survival by Class](visualizations/survival_by_class.png)

### 3. Correlation Heatmap
![Correlation Heatmap](visualizations/correlation_heatmap.png)

### 4. Missing Values Analysis
![Missing Values](visualizations/missing_values_heatmap.png)

### 5. Age and Fare Outlier Analysis
![Age and Fare Boxplots](visualizations/age_fare_boxplots.png)
