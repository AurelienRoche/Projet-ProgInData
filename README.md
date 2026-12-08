# Ultra-Marathon Data Analysis

## Project Overview

Final project for the Programming for Data Science course at ESILV.

The objective is to analyse ultra-marathon participation and athlete performance worldwide using the KDD (Knowledge Discovery in Databases) methodology. We study athlete profiles, associations between variables, historical trends and the geographical distribution of ultra-marathon races.

## Datasets

- [Ultra-Marathon Running - Kaggle](https://www.kaggle.com/datasets/aiaiaidavid/the-big-dataset-of-ultra-marathon-running)
- [Natural Earth - Geographical Data](https://www.naturalearthdata.com/)

The original running dataset contains more than 7 million recorded results. After preprocessing, the dataset contains 7,022,970 records.

Natural Earth data is used to add geographical information and to analyse international participation and spatial clusters.

The cleaned dataset is included in the repository as `data/processed/ultramarathon_cleaned.parquet`. The original CSV is not included because of its size.

## Analysis

### 1. Data Exploration and Preprocessing

We explore the original dataset, identify missing and inconsistent values, standardise race distances, calculate athlete ages and add geographical information.

### 2. Grouping Analysis

We compare participation and performance according to gender, age, race distance and experience. We also study how these variables interact.

### 3. Frequent Pattern Mining

We discretise selected variables and use one-hot encoding to apply the Apriori algorithm. Association rules are evaluated using support, confidence and lift. Selected rules are then validated on the complete eligible dataset.

### 4. Temporal Analysis

We analyse the evolution of participation, female participation and seasonal trends. Prophet is used for forecasting and for comparing observed participation during 2020–2022 with expected participation based on pre-pandemic trends.

### 5. Spatial Analysis

We study the geographical distribution of races, international participation and the main flows between athlete and event countries. OPTICS and K-Means are used to identify geographical clusters of host countries.

### 6. Interactive Dashboard

The dashboard is developed with Dash and Plotly. It presents the four main analyses and allows users to explore the dataset using filters such as year, gender, age, continent and race distance.

Association rules, forecasting results and spatial clusters are presented as reference analyses rather than recomputed for every filter selection.

## Repository Structure

```text
Projet-ProgInData/
├── data/
│   ├── raw/                         # Original CSV (not included)
│   ├── processed/                   # Cleaned Parquet dataset
│   └── countries_shp/               # Natural Earth geographical data
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_grouping_analysis.ipynb
│   ├── 03_frequent_patterns.ipynb
│   ├── 04_temporal_analysis.ipynb
│   ├── 05_spatial_analysis.ipynb
│   └── Roche_notebook.ipynb          # Final notebook
├── dashboard/
│   └── app.py
├── results/
│   ├── association_validation.csv
│   ├── covid_forecast.csv
│   ├── forecast_metrics.csv
│   └── spatial_clusters.csv
├── requirements.txt
└── README.md
```

## Installation

The project was developed using Python 3.12.

Clone the repository:

```bash
git clone https://github.com/AurelienRoche/Projet-ProgInData.git
cd Projet-ProgInData
```

Install the required Python libraries:

```bash
python -m pip install -r requirements.txt
```

## Running the Project

### Final Notebook

Open `notebooks/Roche_notebook.ipynb` in Jupyter Notebook or VS Code and run all cells using the Python environment containing the required libraries.

The final notebook contains the complete analysis, documented functions, visualisations, interpretations and the main function.

By default, the notebook uses the cleaned Parquet dataset. To repeat the preprocessing from the original data, download the CSV from Kaggle, place it in `data/raw/` and set `REBUILD_RAW = True` in the notebook.

### Dashboard

The dashboard can be launched from the final notebook or independently from the root of the repository:

```bash
python dashboard/app.py
```

Open [http://127.0.0.1:8050](http://127.0.0.1:8050) in a browser.

## Limitations

- Each record represents a recorded result, not necessarily a unique athlete or race.
- Historical coverage may vary across years and countries.
- Athlete experience is estimated from previously recorded results.
- Association rules describe statistical relationships, not causal effects.
- Spatial clustering uses country-level coordinates rather than exact race locations.
- The pre-pandemic forecast is a reference scenario and does not establish a causal estimate of the pandemic's impact.

## Team Members

- Aurélien Roche
- Leory-Dubief Jeremie
- Bussolino Armand

## Project Status

Completed. The final notebook, interactive dashboard and exported analysis results are available in the repository.
