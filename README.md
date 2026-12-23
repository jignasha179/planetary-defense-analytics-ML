# Planetary Defense Analytics with Machine Learning

An interactive Streamlit application for exploring NASA asteroid data and applying machine learning to:

- classify potentially hazardous asteroids (PHA);
- predict asteroid diameter.

The project includes the data-processing and modeling workflow in Jupyter notebooks, trained model artifacts, and an interactive dashboard for data exploration and predictions.

## Features

- **Data dashboard:** asteroid counts, PHA distribution, diameter distribution, orbital classes, and near-Earth object status.
- **PHA classification:** submit asteroid physical and orbital properties and receive a hazard classification and, where supported, PHA probability.
- **Diameter regression:** estimate asteroid diameter from physical and orbital features.
- **Notebook workflow:** dataset understanding, cleaning, exploratory analysis, feature engineering, classification, threshold tuning, and regression.

## Project Structure

```text
.
├── app.py                  # Streamlit application
├── data/
│   ├── raw/                # Source asteroid dataset
│   └── processed/          # Cleaned/processed dataset
├── models/                 # Trained PHA and diameter models
├── notebooks/              # Analysis and model-development notebooks
├── reports/
│   ├── figures/            # Exported figures
│   ├── images/
│   ├── model_results/
│   └── plots/
├── requirements.txt
└── LICENSE
```

## Getting Started

### Prerequisites

- Python 3.11 or newer is recommended.
- A virtual environment is recommended.

### Installation

From the project root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

### Run the Application

Run Streamlit from the project root so the application's relative data path resolves correctly:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

## Notebook Workflow

The notebooks in `notebooks/` cover the project pipeline:

1. `01_dataset_understanding.ipynb`
2. `02_data_cleaning.ipynb`
3. `03_eda.ipynb`
4. `04_Feature_Engineering.ipynb`
5. `05_PHA_classification.ipynb`
6. `05_threshold_tuning_pha_classification.ipynb`
7. `06_Diameter_Regression.ipynb`

To start Jupyter:

```bash
jupyter notebook notebooks
```

## Data

The raw dataset is stored in `data/raw/pha_dataset.csv`, with a cleaned/processed copy in `data/processed/pha_asteroid_clean_dataset.csv`. Fields include asteroid identifiers, near-Earth object and PHA labels, physical measurements, and orbital elements.

Please refer to and comply with the dataset provider's license and terms. This repository also includes a dataset provider zone identifier file; this is not application input.

## Models

The `models/` directory contains serialized model artifacts used by the app and additional experimental/training outputs:

- `pha_classification_model.pkl`
- `diameter_regression_model.pkl`
- `threshold_tuning_pha_classification_model.pkl`

The Streamlit application loads the PHA classification and diameter regression artifacts. Model artifacts may depend on the Python and package versions used to train them.

## Prediction Disclaimer

This project is for educational and exploratory purposes. Predictions made by the application are not authoritative assessments and must not be used as the sole basis for safety, navigation, or planetary-defense decisions.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).

## stremlit APP
https://planetary-defense-analytics-ml.streamlit.app/