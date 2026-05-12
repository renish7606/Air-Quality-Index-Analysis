# 🌿 Air Quality Index (AQI) Prediction

> A complete, end-to-end machine learning pipeline that faithfully implements the **CPCB AQI formula** and trains an **Elastic Net regression** model to predict India's Air Quality Index from raw pollutant concentrations.

<p align="center">
  <a href="https://huggingface.co/spaces/renish76/aqi-predictor">
    <img src="https://img.shields.io/badge/🤗%20Live%20Demo-Hugging%20Face-orange?style=for-the-badge" alt="Live Demo"/>
  </a>
  <img src="https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-ElasticNet-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Dataset-Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white"/>
</p>

---

## 🚀 Live Demo

**Try the interactive AQI predictor here →** [https://huggingface.co/spaces/renish76/aqi-predictor](https://huggingface.co/spaces/renish76/aqi-predictor)

Enter concentrations of SO₂, NO₂, RSPM, and SPM (in µg/m³), and the app will instantly calculate the AQI and its health category using the pre-trained model.

---



## 🌍 Overview

Air pollution kills. According to global health estimates, ambient air pollution is responsible for millions of premature deaths each year, and India — with its rapid industrialisation, dense urban centres, and heavy vehicular traffic — sits among the most affected countries in the world.

The **Air Quality Index (AQI)** is the standard tool used by environmental agencies to communicate pollution levels to the public in a single, interpretable number. But behind that number lies a multi-step computation: raw concentrations of several pollutants must each be mapped to a sub-index scale, and the worst-performing pollutant drives the final score.

This project builds a complete, end-to-end ML pipeline that:

1. 📐 Faithfully implements the **CPCB (Central Pollution Control Board)** AQI formula via piecewise linear interpolation
2. 🤖 Trains an **Elastic Net regression** model to learn the relationship between pollutant sub-indices and the final AQI
3. 📊 Evaluates the model rigorously and explains *why* the results look the way they do

---

## 📦 Dataset

| Property | Detail |
|----------|--------|
| **Source** | [India Air Quality Data — Kaggle](https://www.kaggle.com/datasets/shrutibhargava94/india-air-quality-data) |
| **Records** | 435,742 monitoring entries |
| **Time Span** | 1990 – 2015 |
| **Coverage** | Multiple states, cities, and station types across India |

---

## 🟢 AQI Categories

| Score | Category | Health Implication |
|-------|----------|--------------------|
| 0 – 50 | 🟢 **Good** | Minimal impact |
| 51 – 100 | 🟡 **Moderate** | Minor breathing discomfort for sensitive people |
| 101 – 200 | 🟠 **Poor** | Breathing discomfort on prolonged exposure |
| 201 – 300 | 🔴 **Unhealthy** | Respiratory illness on prolonged exposure |
| 301 – 400 | 🟣 **Very Unhealthy** | Affects healthy people; serious risk for sensitive groups |
| 401+ | ⚫ **Hazardous** | Health emergency: everyone may be impacted |

---

## 🧠 Why Elastic Net?

A natural question when approaching a regression problem like this is: *why not just use ordinary linear regression?*

The answer lies in the **structure of the features**. The four pollutant sub-indices (SOi, Noi, Rpi, SPMi) are all derived from measurements taken at the same monitoring station, at the same time, in the same environmental conditions. This means they are **highly correlated** — when one pollutant spikes, others often do too. Standard linear regression is sensitive to multicollinearity, producing unstable and inflated coefficients.

**Elastic Net** solves this with a regularisation term that blends two penalties:

| Penalty | Effect |
|---------|--------|
| **L2 (Ridge)** | Shrinks correlated coefficients together, stabilising the model |
| **L1 (Lasso)** | Drives irrelevant coefficients toward zero (automatic feature selection) |

The balance between L1 and L2 is controlled by `l1_ratio`, and the overall regularisation strength by `alpha` — both tuned systematically via **10-fold cross-validated GridSearchCV**.

---

## 🔄 Project Workflow

| Step | Description |
|------|-------------|
| **1. Data Loading** | Import the raw CSV, inspect shape, types, and missing values |
| **2. EDA & Visualisation** | Explore per-state mean pollutant concentrations |
| **3. Feature Selection & Cleaning** | Retain relevant columns, handle nulls appropriately |
| **4. AQI Sub-index Engineering** | Implement all four CPCB piecewise interpolation functions |
| **5. AQI Computation & Categorisation** | Apply the dominant-pollutant method, label categories |
| **6. Model Training** | GridSearchCV over Elastic Net hyperparameter space |
| **7. Evaluation** | R², MAE, RMSE, residual analysis, predicted vs actual plots |

---

## 🧪 Features & Pollutants

| Column | Pollutant | Role in AQI |
|--------|-----------|-------------|
| `so2` | Sulphur Dioxide (µg/m³) | SOi sub-index |
| `no2` | Nitrogen Dioxide (µg/m³) | Noi sub-index |
| `rspm` | Respirable Suspended Particulate Matter (µg/m³) | Rpi sub-index |
| `spm` | Suspended Particulate Matter (µg/m³) | SPMi sub-index |

**Target variable:** `AQI` (the maximum of all four sub-indices — dominant pollutant method)

---

## 📐 CPCB Sub-index Formula

Each pollutant concentration is converted to a 0–500 sub-index using piecewise linear interpolation as defined by the Central Pollution Control Board. The overall AQI is the **maximum** of all four sub-indices.

```python
def cal_aqi(si, ni, rspmi, spmi):
    """AQI = max of all pollutant sub-indices (dominant pollutant method)."""
    return max(si, ni, rspmi, spmi)
```

Example — SO₂ sub-index breakpoints:

| SO₂ Range (µg/m³) | Sub-index |
|-------------------|-----------|
| 0 – 40 | 0 – 50 |
| 40 – 80 | 50 – 100 |
| 80 – 380 | 100 – 200 |
| 380 – 800 | 200 – 300 |
| 800 – 1600 | 300 – 400 |
| > 1600 | 400 – 500 |

---

## 📊 Model Training & Evaluation

### Hyperparameter Grid

```python
param_grid = {
    'elasticnet__alpha':    np.logspace(-5, 2, 8),   # regularisation strength
    'elasticnet__l1_ratio': [0.2, 0.4, 0.6, 0.8],   # L1 vs L2 mix
}
```

- **Cross-validation:** 10-fold CV with `neg_mean_squared_error`
- **Pipeline:** `StandardScaler` → `ElasticNet`
- **Train/Test split:** 80% / 20% (random_state=42)

### Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **R²** | Proportion of variance explained |
| **MAE** | Mean Absolute Error |
| **MSE** | Mean Squared Error |
| **RMSE** | Root Mean Squared Error |

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/aqi-analysis.git
cd aqi-analysis

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset from Kaggle and place it as data.csv
# https://www.kaggle.com/datasets/shrutibhargava94/india-air-quality-data

# 5. Run the notebook
jupyter notebook AQI_Analysis.ipynb
```

### `requirements.txt`

```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
jupyter
```

---

## 📁 Project Structure

```
aqi-analysis/
│
├── AQI_Analysis.ipynb     # Main Jupyter notebook (EDA → training → evaluation)
├── data.csv               # Raw dataset (download from Kaggle)
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

---

## 🛠 Tech Stack

| Tool | Purpose |
|------|---------|
| **Python 3.8+** | Core language |
| **pandas / numpy** | Data loading, cleaning, feature engineering |
| **matplotlib / seaborn** | EDA visualisations |
| **scikit-learn** | Elastic Net, GridSearchCV, Pipeline, metrics |
| **XGBoost** | Additional model comparison |
| **Jupyter Notebook** | Interactive analysis environment |
| **Hugging Face Spaces** | Live demo deployment |

---

## 🤗 Live Demo

The trained model is deployed as an interactive web app on Hugging Face Spaces.

**👉 [https://huggingface.co/spaces/renish76/aqi-predictor](https://huggingface.co/spaces/renish76/aqi-predictor)**

Simply enter the pollutant concentrations (SO₂, NO₂, RSPM, SPM) in µg/m³ and the app will:
- Compute all four CPCB sub-indices
- Apply the dominant-pollutant method
- Return the predicted AQI and its health category

---

## 📜 License

This project is open-source and available under the [MIT License](LICENSE).

---

<p align="center">Made with ❤️ and clean air in mind</p>
