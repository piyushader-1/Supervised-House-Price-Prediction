# House Price Prediction System
## Supervised Machine Learning | Full-Stack Web Application

A beginner-friendly, academic, end-to-end **House Price Prediction System** built with **Supervised Machine Learning** (Regression) and deployed as a **Flask Web Application** with **SQLite prediction history**.

> **Important Workflow Note:** All 10 Jupyter Notebooks are provided **unexecuted** with clean, runnable code. **You must manually execute the notebooks in order (01 → 10)** to generate the cleaned dataset, trained model artifacts, evaluation reports, and EDA figures before making predictions in the Flask app.

---

## 1. Project Introduction
Buying or selling residential real estate requires understanding how location, area, bedrooms, bathrooms, and other property attributes influence selling price. This project demonstrates all **10 stages of the Machine Learning Lifecycle** using the real uploaded `House_Data.csv` dataset and integrates the trained model into a modern SaaS-style web interface.

## 2. Problem Statement
Predict the continuous residential selling price (`price`, converted to **₹ Lakhs**) based on structured property details: location, area type, availability status, total square feet, BHK, bathrooms, and balconies.

## 3. Project Objectives
- Load and thoroughly inspect the official `House_Data.csv` dataset.
- Clean real-world formatting issues (`₹ Lakh` / `₹ Crore` strings, `total_sqft` ranges and land units, duplicates, missing values, and outliers).
- Perform Exploratory Data Analysis (EDA) and save visualizations.
- Engineer and select modeling features while preventing data leakage.
- Train and compare **Linear Regression**, **Decision Tree Regressor**, and **Random Forest Regressor**.
- Evaluate models using **R² Score**, **MAE**, **MSE**, and **RMSE**, tune hyperparameters with `GridSearchCV`, and select the best model based on test-set performance.
- Serve real-time predictions via Flask and log prediction history in SQLite.

## 4. Dataset Description
- **File:** `House_Data.csv`
- **Size:** `13,320` records × `9` columns
- **Exact Duplicate Rows:** `529`
- **Target Variable:** `price` (`9,040` rows formatted as `₹XX.XX Lakh` and `4,280` rows formatted as `₹X.XX Crore`; `0` missing values)

## 5. Dataset Column Information

| Column | Raw Type | Missing Count | Description |
|--------|----------|---------------|-------------|
| `area_type` | string | 0 | Measurement type (`Super built-up  Area`, `Built-up  Area`, `Plot  Area`, `Carpet  Area`) |
| `availability` | string | 0 | Possession status (`Ready To Move` or date like `19-Dec`) |
| `location` | string | 1 | Locality / neighborhood (1,294 unique after trimming spaces) |
| `size` | string | 16 | Bedroom configuration (`2 BHK`, `4 Bedroom`, `1 RK`) |
| `society` | string | 5,502 (41.31%) | Society/apartment code (dropped during feature selection due to high missingness) |
| `total_sqft` | string | 0 | Total property area (numbers, ranges like `2100 - 2850`, and 45 unit-suffixed strings) |
| `bath` | float64 | 73 | Number of bathrooms |
| `balcony` | float64 | 609 | Number of balconies |
| `price` | string | 0 | **Target variable** (`₹XX.XX Lakh` / `₹X.XX Crore`) |

## 6. Technology Stack
- **Backend:** Python 3.11+, Flask, Pandas, NumPy, Scikit-learn, Joblib, SQLite
- **Visualization & Notebooks:** Matplotlib, Seaborn, Jupyter Notebook
- **Frontend:** HTML5, CSS3, JavaScript, Bootstrap 5, Chart.js, Font Awesome

## 7. Machine Learning Lifecycle (10 Separate Notebooks)

| Stage | Notebook File | Purpose |
|-------|---------------|---------|
| 01 | `notebooks/01_Problem_Definition.ipynb` | Problem statement, objectives, business scope, why supervised regression |
| 02 | `notebooks/02_Data_Collection.ipynb` | Load `House_Data.csv`, inspect shape, types, missing values, duplicates, formats |
| 03 | `notebooks/03_Data_Cleaning_Preprocessing.ipynb` | Clean prices, `total_sqft`, `bhk`, text spacing, missing values, outliers; save cleaned CSV |
| 04 | `notebooks/04_Exploratory_Data_Analysis.ipynb` | Univariate, bivariate, correlation, location & outlier plots saved in `reports/figures/` |
| 05 | `notebooks/05_Feature_Engineering_Selection.ipynb` | Group rare locations, select final 7 features, drop noisy columns; save `features.csv` & `target.csv` |
| 06 | `notebooks/06_Model_Selection.ipynb` | Conceptual comparison of Linear Regression, Decision Tree, and Random Forest |
| 07 | `notebooks/07_Model_Training.ipynb` | Train/test split, fit `ColumnTransformer` without leakage, train & save all 3 models |
| 08 | `notebooks/08_Model_Evaluation_Tuning.ipynb` | Evaluate R²/MAE/MSE/RMSE, tune with `GridSearchCV`, save best model & reports |
| 09 | `notebooks/09_Model_Deployment.ipynb` | Load saved artifacts, verify real sample prediction, explain Flask integration |
| 10 | `notebooks/10_Model_Monitoring_Maintenance.ipynb` | Analyze SQLite prediction logs, drift checks, version info, retraining workflow |

## 8. Project Folder Structure

```text
Supervised-House-Price-Prediction/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
├── House_Data.csv
├── notebooks/
│   ├── 01_Problem_Definition.ipynb
│   ├── 02_Data_Collection.ipynb
│   ├── 03_Data_Cleaning_Preprocessing.ipynb
│   ├── 04_Exploratory_Data_Analysis.ipynb
│   ├── 05_Feature_Engineering_Selection.ipynb
│   ├── 06_Model_Selection.ipynb
│   ├── 07_Model_Training.ipynb
│   ├── 08_Model_Evaluation_Tuning.ipynb
│   ├── 09_Model_Deployment.ipynb
│   └── 10_Model_Monitoring_Maintenance.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── prediction.py
│   └── database.py
├── frontend/
│   ├── templates/
│   │   ├── base.html
│   │   ├── index.html
│   │   ├── prediction.html
│   │   ├── analytics.html
│   │   ├── dataset.html
│   │   ├── lifecycle.html
│   │   └── about.html
│   └── static/
│       ├── css/style.css
│       ├── js/main.js
│       ├── js/prediction.js
│       └── js/charts.js
├── data/
│   ├── raw/
│   └── processed/          # Generated by Notebooks 03, 05, 07
├── models/                 # Generated by Notebooks 07 & 08
├── reports/
│   └── figures/            # Generated by Notebooks 04 & 08
├── database/               # predictions.db created automatically by Flask
└── tests/
    ├── test_api.py
    └── test_model.py
```

## 9. Installation Instructions

```bash
# 1. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

## 10. How to Open & Execute the Jupyter Notebooks

```bash
jupyter notebook
```

Open and run the notebooks **strictly in order**:
1. `01_Problem_Definition.ipynb`
2. `02_Data_Collection.ipynb`
3. `03_Data_Cleaning_Preprocessing.ipynb` → creates `data/processed/cleaned_house_data.csv`
4. `04_Exploratory_Data_Analysis.ipynb` → saves charts in `reports/figures/`
5. `05_Feature_Engineering_Selection.ipynb` → creates `features.csv` and `target.csv`
6. `06_Model_Selection.ipynb`
7. `07_Model_Training.ipynb` → creates `models/preprocessing_pipeline.joblib` & candidate models
8. `08_Model_Evaluation_Tuning.ipynb` → creates `models/best_model.joblib`, `models/model_metadata.json`, `reports/model_comparison.csv`, `reports/evaluation_report.json`
9. `09_Model_Deployment.ipynb` → tests real prediction using saved artifacts
10. `10_Model_Monitoring_Maintenance.ipynb` → inspects prediction history & drift checks

## 11. How to Run the Flask Application

After executing Notebooks `01` through `08`:

```bash
python app.py
```

Open your browser at: `http://127.0.0.1:5000`

## 12. Website Pages & API Endpoints

### Pages
- `/` — **Home**: Hero section, overview, tech stack, key features
- `/prediction` — **Prediction**: Interactive form, real ML price estimate, SQLite history table
- `/analytics` — **Analytics Dashboard**: Dataset KPIs, price distribution, model comparison, Actual vs Predicted, feature importances
- `/dataset` — **Dataset Explorer**: Search, area-type filter, paginated table, column & statistical summaries
- `/lifecycle` — **ML Lifecycle**: Connected 10-stage green-and-white flowchart linked to notebook names
- `/about` — **About**: Problem statement, objectives, algorithms, stack, future scope

### REST API Endpoints
- `GET /api/health`
- `GET /api/dataset/info`
- `GET /api/dataset/preview`
- `GET /api/model/metrics`
- `GET /api/model/comparison`
- `GET /api/model/features`
- `POST /api/predict`
- `GET /api/predictions/history`

## 13. Model Evaluation Results
*Results are populated automatically after you manually run `08_Model_Evaluation_Tuning.ipynb`.*
No placeholder or fake metrics are included in this repository.

## 14. Screenshots
*(Add screenshots of Home, Prediction, Analytics Dashboard, Dataset Explorer, and ML Lifecycle pages after running the app.)*

## 15. Limitations
- Predictions depend on historical listings in `House_Data.csv` and are **estimates**, not guaranteed market valuations.
- Properties in very rare locations (≤ 10 listings) are grouped under `'Other'`.
- Society amenities, floor number, building age, and exact GPS coordinates are not present in the dataset.

## 16. Future Scope
- Incorporate geospatial features (latitude/longitude, distance to metro/schools).
- Compare advanced ensembles such as Gradient Boosting (XGBoost, LightGBM).
- Automate scheduled drift monitoring and retraining pipelines.
