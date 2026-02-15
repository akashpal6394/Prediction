# Per-Capita Income Prediction

**Overview**
- **What:** A lightweight ML project that predicts per-capita income for future years using historical socioeconomic data.
- **Goal:** Provide reproducible training and inference steps so researchers and practitioners can reproduce results and generate year-by-year income forecasts.

**Model**
- **Type:** Tabular regression (examples: Gradient Boosting, Random Forest, or simple Neural Network).
- **Target:** Per-capita income for a given year.
- **Inputs (typical):** year, GDP, unemployment rate, education metrics, population, inflation, sector shares, and other macro / local indicators.

**Data**
- **Source:** Historical socioeconomic datasets (CSV/Parquet). This repository currently includes `canada.csv` at the project root.
- **Status:** `/canada.csv` is present but empty. Please replace it with a cleaned dataset or add a sample CSV.
- **Expected format:** One row per (region, year) or (country, year). A `year` column is required. The dataset should include a numeric target column named `income_per_capita` (or similar) and relevant features.
- **Suggested schema (example columns):**
	- `country` or `region`
	- `year`
	- `gdp`
	- `population`
	- `unemployment_rate`
	- `inflation`
	- `education_index` (or education-related metrics)
	- `sector_agriculture_share`, `sector_industry_share`, `sector_services_share`
	- `income_per_capita` (target)

- **Sample row (CSV):**

```
Canada,2019,1736423,37590000,5.7,1.9,0.78,0.02,0.22,0.76,43200
```

- **Notes:** Ensure numeric columns are clean (no thousands separators), missing values handled, and categorical fields encoded or kept for preprocessing. Save cleaned data to `data/cleaned.csv` for training.

**Quickstart**
- **Requirements:** Python 3.9+ and common ML packages: `pandas`, `scikit-learn`, `xgboost` (optional), `numpy`.
- **Install:**

```bash
python -m pip install -r requirements.txt
```

- **Train:**

```bash
# example: train.py --data data/cleaned.csv --target income_per_capita --out models/model.pkl
python train.py --data data/cleaned.csv --target income_per_capita --output models/model.pkl
```

- **Predict:**

```bash
# example: predict.py --model models/model.pkl --input data/for_predict.csv --output predictions.csv
python predict.py --model models/model.pkl --input data/for_predict.csv --output predictions.csv
```

**Example (Python)**

```python
import pandas as pd
from joblib import load

df = pd.read_csv('data/for_predict.csv')
model = load('models/model.pkl')
preds = model.predict(df.drop(columns=['region','year'], errors='ignore'))
df['predicted_income_per_capita'] = preds
df.to_csv('predictions.csv', index=False)
```

**Evaluation**
- Typical regression metrics: **RMSE**, **MAE**, **R²**. Use time-based (rolling or holdout years) validation to respect temporal structure.

**Reproducibility Tips**
- Split by time (train on past years, validate on later years). Use feature scaling only fitted on train. Log random seeds for deterministic runs.
- Save preprocessing pipeline (e.g., `sklearn` `Pipeline`) together with model.

**Repository Structure (suggested)**
- `data/` — input datasets (raw and processed)
- `notebooks/` — EDA and modeling notebooks
- `src/` — training and inference scripts (`train.py`, `predict.py`, `utils.py`)
- `models/` — saved model artifacts
- `requirements.txt` — Python dependencies
- `README.md` — this file

**Next steps**
- Add example `data/cleaned.csv` or a data sample, implement `train.py` and `predict.py` if missing, and include a small notebook demonstrating model training and temporal validation.

**License & Contributing**
- Add a LICENSE file and contribution guidelines if you plan to open-source the project.

If you'd like, I can scaffold `train.py` / `predict.py` and a sample `requirements.txt` next.
Predicts the per capita income of the canadaians per year using the given data set.
