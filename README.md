# Real Estate Price Predictor

[![Live Demo](https://img.shields.io/badge/Live-Demo-brightgreen)](https://real-estate-price-predictor-1-d5hf.onrender.com)

An end-to-end real estate price prediction project unified around the **Ames Housing dataset** (`data/archive.zip` / `extracted_data/AmesHousing.csv`). Both the training pipeline and the Streamlit web app use the same feature schema, preprocessing pipeline, `log1p`/`expm1` target transformation, and saved `trained_model.pkl` artifact.

---

## Model & Benchmark Results

Trained and evaluated on an 80/20 split of all `2,930` records from `AmesHousing.csv` (`2,344` training samples, `586` held-out test samples) using `python run_pipeline.py`:

| Model | MAE (USD) | RMSE (USD) | R² |
|-------|-----------|------------|----|
| **Linear Regression** (`log1p`/`expm1` target) | \$19,707.43 | \$35,801.76 | 0.8401 |
| **Random Forest Regressor** (`n_estimators=200`, `max_depth=15`, `log1p`/`expm1` target) | **\$18,038.91** | **\$28,931.48** | **0.8956** |

`run_pipeline.py` trains and compares both models, selects the higher-scoring `RandomForestRegressor` pipeline, and saves the complete fitted scikit-learn `Pipeline` (`ColumnTransformer` + `TransformedTargetRegressor`) to `trained_model.pkl`.

### Unified Feature Schema (`src/config.py`)

Both training and inference expect the same 9 raw features (target: `SalePrice` in USD):

- **Numeric (`SimpleImputer(strategy="median")` + `StandardScaler`):** `Gr Liv Area`, `Bedroom AbvGr`, `Full Bath`, `Overall Qual`, `Year Built`, `Total Bsmt SF`, `Garage Cars`, `Lot Area`
- **Categorical (`SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`):** `Neighborhood` (28 Ames neighborhoods)

Because `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` is part of the saved `Pipeline`, `model.predict(...)` automatically returns predictions in actual USD without manual log/inverse-log conversions.

---

## Streamlit Web App (`app.py`)

`app.py` loads the exact fitted `Pipeline` from `trained_model.pkl` and provides:

- Interactive property inputs for all 9 Ames Housing features
- Predicted sale price (`$`) and price per sq ft (`$/sq ft`)
- Neighborhood comparison chart across Ames neighborhoods using `model.predict`
- Aggregated feature importance chart extracted from the fitted Random Forest inside `trained_model.pkl`

### Run Locally

```bash
git clone https://github.com/sahelidgp/real-estate-price-predictor.git
cd real-estate-price-predictor

python -m venv venv
venv\Scripts\activate         # Windows
# source venv/bin/activate    # Linux/Mac

pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### Render Deployment

`render.yaml` installs `requirements.txt` (`streamlit`, `pandas`, `numpy`, `scikit-learn`) on Python `3.12.8` and runs:

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

Live demo: [real-estate-price-predictor-1-d5hf.onrender.com](https://real-estate-price-predictor-1-d5hf.onrender.com)

---

## Training & Deployment Pipelines

### Reproducing `trained_model.pkl` (`run_pipeline.py`)

```bash
python run_pipeline.py
```

- When **ZenML & MLflow** are installed and configured, `run_pipeline.py` runs the ZenML `ml_pipeline` (`pipelines/training_pipeline.py`) and logs runs to `mlruns/`.
- When **ZenML/MLflow** are not installed (or with `python run_pipeline.py --local`), it runs the exact same `src/` ingestion, splitting, training, comparison, and evaluation steps locally and exports `trained_model.pkl`.

### MLflow Serving & Sample Inference (`run_deployment.py`, `sample_predict.py`)

- `python run_deployment.py` runs `continuous_deployment_pipeline` and `inference_pipeline` (`pipelines/deployment_pipeline.py`) using ZenML + MLflow.
- `python run_deployment.py --stop-service` stops the running MLflow prediction service.
- `python sample_predict.py` sends a sample `dataframe_records` JSON request with the 9 unified features to `http://127.0.0.1:8000/invocations`.
- `mlflow ui` launches the MLflow UI at `http://localhost:5000`.

> **Note:** `requirements.txt` keeps deployment lightweight for Streamlit/Render. Running ZenML orchestration, MLflow serving, or `analysis/EDA.ipynb` additionally requires `zenml`, `mlflow`, `click`, `rich`, `requests`, `matplotlib`, and `seaborn`.

---

## Project Structure

```text
real-estate-price-predictor/
├── app.py                        # Streamlit app loading trained_model.pkl
├── trained_model.pkl             # Complete fitted Pipeline (ColumnTransformer + RandomForest)
├── requirements.txt              # Streamlit app dependencies
├── render.yaml                   # Render deployment configuration
├── config.yaml                   # ZenML model configuration
├── run_pipeline.py               # Training entrypoint (ZenML or local fallback)
├── run_deployment.py             # ZenML + MLflow deployment entrypoint
├── sample_predict.py             # Sample HTTP inference script
├── pipelines/                    # ZenML training and deployment pipelines
├── steps/                        # ZenML pipeline steps
├── src/                          # Shared config, ingestion, preprocessing, model & evaluation modules
├── data/                         # Zipped Ames Housing dataset (archive.zip)
├── extracted_data/               # Extracted AmesHousing.csv
├── analysis/                     # EDA notebook and analysis utilities
└── explanations/                 # Standalone design pattern examples
```

*(Running with MLflow creates a local `mlruns/` tracking directory, which is gitignored.)*

## Author

- **Saheli Mahanty** — [@sahelidgp](https://github.com/sahelidgp)
