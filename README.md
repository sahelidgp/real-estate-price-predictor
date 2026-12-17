# Real Estate Price Predictor

[![Live Demo](https://img.shields.io/badge/Live-Demo-brightgreen)](https://real-estate-price-predictor-1-d5hf.onrender.com)

A real estate price prediction project containing:

1. **Streamlit Web App (`app.py`)** — interactive frontend using a pre-trained Random Forest Regressor (`trained_model.pkl`) and deployed on Render via `render.yaml`.
2. **ZenML & MLflow Pipeline (`run_pipeline.py`, `run_deployment.py`)** — end-to-end training, evaluation, and local MLflow deployment pipelines on the Ames Housing dataset (`data/archive.zip`).
3. **Exploratory Data Analysis (`analysis/`)** — Jupyter notebook (`analysis/EDA.ipynb`) and modular inspection/visualization utilities (`analysis/analyze_src/`).

---

## Web App (`app.py`)

The Streamlit application loads the pre-trained `RandomForestRegressor` (`n_estimators=200`, `max_depth=15`) from `trained_model.pkl` and predicts property prices from four inputs:

- **Area (sq ft)** (`200` – `10,000`)
- **Bedrooms** (`1` – `10`)
- **Bathrooms** (`1` – `8`)
- **Location** (`Downtown`, `Suburb`, `Prime Area`, one-hot encoded as `location_Downtown`, `location_Prime Area`, `location_Suburb`)

### Implemented UI Features
- Predicted market price and estimated price per sq ft
- Optional rule-of-thumb factor breakdown (`₹5,000`/sq ft, `₹200,000`/bedroom, `₹150,000`/bathroom, and `+30%` Prime Area / `+15%` Downtown / `+0%` Suburb location premium) displayed alongside the model prediction
- Optional location comparison bar chart across `Downtown`, `Prime Area`, and `Suburb`
- Optional feature importance bar chart read from `trained_model.pkl`

### Running the Web App Locally

```bash
git clone https://github.com/sahelidgp/real-estate-price-predictor.git
cd real-estate-price-predictor

python -m venv venv
venv\Scripts\activate         # Windows
# source venv/bin/activate    # Linux/Mac

pip install -r requirements.txt
streamlit run app.py
```

Open your browser to `http://localhost:8501`.

### Render Deployment

`render.yaml` configures Render to install `requirements.txt` (`streamlit`, `pandas`, `numpy`, `scikit-learn`) with Python `3.12.8` and start the app using:

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

Live demo: [real-estate-price-predictor-1-d5hf.onrender.com](https://real-estate-price-predictor-1-d5hf.onrender.com)

---

## Training & Deployment Pipelines (ZenML + MLflow)

The ZenML pipelines operate on the Ames Housing dataset (`data/archive.zip` -> `extracted_data/AmesHousing.csv`).

### Training Pipeline (`run_pipeline.py`)

`python run_pipeline.py` executes `ml_pipeline` (`pipelines/training_pipeline.py`):

1. **Data Ingestion** (`steps/data_ingestion_step.py`, `src/ingest_data.py`) — extracts and reads the CSV from `data/archive.zip`.
2. **Missing Values Handling** (`steps/handle_missing_values_step.py`, `src/handle_missing_values.py`) — fills missing numeric values using column means (`strategy="mean"`).
3. **Feature Engineering** (`steps/feature_engineering_step.py`, `src/feature_engineering.py`) — applies `np.log1p` transformation to `Gr Liv Area` and `SalePrice`.
4. **Outlier Detection** (`steps/outlier_detection_step.py`, `src/outlier_detection.py`) — removes numeric rows with Z-score `> 3`.
5. **Data Splitting** (`steps/data_splitter_step.py`, `src/data_splitter.py`) — 80/20 train-test split (`random_state=42`) on `SalePrice`.
6. **Model Building** (`steps/model_building_step.py`) — trains a scikit-learn `Pipeline` (`ColumnTransformer` + `LinearRegression`) with MLflow autologging (`mlruns/`).
7. **Model Evaluation** (`steps/model_evaluator_step.py`, `src/model_evaluator.py`) — computes Mean Squared Error and R-Squared on the test split.

### Deployment & Inference (`run_deployment.py`, `sample_predict.py`)

- `python run_deployment.py` runs `continuous_deployment_pipeline` (which trains via `ml_pipeline` and deploys with `mlflow_model_deployer_step`) followed by `inference_pipeline` (`dynamic_importer` -> `prediction_service_loader` -> `predictor`).
- `python run_deployment.py --stop-service` stops the active MLflow prediction service.
- `python sample_predict.py` sends a sample JSON `dataframe_records` POST request to `http://127.0.0.1:8000/invocations`.
- To inspect logged MLflow runs:

```bash
mlflow ui
```

> **Note:** `requirements.txt` contains only the dependencies needed for `app.py`. Running `run_pipeline.py`, `run_deployment.py`, or `analysis/EDA.ipynb` additionally requires `zenml`, `mlflow`, `click`, `rich`, `requests`, `matplotlib`, and `seaborn`, with an active ZenML stack configured with an MLflow experiment tracker and model deployer.

---

## Project Structure

```text
real-estate-price-predictor/
├── app.py                        # Streamlit web application
├── trained_model.pkl             # Pre-trained RandomForestRegressor for app.py
├── requirements.txt              # Streamlit app dependencies
├── render.yaml                   # Render deployment configuration
├── config.yaml                   # ZenML model configuration
├── run_pipeline.py               # Entrypoint for ZenML training pipeline
├── run_deployment.py             # Entrypoint for ZenML + MLflow deployment pipeline
├── sample_predict.py             # Sample HTTP inference client
├── pipelines/                    # ZenML pipeline definitions
├── steps/                        # ZenML pipeline steps
├── src/                          # Data processing, feature engineering, model utilities
├── data/                         # Zipped Ames Housing dataset (archive.zip)
├── extracted_data/               # Extracted AmesHousing.csv
├── analysis/                     # EDA notebook and analysis helpers
├── explanations/                 # Standalone design pattern examples
└── mlruns/                       # Local MLflow tracking runs
```

## Author

- **Saheli Mahanty** — [@sahelidgp](https://github.com/sahelidgp)
