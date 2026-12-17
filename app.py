# app.py - Streamlit Real Estate Price Predictor
# Loads the complete fitted scikit-learn Pipeline saved to trained_model.pkl

from datetime import datetime
import os
import pickle

import pandas as pd
import streamlit as st

from src.config import DATA_ZIP_PATH, FEATURE_COLUMNS, MODEL_PATH, NEIGHBORHOODS, TARGET_COLUMN
from src.data_splitter import DataSplitter, SimpleTrainTestSplitStrategy
from src.ingest_data import DataIngestorFactory
from src.model_building import ModelBuilder, RandomForestStrategy

# ============================================
# PAGE CONFIGURATION
# ============================================
st.set_page_config(
    page_title="Real Estate Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================
# CUSTOM CSS
# ============================================
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 0;
    }
    .sub-header {
        text-align: center;
        color: #6B7280;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 1rem;
        text-align: center;
        margin: 1rem 0;
    }
    .prediction-price {
        font-size: 3rem;
        font-weight: bold;
        color: white;
        margin: 0;
    }
    .prediction-label {
        font-size: 1rem;
        color: #E0E7FF;
        margin-bottom: 0.5rem;
    }
    .footer {
        text-align: center;
        color: #9CA3AF;
        margin-top: 3rem;
        padding: 1rem;
        font-size: 0.8rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ============================================
# HEADER
# ============================================
st.markdown('<h1 class="main-header">🏠 Real Estate Price Predictor</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Ames Housing Market Price Prediction (Unified ML Pipeline)</p>',
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    """Load the fitted Pipeline from trained_model.pkl, rebuilding if sklearn versions differ."""
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, "rb") as f:
                return pickle.load(f), "pickle"
        except Exception:
            pass

    if os.path.exists(DATA_ZIP_PATH):
        df = DataIngestorFactory.get_data_ingestor(".zip").ingest(DATA_ZIP_PATH)
        df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].dropna(subset=[TARGET_COLUMN]).copy()
        X_train, _, y_train, _ = DataSplitter(SimpleTrainTestSplitStrategy()).split(
            df, TARGET_COLUMN
        )
        pipeline = ModelBuilder(RandomForestStrategy()).build_model(X_train, y_train)
        return pipeline, "rebuilt"

    return None, None


def build_input_df(
    gr_liv_area: int,
    bedroom_abvgr: int,
    full_bath: int,
    overall_qual: int,
    year_built: int,
    total_bsmt_sf: int,
    garage_cars: int,
    lot_area: int,
    neighborhood: str,
) -> pd.DataFrame:
    """Create a single-row DataFrame matching the fitted pipeline's raw input schema."""
    return pd.DataFrame(
        {
            "Gr Liv Area": [gr_liv_area],
            "Bedroom AbvGr": [bedroom_abvgr],
            "Full Bath": [full_bath],
            "Overall Qual": [overall_qual],
            "Year Built": [year_built],
            "Total Bsmt SF": [float(total_bsmt_sf)],
            "Garage Cars": [float(garage_cars)],
            "Lot Area": [lot_area],
            "Neighborhood": [neighborhood],
        }
    )[FEATURE_COLUMNS]


def get_aggregated_feature_importances(pipeline) -> pd.DataFrame:
    """Extract feature importances from the fitted pipeline, aggregating one-hot Neighborhood columns."""
    regressor = getattr(pipeline.named_steps.get("model"), "regressor_", None)
    preprocessor = pipeline.named_steps.get("preprocessor")
    if regressor is None or not hasattr(regressor, "feature_importances_") or preprocessor is None:
        return pd.DataFrame()

    raw_names = preprocessor.get_feature_names_out()
    importances = regressor.feature_importances_
    grouped = {}
    for raw_name, imp in zip(raw_names, importances):
        clean_name = raw_name.split("__", 1)[-1]
        base_name = "Neighborhood" if clean_name.startswith("Neighborhood_") else clean_name
        grouped[base_name] = grouped.get(base_name, 0.0) + float(imp)

    return pd.DataFrame(
        {"Feature": list(grouped.keys()), "Importance": list(grouped.values())}
    ).sort_values("Importance", ascending=False)


# ============================================
# SIDEBAR
# ============================================
with st.sidebar:
    st.markdown("### 📊 About This Tool")
    st.markdown(
        """
    Trained on the **Ames Housing dataset** (`2,930` sales records) using the
    same scikit-learn `Pipeline` exported by `run_pipeline.py`:
    - Numeric imputation & standard scaling
    - One-hot encoding for `Neighborhood`
    - `log1p` / `expm1` target transformation
    - Random Forest Regressor (`200` trees)
    """
    )
    st.markdown("---")
    st.markdown("### 💾 Model Status")

model, load_source = load_model()
model_exists = model is not None

if model_exists:
    if load_source == "pickle":
        st.sidebar.success("✅ Loaded fitted pipeline from trained_model.pkl")
    else:
        st.sidebar.success("✅ Fitted unified pipeline for current scikit-learn runtime")
    target_reg = model.named_steps.get("model") if hasattr(model, "named_steps") else None
    inner_reg = getattr(target_reg, "regressor_", None)
    if inner_reg is not None and hasattr(inner_reg, "n_estimators"):
        st.sidebar.info(f"📊 Model: Random Forest ({inner_reg.n_estimators} trees)")
    st.sidebar.info(f"📋 Features: {len(FEATURE_COLUMNS)} raw inputs")
else:
    st.sidebar.error("❌ Model and dataset not found")
    st.error("❌ Could not load trained_model.pkl or data/archive.zip. Run `python run_pipeline.py` first.")
    st.stop()

# ============================================
# MAIN INPUT FORM
# ============================================
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 📏 Living & Lot Size")
    gr_liv_area = st.number_input(
        "Above-Ground Living Area (sq ft)",
        min_value=300,
        max_value=6000,
        value=1500,
        step=50,
    )
    total_bsmt_sf = st.number_input(
        "Total Basement Area (sq ft)",
        min_value=0,
        max_value=4000,
        value=900,
        step=50,
    )
    lot_area = st.number_input(
        "Lot Area (sq ft)",
        min_value=1000,
        max_value=100000,
        value=9500,
        step=250,
    )

with col2:
    st.markdown("### 🛏️ Rooms & Parking")
    bedroom_abvgr = st.number_input("Bedrooms", min_value=0, max_value=8, value=3, step=1)
    full_bath = st.number_input("Full Bathrooms", min_value=0, max_value=5, value=2, step=1)
    garage_cars = st.number_input("Garage Capacity (cars)", min_value=0, max_value=5, value=2, step=1)

with col3:
    st.markdown("### 🏗️ Quality & Location")
    overall_qual = st.slider("Overall Quality (1–10)", min_value=1, max_value=10, value=6)
    year_built = st.number_input("Year Built", min_value=1872, max_value=2010, value=1995, step=1)
    neighborhood = st.selectbox(
        "Neighborhood",
        NEIGHBORHOODS,
        index=NEIGHBORHOODS.index("CollgCr"),
    )

# ============================================
# OPTIONS
# ============================================
with st.expander("🔧 Analysis Options"):
    compare_neighborhoods = st.checkbox("Compare across neighborhoods", value=True)
    show_feature_importance = st.checkbox("Show feature importance", value=True)

st.markdown("---")
_, col_btn, _ = st.columns([1, 2, 1])
with col_btn:
    predict_button = st.button("🔮 Predict Price", use_container_width=True, type="primary")

# ============================================
# PREDICTION
# ============================================
if predict_button and model_exists:
    input_data = build_input_df(
        gr_liv_area,
        bedroom_abvgr,
        full_bath,
        overall_qual,
        year_built,
        total_bsmt_sf,
        garage_cars,
        lot_area,
        neighborhood,
    )

    try:
        prediction = float(model.predict(input_data)[0])
        price_per_sqft = prediction / gr_liv_area

        st.markdown("---")
        st.markdown(
            f"""
            <div class="prediction-box">
                <p class="prediction-label">🏠 Estimated Sale Price ({neighborhood})</p>
                <p class="prediction-price">&#36;{prediction:,.2f}</p>
                <p style="color: #E0E7FF; text-align: center; margin-bottom: 0;">≈ &#36;{price_per_sqft:,.0f} per sq ft</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if compare_neighborhoods:
            st.markdown("### 📍 Neighborhood Comparison")
            st.markdown("Estimated price for the same property across selected Ames neighborhoods:")
            sample_neighborhoods = sorted(
                set(["OldTown", "Edwards", "NAmes", "CollgCr", "Gilbert", "Somerst", "NridgHt", "NoRidge", neighborhood])
            )
            comparison_rows = []
            for nb in sample_neighborhoods:
                nb_df = build_input_df(
                    gr_liv_area,
                    bedroom_abvgr,
                    full_bath,
                    overall_qual,
                    year_built,
                    total_bsmt_sf,
                    garage_cars,
                    lot_area,
                    nb,
                )
                comparison_rows.append({"Neighborhood": nb, "Predicted Price ($)": float(model.predict(nb_df)[0])})

            comp_df = pd.DataFrame(comparison_rows).sort_values("Predicted Price ($)", ascending=False)
            st.bar_chart(comp_df.set_index("Neighborhood"))

        if show_feature_importance:
            importance_df = get_aggregated_feature_importances(model)
            if not importance_df.empty:
                st.markdown("### 🌳 Feature Importance")
                st.bar_chart(importance_df.set_index("Feature"))
                st.caption("Feature importances extracted directly from the fitted Random Forest pipeline.")

    except Exception as e:
        st.error(f"Prediction error: {e}")

# ============================================
# FOOTER
# ============================================
st.markdown("---")
st.markdown(
    f"""
    <div class="footer">
        <p>🏠 <strong>Real Estate Price Predictor</strong> | Ames Housing Dataset &amp; Unified Scikit-Learn Pipeline</p>
        <p>📅 {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
    </div>
    """,
    unsafe_allow_html=True,
)
