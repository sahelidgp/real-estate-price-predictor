import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ZIP_PATH = os.path.join(PROJECT_ROOT, "data", "archive.zip")
MODEL_PATH = os.path.join(PROJECT_ROOT, "trained_model.pkl")

TARGET_COLUMN = "SalePrice"

NUMERIC_FEATURES = [
    "Gr Liv Area",
    "Bedroom AbvGr",
    "Full Bath",
    "Overall Qual",
    "Year Built",
    "Total Bsmt SF",
    "Garage Cars",
    "Lot Area",
]

CATEGORICAL_FEATURES = ["Neighborhood"]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

NEIGHBORHOODS = [
    "Blmngtn", "Blueste", "BrDale", "BrkSide", "ClearCr", "CollgCr", "Crawfor",
    "Edwards", "Gilbert", "Greens", "GrnHill", "IDOTRR", "Landmrk", "MeadowV",
    "Mitchel", "NAmes", "NPkVill", "NWAmes", "NoRidge", "NridgHt", "OldTown",
    "SWISU", "Sawyer", "SawyerW", "Somerst", "StoneBr", "Timber", "Veenker",
]
