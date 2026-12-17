import logging
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def build_preprocessor(
    numerical_cols: list = None,
    categorical_cols: list = None,
) -> ColumnTransformer:
    """Create the shared preprocessing ColumnTransformer for numeric and categorical features."""
    num_cols = list(numerical_cols) if numerical_cols is not None else list(NUMERIC_FEATURES)
    cat_cols = list(categorical_cols) if categorical_cols is not None else list(CATEGORICAL_FEATURES)

    numerical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ]
    )


class ModelBuildingStrategy(ABC):
    @abstractmethod
    def build_and_train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """Build and train a full preprocessing + regression pipeline."""
        pass


class _SklearnPipelineStrategy(ModelBuildingStrategy):
    """Shared base for scikit-learn regression pipelines with log1p/expm1 target transform."""

    def __init__(self, regressor, label: str):
        self._regressor = regressor
        self._label = label

    def build_and_train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        if not isinstance(X_train, pd.DataFrame):
            raise TypeError("X_train must be a pandas DataFrame.")
        if not isinstance(y_train, pd.Series):
            raise TypeError("y_train must be a pandas Series.")

        numerical_cols = [c for c in NUMERIC_FEATURES if c in X_train.columns]
        categorical_cols = [c for c in CATEGORICAL_FEATURES if c in X_train.columns]
        if not numerical_cols and not categorical_cols:
            numerical_cols = X_train.select_dtypes(include="number").columns.tolist()
            categorical_cols = X_train.select_dtypes(exclude="number").columns.tolist()

        preprocessor = build_preprocessor(numerical_cols, categorical_cols)
        target_model = TransformedTargetRegressor(
            regressor=self._regressor,
            func=np.log1p,
            inverse_func=np.expm1,
        )
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", target_model)])

        logging.info(f"Training {self._label} pipeline on {len(X_train)} samples.")
        pipeline.fit(X_train, y_train)
        logging.info(f"{self._label} training completed.")
        return pipeline


class LinearRegressionStrategy(_SklearnPipelineStrategy):
    def __init__(self):
        super().__init__(LinearRegression(), "Linear Regression")


class RandomForestStrategy(_SklearnPipelineStrategy):
    def __init__(self, n_estimators: int = 200, max_depth: int = 15, random_state: int = 42):
        super().__init__(
            RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
                n_jobs=-1,
            ),
            "Random Forest Regressor",
        )


class ModelBuilder:
    def __init__(self, strategy: ModelBuildingStrategy):
        self._strategy = strategy

    def set_strategy(self, strategy: ModelBuildingStrategy):
        logging.info("Switching model building strategy.")
        self._strategy = strategy

    def build_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        logging.info("Building and training the model using the selected strategy.")
        return self._strategy.build_and_train_model(X_train, y_train)
