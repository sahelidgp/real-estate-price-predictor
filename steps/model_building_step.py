import logging
import pickle
from typing import Annotated

import mlflow
import pandas as pd
from sklearn.pipeline import Pipeline
from src.config import MODEL_PATH
from src.model_building import LinearRegressionStrategy, ModelBuilder, RandomForestStrategy
from zenml import ArtifactConfig, Model, step
from zenml.client import Client

experiment_tracker = Client().active_stack.experiment_tracker
experiment_tracker_name = experiment_tracker.name if experiment_tracker else None

model = Model(
    name="prices_predictor",
    version=None,
    license="Apache 2.0",
    description="Price prediction model for houses (Ames Housing).",
)


@step(enable_cache=False, experiment_tracker=experiment_tracker_name, model=model)
def model_building_step(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str = "random_forest",
    export_path: str = MODEL_PATH,
) -> Annotated[Pipeline, ArtifactConfig(name="sklearn_pipeline", is_model_artifact=True)]:
    """Build and train the unified preprocessing + regression pipeline."""
    strategies = {
        "random_forest": RandomForestStrategy(),
        "linear_regression": LinearRegressionStrategy(),
    }
    if model_type not in strategies:
        raise ValueError(f"Unsupported model_type: {model_type}. Expected one of {list(strategies)}.")

    builder = ModelBuilder(strategies[model_type])

    if not mlflow.active_run():
        mlflow.start_run()

    try:
        mlflow.sklearn.autolog()
        pipeline = builder.build_model(X_train, y_train)
        if export_path:
            with open(export_path, "wb") as f:
                pickle.dump(pipeline, f)
            logging.info(f"Saved trained pipeline to {export_path}")
    finally:
        mlflow.end_run()

    return pipeline
