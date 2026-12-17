import pickle

import click

from src.config import DATA_ZIP_PATH, FEATURE_COLUMNS, MODEL_PATH, TARGET_COLUMN
from src.data_splitter import DataSplitter, SimpleTrainTestSplitStrategy
from src.ingest_data import DataIngestorFactory
from src.model_building import LinearRegressionStrategy, ModelBuilder, RandomForestStrategy
from src.model_evaluator import ModelEvaluator, RegressionModelEvaluationStrategy


def run_local_training() -> dict:
    """Train and compare Linear Regression vs Random Forest directly using src/ modules."""
    df = DataIngestorFactory.get_data_ingestor(".zip").ingest(DATA_ZIP_PATH)
    df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].dropna(subset=[TARGET_COLUMN]).copy()

    X_train, X_test, y_train, y_test = DataSplitter(SimpleTrainTestSplitStrategy()).split(
        df, TARGET_COLUMN
    )

    evaluator = ModelEvaluator(RegressionModelEvaluationStrategy())
    results = {}
    trained_pipelines = {}

    for name, strategy in [
        ("Linear Regression", LinearRegressionStrategy()),
        ("Random Forest", RandomForestStrategy()),
    ]:
        pipeline = ModelBuilder(strategy).build_model(X_train, y_train)
        metrics = evaluator.evaluate(pipeline, X_test, y_test)
        results[name] = metrics
        trained_pipelines[name] = pipeline
        print(
            f"{name}: MAE=${metrics['MAE']:,.2f} | RMSE=${metrics['RMSE']:,.2f} | R2={metrics['R-Squared']:.4f}"
        )

    best_name = max(results, key=lambda k: results[k]["R-Squared"])
    best_pipeline = trained_pipelines[best_name]
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(best_pipeline, f)
    print(f"Selected {best_name} (R2={results[best_name]['R-Squared']:.4f}) -> saved to {MODEL_PATH}")
    return results


@click.command()
@click.option(
    "--local",
    is_flag=True,
    default=False,
    help="Run training directly without ZenML orchestration.",
)
def main(local: bool):
    """Run the training pipeline (ZenML if available, or local src/ runner)."""
    if not local:
        try:
            from pipelines.training_pipeline import ml_pipeline
            from zenml.integrations.mlflow.mlflow_utils import get_tracking_uri

            ml_pipeline()
            print(
                "Now run \n "
                f"    mlflow ui --backend-store-uri '{get_tracking_uri()}'\n"
                "To inspect your experiment runs within the mlflow UI."
            )
            return
        except ImportError:
            print("ZenML/MLflow not installed; running local scikit-learn training pipeline...")

    run_local_training()


if __name__ == "__main__":
    main()
