from src.config import DATA_ZIP_PATH, MODEL_PATH, TARGET_COLUMN
from steps.data_ingestion_step import data_ingestion_step
from steps.data_splitter_step import data_splitter_step
from steps.handle_missing_values_step import handle_missing_values_step
from steps.model_building_step import model_building_step
from steps.model_evaluator_step import model_evaluator_step
from zenml import Model, pipeline


@pipeline(
    model=Model(
        name="prices_predictor"
    ),
)
def ml_pipeline():
    """End-to-end ZenML training pipeline unified with the Streamlit application."""
    raw_data = data_ingestion_step(file_path=DATA_ZIP_PATH)

    # Drop rows only if the target value itself is missing; feature imputation happens inside the Pipeline.
    clean_data = handle_missing_values_step(raw_data, strategy="drop")

    X_train, X_test, y_train, y_test = data_splitter_step(clean_data, target_column=TARGET_COLUMN)

    # Compare baseline Linear Regression with Random Forest; export Random Forest pipeline to trained_model.pkl
    lr_model = model_building_step(
        X_train=X_train, y_train=y_train, model_type="linear_regression", export_path=""
    )
    model_evaluator_step(trained_model=lr_model, X_test=X_test, y_test=y_test)

    rf_model = model_building_step(
        X_train=X_train, y_train=y_train, model_type="random_forest", export_path=MODEL_PATH
    )
    model_evaluator_step(trained_model=rf_model, X_test=X_test, y_test=y_test)

    return rf_model


if __name__ == "__main__":
    ml_pipeline()
