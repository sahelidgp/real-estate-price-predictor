import json

import numpy as np
import pandas as pd
from src.config import FEATURE_COLUMNS
from zenml import step
from zenml.integrations.mlflow.services import MLFlowDeploymentService


@step(enable_cache=False)
def predictor(
    service: MLFlowDeploymentService,
    input_data: str,
) -> np.ndarray:
    """Run an inference request against a deployed MLflow prediction service."""
    service.start(timeout=10)

    data = json.loads(input_data)
    columns = data.get("columns", FEATURE_COLUMNS)
    df = pd.DataFrame(data["data"], columns=columns)[FEATURE_COLUMNS]

    return service.predict(df)
