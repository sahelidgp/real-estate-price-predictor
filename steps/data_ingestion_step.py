import pandas as pd
from src.config import FEATURE_COLUMNS, TARGET_COLUMN
from src.ingest_data import DataIngestorFactory
from zenml import step


@step
def data_ingestion_step(file_path: str) -> pd.DataFrame:
    """Ingest data from a ZIP file and keep the unified model feature + target columns."""
    data_ingestor = DataIngestorFactory.get_data_ingestor(".zip")
    df = data_ingestor.ingest(file_path)
    selected_columns = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c in df.columns]
    return df[selected_columns].copy()
