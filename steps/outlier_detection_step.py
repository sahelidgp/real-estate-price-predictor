import logging

import pandas as pd
from src.outlier_detection import OutlierDetector, ZScoreOutlierDetection
from zenml import step


@step
def outlier_detection_step(df: pd.DataFrame, column_name: str = "SalePrice") -> pd.DataFrame:
    """Detects and removes extreme outliers on `column_name` while preserving all columns."""
    logging.info(f"Starting outlier detection step with DataFrame of shape: {df.shape}")

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("Input df must be a non-null pandas DataFrame.")

    if column_name not in df.columns:
        raise ValueError(f"Column '{column_name}' does not exist in the DataFrame.")

    outlier_detector = OutlierDetector(ZScoreOutlierDetection(threshold=3))
    outliers = outlier_detector.detect_outliers(df[[column_name]])
    df_cleaned = df.loc[(~outliers).all(axis=1)].copy()
    logging.info(f"Outlier detection completed. Shape after removal: {df_cleaned.shape}")
    return df_cleaned
