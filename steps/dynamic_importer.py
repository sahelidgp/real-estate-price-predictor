import pandas as pd
from zenml import step


@step
def dynamic_importer() -> str:
    """Returns sample Ames Housing property records matching the unified model schema."""
    data = {
        "Gr Liv Area": [1710, 1262],
        "Bedroom AbvGr": [3, 3],
        "Full Bath": [2, 2],
        "Overall Qual": [7, 6],
        "Year Built": [2003, 1976],
        "Total Bsmt SF": [856.0, 1262.0],
        "Garage Cars": [2.0, 2.0],
        "Lot Area": [8450, 9600],
        "Neighborhood": ["CollgCr", "Veenker"],
    }
    df = pd.DataFrame(data)
    return df.to_json(orient="split")
