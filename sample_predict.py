import json

import requests

# URL of the MLflow prediction server
url = "http://127.0.0.1:8000/invocations"

# Sample input data matching the unified Ames Housing schema
input_data = {
    "dataframe_records": [
        {
            "Gr Liv Area": 1710,
            "Bedroom AbvGr": 3,
            "Full Bath": 2,
            "Overall Qual": 7,
            "Year Built": 2003,
            "Total Bsmt SF": 856.0,
            "Garage Cars": 2.0,
            "Lot Area": 8450,
            "Neighborhood": "CollgCr",
        }
    ]
}

response = requests.post(
    url,
    headers={"Content-Type": "application/json"},
    data=json.dumps(input_data),
)

if response.status_code == 200:
    print("Prediction (USD):", response.json())
else:
    print(f"Error: {response.status_code}")
    print(response.text)
