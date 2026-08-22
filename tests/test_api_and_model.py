import pytest
from fastapi.testclient import TestClient
import pandas as pd
from api import app
from src.inference import CustomerPredictor

client = TestClient(app)

def test_read_root():
    """Valida que el endpoint raíz responda correctamente."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "online", "message": "API de predicción de recompra operando correctamente."}

def test_customer_predictor_initialization():
    """Valida que el predictor cargue el artefacto del modelo correctamente."""
    predictor = CustomerPredictor()
    assert predictor.pipeline is not None
    assert len(predictor.feature_columns) > 0

def test_predictor_empty_dataframe():
    """Valida que el predictor lance un ValueError si recibe un DataFrame vacío."""
    predictor = CustomerPredictor()
    with pytest.raises(ValueError, match="El DataFrame de entrada está vacío."):
        predictor.predict(pd.DataFrame())

def test_predict_endpoint_success():
    """Valida que el endpoint POST /predict procese una petición válida y retorne el contrato esperado."""
    payload = {
        "Recency": 15.0,
        "Frequency": 12.0,
        "Monetary": 2500.50,
        "HasMultipleOrders": 1,
        "UniqueProducts": 45.0,
        "ReturnRate": 0.05,
        "CustomerLifetime": 180.0,
        "AvgDaysBetweenOrders": 15.0,
        "RecentOrders30d": 2.0,
        "RecentRevenue30d": 400.0,
        "RecentOrders90d": 5.0,
        "RecentRevenue90d": 1100.0
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    assert data["status"] == "success"
    assert "repurchase_probability" in data
    assert "risk_segment" in data
    assert 0.0 <= data["repurchase_probability"] <= 1.0

def test_predict_endpoint_validation_error():
    """Valida que la API rechace payloads con tipos de datos incorrectos o incompletos (Pydantic)."""
    bad_payload = {
        "Recency": "no-es-un-numero",
        "Frequency": 5.0
    }
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422
