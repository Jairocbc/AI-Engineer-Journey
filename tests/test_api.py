from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_predict_endpoint():
    payload = {
        "Recency": 15.0,
        "Frequency": 5.0,
        "Monetary": 1250.50,
        "HasMultipleOrders": 1,
        "UniqueProducts": 32.0,
        "ReturnRate": 0.02,
        "CustomerLifetime": 180.0,
        "AvgDaysBetweenOrders": 36.0,
        "RecentOrders30d": 1.0,
        "RecentRevenue30d": 250.0,
        "RecentOrders90d": 3.0,
        "RecentRevenue90d": 750.0
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "probability_class_1" in data
