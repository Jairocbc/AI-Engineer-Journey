from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from app.monitoring import calculate_drift

app = FastAPI(
    title="Customer Churn / Repurchase API",
    description="API de inferencia en producción para Random Forest con Monitoreo de Data Drift",
    version="1.1.0"
)

# Cargar el modelo
model = joblib.load("model/model.pkl")

class PredictionInput(BaseModel):
    Recency: float
    Frequency: float
    Monetary: float
    HasMultipleOrders: int
    UniqueProducts: float
    ReturnRate: float
    CustomerLifetime: float
    AvgDaysBetweenOrders: float
    RecentOrders30d: float
    RecentRevenue30d: float
    RecentOrders90d: float
    RecentRevenue90d: float

class PredictionOutput(BaseModel):
    prediction: int
    probability_class_1: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    df = pd.DataFrame([input_data.model_dump()])
    prediction = model.predict(df)[0]
    probabilities = model.predict_proba(df)[0]
    return PredictionOutput(
        prediction=int(prediction),
        probability_class_1=float(probabilities[1])
    )

@app.post("/metrics/drift")
def check_drift(input_data: PredictionInput):
    drift_results = calculate_drift(input_data.model_dump())
    return drift_results
