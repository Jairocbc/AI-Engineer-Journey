from pathlib import Path
from typing import Optional
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Customer Churn / Repurchase API",
    description="API de inferencia en producción para Random Forest",
    version="1.0.0"
)

MODEL_PATH = Path("models/best_benchmark_random_forest.pkl")

try:
    model = joblib.load(MODEL_PATH)
except Exception:
    model = None

class PredictionInput(BaseModel):
    Recency: float = Field(..., description="Días desde la última compra")
    Frequency: float = Field(..., description="Cantidad total de compras")
    Monetary: float = Field(..., description="Monto total gastado")
    HasMultipleOrders: int = Field(..., description="1 si tiene >1 orden, 0 si no")
    UniqueProducts: float = Field(..., description="Cantidad de productos distintos")
    ReturnRate: float = Field(..., description="Tasa de devolución")
    CustomerLifetime: float = Field(..., description="Días entre primera y última compra")
    AvgDaysBetweenOrders: Optional[float] = Field(0.0, description="Promedio días entre órdenes")
    RecentOrders30d: float = Field(..., description="Órdenes en últimos 30 días")
    RecentRevenue30d: float = Field(..., description="Ingresos en últimos 30 días")
    RecentOrders90d: float = Field(..., description="Órdenes en últimos 90 días")
    RecentRevenue90d: float = Field(..., description="Ingresos en últimos 90 días")

class PredictionOutput(BaseModel):
    prediction: int
    probability_class_1: float

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionOutput)
def predict(payload: PredictionInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Modelo no encontrado en el contenedor.")
    df = pd.DataFrame([payload.model_dump()])
    pred = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1] if hasattr(model, "predict_proba") else 0.0
    return PredictionOutput(prediction=int(pred), probability_class_1=float(prob))
