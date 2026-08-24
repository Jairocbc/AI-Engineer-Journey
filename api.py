import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, ConfigDict

DEFAULT_PATH = "best_model.joblib"
FALLBACK_PATH = "models/best_benchmark_random_forest.pkl"
MODEL_PATH = os.getenv("MODEL_PATH", DEFAULT_PATH if os.path.exists(DEFAULT_PATH) else FALLBACK_PATH)

app = FastAPI(
    title="Customer Repurchase Prediction API",
    description="API para predecir la probabilidad de recompra de clientes con validación estricta",
    version="1.0.0"
)

try:
    model = joblib.load(MODEL_PATH)
except Exception:
    model = None

class CustomerInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    Recency: float = Field(..., ge=0.0, description="Días desde la última compra")
    Frequency: float = Field(..., ge=0.0, description="Número total de compras")
    Monetary: float = Field(..., ge=0.0, description="Monto total gastado")
    HasMultipleOrders: int = Field(..., ge=0, le=1, description="Si tiene múltiples órdenes (1 o 0)")
    UniqueProducts: float = Field(..., ge=0.0, description="Cantidad de productos únicos")
    ReturnRate: float = Field(..., ge=0.0, le=1.0, description="Tasa de devolución (entre 0 y 1)")
    CustomerLifetime: float = Field(..., ge=0.0, description="Días de vida del cliente")
    AvgDaysBetweenOrders: float = Field(..., ge=0.0, description="Promedio de días entre órdenes")
    RecentOrders30d: float = Field(..., ge=0.0, description="Órdenes en los últimos 30 días")
    RecentRevenue30d: float = Field(..., ge=0.0, description="Ingresos en los últimos 30 días")
    RecentOrders90d: float = Field(..., ge=0.0, description="Órdenes en los últimos 90 días")
    RecentRevenue90d: float = Field(..., ge=0.0, description="Ingresos en los últimos 90 días")

def calculate_risk_segment(prob: float) -> str:
    if prob >= 0.7:
        return "Alto"
    elif prob >= 0.4:
        return "Medio"
    return "Bajo"

@app.get("/")
def read_root():
    return {
        "status": "online",
        "message": "API de predicción de recompra operando correctamente."
    }

@app.post("/predict")
def predict(input_data: CustomerInput):
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="El modelo no está cargado correctamente en el servidor."
        )

    try:
        payload = input_data.model_dump()
        data = pd.DataFrame([payload])

        if hasattr(model, "feature_names_in_"):
            data = data[model.feature_names_in_]

        prediction = model.predict(data)
        probability = float(model.predict_proba(data)[:, 1][0])

        return {
            "status": "success",
            "prediction": int(prediction[0]),
            "repurchase_probability": probability,
            "risk_segment": calculate_risk_segment(probability)
        }
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error interno del modelo: {str(e)}"
        )
