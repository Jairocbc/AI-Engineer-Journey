import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Priorizar el archivo funcional best_model.joblib
DEFAULT_PATH = "best_model.joblib"
FALLBACK_PATH = "models/best_benchmark_random_forest.pkl"
MODEL_PATH = os.getenv("MODEL_PATH", DEFAULT_PATH if os.path.exists(DEFAULT_PATH) else FALLBACK_PATH)

app = FastAPI(
    title="Customer Repurchase Prediction API",
    description="API para predecir la probabilidad de recompra de clientes",
    version="1.0.0"
)

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model = None

class CustomerInput(BaseModel):
    Recency: float = Field(..., description="Días desde la última compra")
    Frequency: float = Field(..., description="Número total de compras")
    Monetary: float = Field(..., description="Monto total gastado")
    HasMultipleOrders: int = Field(..., description="Si tiene múltiples órdenes (1 o 0)")
    UniqueProducts: float = Field(..., description="Cantidad de productos únicos")
    ReturnRate: float = Field(..., description="Tasa de devolución")
    CustomerLifetime: float = Field(..., description="Días de vida del cliente")
    AvgDaysBetweenOrders: float = Field(..., description="Promedio de días entre órdenes")
    RecentOrders30d: float = Field(..., description="Órdenes en los últimos 30 días")
    RecentRevenue30d: float = Field(..., description="Ingresos en los últimos 30 días")
    RecentOrders90d: float = Field(..., description="Órdenes en los últimos 90 días")
    RecentRevenue90d: float = Field(..., description="Ingresos en los últimos 90 días")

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
            status_code=500, 
            detail="El modelo no está cargado correctamente en el servidor."
        )
    
    try:
        payload = input_data.model_dump() if hasattr(input_data, "model_dump") else input_data.dict()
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
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Error interno del modelo: {str(e)}"
        )
