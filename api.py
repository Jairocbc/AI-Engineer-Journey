from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
import pandas as pd
import time
from src.inference import CustomerPredictor
from src.logger import get_logger

# Inicializamos nuestro logger profesional
logger = get_logger("retail_api")

app = FastAPI(
    title="Customer Repurchase API",
    description="API de MLOps para predecir la recompra de clientes.",
    version="1.0.0"
)

try:
    predictor = CustomerPredictor()
    logger.info("Modelo cargado exitosamente en la memoria.")
except Exception as e:
    predictor = None
    logger.error(f"Fallo al cargar el artefacto del modelo: {e}")

class CustomerFeaturesSchema(BaseModel):
    Recency: float = Field(..., description="Días desde la última compra")
    Frequency: float = Field(..., description="Número total de transacciones históricas")
    Monetary: float = Field(..., description="Ingreso neto generado")
    HasMultipleOrders: int = Field(..., description="Bandera binaria si tiene más de una orden")
    UniqueProducts: float = Field(..., description="Cantidad de productos únicos")
    ReturnRate: float = Field(..., description="Tasa de devolución del cliente")
    CustomerLifetime: float = Field(..., description="Días entre primera y última compra")
    AvgDaysBetweenOrders: float = Field(..., description="Promedio días entre órdenes")
    RecentOrders30d: float = Field(..., description="Órdenes en los últimos 30 días")
    RecentRevenue30d: float = Field(..., description="Ingresos en los últimos 30 días")
    RecentOrders90d: float = Field(..., description="Órdenes en los últimos 90 días")
    RecentRevenue90d: float = Field(..., description="Ingresos en los últimos 90 días")

# Middleware para rastrear la latencia de cada solicitud HTTP
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    logger.info(f"Path: {request.url.path} | Method: {request.method} | Status: {response.status_code} | Latency: {process_time:.4f}s")
    return response

@app.get("/")
def read_root():
    return {"status": "online", "message": "API de predicción de recompra operando correctamente."}

@app.post("/predict")
def predict_repurchase(data: CustomerFeaturesSchema):
    if predictor is None:
        logger.critical("Intento de predicción con el modelo desconectado.")
        raise HTTPException(status_code=500, detail="El modelo no pudo ser cargado en el servidor.")
    
    try:
        # Corrección del warning de Pydantic aplicada aquí
        input_data = pd.DataFrame([data.model_dump()])
        result_df = predictor.predict(input_data)
        
        probability = float(result_df["RepurchaseProbability"].iloc[0])
        segment = str(result_df["RiskSegment"].iloc[0])
        
        logger.info(f"Inferencia exitosa -> Probabilidad: {probability:.4f}, Segmento: {segment}")
        
        return {
            "status": "success",
            "repurchase_probability": round(probability, 4),
            "risk_segment": segment
        }
        
    except Exception as e:
        logger.error(f"Error de validación/inferencia durante la petición: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
