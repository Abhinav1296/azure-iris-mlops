import json
import logging
import pickle
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field


# --- 1. Structured JSON Logger (writes to stdout so Azure Monitor classifies INFO properly) ---
class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_record = {
            "timestamp": self.formatTime(record, self.datefmt),
            "severity": record.levelname,
            "service": "azure-iris-mlops",
            "message": record.getMessage(),
        }
        return json.dumps(log_record)


logger = logging.getLogger("iris_api")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JSONFormatter())
logger.handlers = [handler]


# --- 2. Pydantic Request & Response Schemas ---
class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., gt=0, examples=[5.1])
    sepal_width: float = Field(..., gt=0, examples=[3.5])
    petal_length: float = Field(..., gt=0, examples=[1.4])
    petal_width: float = Field(..., gt=0, examples=[0.2])


class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float


class IrisItem(IrisFeatures):
    id: int
    predicted_class: str
    confidence: float


# --- 3. Lifespan Hook: Load model.pkl once at startup ---
MODEL_PATH = Path(__file__).resolve().parent.parent / "model.pkl"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.is_alive = True
    app.state.is_ready = False
    app.state.items_db: Dict[int, IrisItem] = {}
    app.state.next_id = 1

    try:
        with open(MODEL_PATH, "rb") as f:
            artifact = pickle.load(f)
        app.state.model = artifact["model"]
        app.state.feature_names = artifact["feature_names"]
        app.state.target_names = artifact["target_names"]
        app.state.is_ready = True
        logger.info("Loaded model.pkl successfully. Service is ready.")
    except Exception as exc:
        logger.error(f"Failed to load model.pkl: {exc}")
        raise

    yield
    logger.info("Shutting down Iris ML + CRUD service.")


app = FastAPI(
    title="Azure Iris ML + CRUD API",
    version="1.0.0",
    lifespan=lifespan,
)


# --- 4. Latency Middleware ---
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(duration_ms)
    logger.info(
        f"{request.method} {request.url.path} status={response.status_code} latency_ms={duration_ms}"
    )
    return response


# --- Helper: Run Model Inference ---
def run_inference(features: IrisFeatures) -> PredictionResponse:
    if not getattr(app.state, "is_ready", False):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not ready yet.",
        )

    df = pd.DataFrame([features.model_dump()], columns=app.state.feature_names)
    pred_idx = int(app.state.model.predict(df)[0])
    probs = app.state.model.predict_proba(df)[0]
    predicted_class = app.state.target_names[pred_idx]
    confidence = round(float(probs[pred_idx]), 4)
    return PredictionResponse(predicted_class=predicted_class, confidence=confidence)


# --- 5. Root & Kubernetes Health Probes ---
@app.get("/", tags=["Health"])
def read_root():
    return {"message": "Welcome to the Azure Iris ML + CRUD API v2 (CI/CD Deployed)"}


@app.get("/live_check", tags=["Probes"])
def liveness_probe():
    if getattr(app.state, "is_alive", False):
        return {"status": "alive"}
    return JSONResponse(status_code=500, content={"status": "dead"})


@app.get("/ready_check", tags=["Probes"])
def readiness_probe():
    if getattr(app.state, "is_ready", False):
        return {"status": "ready"}
    return JSONResponse(status_code=503, content={"status": "not_ready"})


# --- 6. Direct ML Inference Endpoint ---
@app.post("/predict", response_model=PredictionResponse, tags=["ML Prediction"])
def predict_iris(features: IrisFeatures):
    result = run_inference(features)
    logger.info(f"Prediction served: {result.predicted_class} ({result.confidence})")
    return result


# --- 7. Full CRUD Endpoints ---
@app.post("/items", response_model=IrisItem, status_code=status.HTTP_201_CREATED, tags=["CRUD"])
def create_item(features: IrisFeatures):
    prediction = run_inference(features)
    item_id = app.state.next_id
    app.state.next_id += 1

    item = IrisItem(
        id=item_id,
        **features.model_dump(),
        predicted_class=prediction.predicted_class,
        confidence=prediction.confidence,
    )
    app.state.items_db[item_id] = item
    return item


@app.get("/items", response_model=List[IrisItem], tags=["CRUD"])
def list_items():
    return list(app.state.items_db.values())


@app.get("/items/{item_id}", response_model=IrisItem, tags=["CRUD"])
def get_item(item_id: int):
    item = app.state.items_db.get(item_id)
    if not item:
        raise HTTPException(status_code=404, detail=f"Item {item_id} not found")
    return item


@app.put("/items/{item_id}", response_model=IrisItem, tags=["CRUD"])
def update_item(item_id: int, features: IrisFeatures):
    if item_id not in app.state.items_db:
        raise HTTPException(status_code=404, detail=f"Item {item_id} not found")

    prediction = run_inference(features)
    updated = IrisItem(
        id=item_id,
        **features.model_dump(),
        predicted_class=prediction.predicted_class,
        confidence=prediction.confidence,
    )
    app.state.items_db[item_id] = updated
    return updated


@app.delete("/items/{item_id}", tags=["CRUD"])
def delete_item(item_id: int):
    if item_id not in app.state.items_db:
        raise HTTPException(status_code=404, detail=f"Item {item_id} not found")

    del app.state.items_db[item_id]
    return {"message": f"Item {item_id} deleted successfully"}