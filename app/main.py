
from pathlib import Path
import json
import logging
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mp011.predict import predict_records

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

# Application setup
app = FastAPI(
    title="MP011 Metro Crowd Prediction API",
    description="Predicts hourly metro station entries",
    version="1.0"
)

# JSON logging to stdout
logger = logging.getLogger("mp011")
logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)

# Model location
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "model.joblib"
)


# Request schema
class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    hour: int
    nearby_offices: int
    temp_c: float
    rain_mm: float = Field(..., le=150)
    feeder_buses: int = Field(..., ge=0)
    ticket_price_rs: int
    day_type: str
    line: str


# Load the trained model
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model is not available")

    return joblib.load(MODEL_PATH)


# Health endpoint
@app.get("/health")
def health():
    return {"status": "ok"}


# Prediction endpoint
@app.post("/predict")
def predict(request: PredictionRequest):

    try:
        model = load_model()

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Trained model is not available yet"
        )

    

    try:
        prediction = predict_records(
    model=model,
    records=request.model_dump()
)[0]

    except Exception:
        logger.exception(
            json.dumps({"event": "prediction_failed"})
        )
        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )

    prediction = float(prediction)

    logger.info(json.dumps({
        "event": "prediction_created",
        "prediction": prediction
    }))

    return {"prediction": prediction}
