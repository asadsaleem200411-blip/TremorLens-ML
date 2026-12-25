from __future__ import annotations

import logging
import math
import os
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / 'artifacts' / 'random_forest_best_compressed.joblib'

load_dotenv(PROJECT_ROOT / ".env")

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("tremorlens.api")

MODEL_NAME = "Experiment A Random Forest"
MODEL_VERSION = "experiment_A_random_forest_best"

CACHE_TTL = max(0, int(os.getenv("PREDICTION_CACHE_TTL", "300")))
CACHE_MAXSIZE = max(1, int(os.getenv("PREDICTION_CACHE_MAXSIZE", "256")))

cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]


class PredictionCache:
    """Thread-safe in-memory LRU cache with TTL expiration."""

    def __init__(self, maxsize: int, ttl: int):
        self.maxsize = maxsize
        self.ttl = ttl
        self._items: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: str) -> dict[str, Any] | None:
        if self.ttl == 0:
            with self._lock:
                self.misses += 1
            return None

        with self._lock:
            item = self._items.get(key)

            if item is None:
                self.misses += 1
                return None

            expires_at, value = item

            if time.monotonic() >= expires_at:
                del self._items[key]
                self.misses += 1
                return None

            self._items.move_to_end(key)
            self.hits += 1
            return value.copy()

    def set(self, key: str, value: dict[str, Any]) -> None:
        if self.ttl == 0:
            return

        with self._lock:
            self._items[key] = (time.monotonic() + self.ttl, value.copy())
            self._items.move_to_end(key)

            while len(self._items) > self.maxsize:
                self._items.popitem(last=False)
                self.evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def stats(self) -> dict[str, int]:
        with self._lock:
            now = time.monotonic()
            expired = [
                key for key, (expires_at, _) in self._items.items()
                if now >= expires_at
            ]

            for key in expired:
                del self._items[key]

            return {
                "entries": len(self._items),
                "max_entries": self.maxsize,
                "ttl_seconds": self.ttl,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
            }


prediction_cache = PredictionCache(CACHE_MAXSIZE, CACHE_TTL)
model: Any | None = None


class EarthquakeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    latitude: float = Field(ge=-90, le=90, allow_inf_nan=False)
    longitude: float = Field(ge=-180, le=180, allow_inf_nan=False)
    magnitude: float = Field(ge=-2, le=10, allow_inf_nan=False)
    mag_type: str = Field(min_length=1, max_length=20)

    @field_validator("mag_type")
    @classmethod
    def normalize_mag_type(cls, value: str) -> str:
        value = value.strip().lower()
        if not value:
            raise ValueError("mag_type cannot be empty.")
        return value


class PredictionResponse(BaseModel):
    request_id: str
    predicted_depth_km: float
    target: str
    model: str
    model_version: str
    cache_hit: bool
    note: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Trained model file not found: {MODEL_PATH}")

    logger.info("Loading model: %s", MODEL_VERSION)
    model = joblib.load(MODEL_PATH)
    logger.info("Model loaded successfully.")

    yield

    model = None
    prediction_cache.clear()
    logger.info("TremorLens API shut down.")


app = FastAPI(
    title="TremorLens ML API",
    description="Spatially aware earthquake catalogue depth estimation.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Request-ID"],
    expose_headers=["X-Request-ID", "X-Process-Time-Ms"],
)


@app.middleware("http")
async def request_metadata(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    start = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled request error. Request ID: %s", request_id)
        raise

    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"

    logger.info(
        "%s %s status=%s duration_ms=%.2f request_id=%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        request_id,
    )

    return response


@app.get("/health")
@app.get("/api/v1/health")
def health():
    return {
        "status": "healthy",
        "service": "TremorLens ML API",
        "model": MODEL_NAME,
        "model_loaded": model is not None,
    }


@app.get("/ready")
@app.get("/api/v1/ready")
def readiness():
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not ready.")

    return {"status": "ready", "model_version": MODEL_VERSION}


@app.get("/cache/stats")
@app.get("/api/v1/cache/stats")
def cache_stats():
    return prediction_cache.stats()


if os.getenv("ENABLE_CACHE_ADMIN", "false").strip().lower() == "true":
    @app.post("/cache/clear")
    @app.post("/api/v1/cache/clear")
    def clear_cache():
        prediction_cache.clear()
        return {"status": "cleared", "message": "Prediction cache cleared."}




@app.post("/predict", response_model=PredictionResponse)
@app.post("/api/v1/predict", response_model=PredictionResponse)
def predict(data: EarthquakeInput, request: Request):
    if model is None:
        raise HTTPException(status_code=503, detail="Prediction model is not ready.")

    latitude_rad = math.radians(data.latitude)
    longitude_rad = math.radians(data.longitude)

    geo_x = math.cos(latitude_rad) * math.cos(longitude_rad)
    geo_y = math.cos(latitude_rad) * math.sin(longitude_rad)
    geo_z = math.sin(latitude_rad)

    input_data = pd.DataFrame([{
        "geo_x": geo_x,
        "geo_y": geo_y,
        "geo_z": geo_z,
        "magnitude": data.magnitude,
        "mag_type": data.mag_type,
    }])

    cache_key = (
        f"{data.latitude.hex()}|{data.longitude.hex()}|"
        f"{data.magnitude.hex()}|{data.mag_type}"
    )

    cached = prediction_cache.get(cache_key)
    cache_hit = cached is not None

    if cached is None:
        try:
            prediction = float(model.predict(input_data)[0])
        except Exception:
            logger.exception(
                "Model inference failed. Request ID: %s",
                request.state.request_id,
            )
            raise HTTPException(
                status_code=500,
                detail="Prediction could not be completed.",
            )

        if not math.isfinite(prediction):
            raise HTTPException(
                status_code=500,
                detail="The model returned an invalid prediction.",
            )

        cached = {"predicted_depth_km": round(prediction, 3)}
        prediction_cache.set(cache_key, cached)

    return {
        **cached,
        "request_id": request.state.request_id,
        "target": "catalogue-reported earthquake depth",
        "model": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "cache_hit": cache_hit,
        "note": (
            "This is a model estimate, not a verified physical depth "
            "or a replacement for the official catalogue value. "
            "No calibrated uncertainty interval is provided."
        ),
    }
