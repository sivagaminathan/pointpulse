"""FastAPI service for PointPulse: fair-market airfare prediction & CPP optimizer."""

from __future__ import annotations

import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.bin"

LOYALTY_BENCHMARKS_CPP: dict[str, float] = {
    "Chase Ultimate Rewards": 2.00,
    "Amex Membership Rewards": 2.00,
    "Bilt Rewards": 2.05,
    "Capital One Miles": 1.85,
    "Citi ThankYou Points": 1.80,
    "Alaska Mileage Plan": 1.50,
    "American AAdvantage": 1.50,
    "Southwest Rapid Rewards": 1.40,
    "United MileagePlus": 1.35,
    "JetBlue TrueBlue": 1.35,
    "Delta SkyMiles": 1.20,
}

_ARTIFACT: dict[str, Any] = {}


def load_artifact() -> dict[str, Any]:
    """Load the serialized DictVectorizer, XGBRegressor, and route comps."""
    model_path = Path(os.environ.get("POINTPULSE_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. Run `uv run python -m src.train` first."
        )
    with open(model_path, "rb") as f:
        return pickle.load(f)


@asynccontextmanager
async def lifespan(_: FastAPI):
    _ARTIFACT.clear()
    _ARTIFACT.update(load_artifact())
    yield
    _ARTIFACT.clear()


app = FastAPI(
    title="PointPulse API",
    description="Flight Pricing & Loyalty Points Redemption Optimizer",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    origin: str = Field(..., min_length=3, max_length=3, examples=["LAX"])
    destination: str = Field(..., min_length=3, max_length=3, examples=["JFK"])
    airline: str = Field(..., min_length=2, examples=["United"])
    cabin_class: str = Field(default="coach", examples=["coach"])
    stops: int = Field(default=0, ge=0, le=4)
    is_basic_economy: bool = Field(default=False)
    is_refundable: bool = Field(default=False)
    days_to_departure: int = Field(..., ge=0, le=365, examples=[21])
    departure_month: int = Field(..., ge=1, le=12, examples=[7])
    day_of_week: int = Field(default=4, ge=0, le=6)
    departure_hour: float = Field(default=10.0, ge=0.0, le=23.99)
    duration_minutes: float = Field(..., gt=0.0, le=3000.0, examples=[330.0])
    distance_miles: float = Field(..., gt=0.0, le=15000.0, examples=[2475.0])
    seats_remaining: int = Field(default=5, ge=0, le=99)
    cash_price: float | None = Field(default=None, gt=0.0, examples=[320.0])
    points_required: int | None = Field(default=None, gt=0, examples=[18000])
    taxes_fees: float = Field(default=5.60, ge=0.0)
    loyalty_program: str = Field(
        default="Chase Ultimate Rewards", examples=["United MileagePlus"]
    )

    @field_validator("origin", "destination")
    @classmethod
    def normalize_airport(cls, v: str) -> str:
        cleaned = v.strip().upper()
        if not cleaned.isalpha() or len(cleaned) != 3:
            raise ValueError("Airport code must be a 3-letter IATA code (e.g. LAX)")
        return cleaned

    @field_validator("cabin_class")
    @classmethod
    def normalize_cabin(cls, v: str) -> str:
        return v.strip().lower()


class RouteComps(BaseModel):
    median: float
    p25: float
    p75: float
    count: int


class PredictResponse(BaseModel):
    predicted_fare: float
    verdict: str
    price_diff_usd: float | None = None
    price_diff_pct: float | None = None
    cpp: float | None = None
    benchmark_cpp: float | None = None
    points_recommendation: str | None = None
    loyalty_program: str
    route_comps: RouteComps | None = None


def _ensure_artifact() -> dict[str, Any]:
    if not _ARTIFACT:
        _ARTIFACT.update(load_artifact())
    return _ARTIFACT


@app.get("/")
def root() -> dict[str, Any]:
    """Root endpoint listing valid API routes and supported loyalty programs."""
    return {
        "service": "PointPulse API",
        "version": "0.1.0",
        "routes": {
            "docs": "/docs",
            "health": "/health",
            "predict": "POST /predict",
        },
        "loyalty_benchmarks_cpp": LOYALTY_BENCHMARKS_CPP,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    """Health check endpoint."""
    artifact = _ensure_artifact()
    dv = artifact["dv"]
    return {
        "status": "ok",
        "model_loaded": True,
        "feature_count": len(dv.get_feature_names_out()),
        "routes_indexed": len(artifact.get("route_stats", {})),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """Predict fair-market airfare, booking verdict, and CPP points recommendation."""
    artifact = _ensure_artifact()
    dv = artifact["dv"]
    model = artifact["model"]
    route_stats: dict[str, dict[str, float | int]] = artifact.get("route_stats", {})

    record = {
        "origin": req.origin,
        "destination": req.destination,
        "airline": req.airline.strip(),
        "cabin_class": req.cabin_class,
        "stops": req.stops,
        "is_nonstop": int(req.stops == 0),
        "is_basic_economy": int(req.is_basic_economy),
        "is_refundable": int(req.is_refundable),
        "days_to_departure": req.days_to_departure,
        "departure_month": req.departure_month,
        "day_of_week": req.day_of_week,
        "departure_hour": req.departure_hour,
        "duration_minutes": req.duration_minutes,
        "distance_miles": req.distance_miles,
        "seats_remaining": req.seats_remaining,
    }

    try:
        X = dv.transform([record])
        pred_log = float(model.predict(X)[0])
        predicted_fare = round(float(np.expm1(pred_log)), 2)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}") from exc

    price_diff_usd: float | None = None
    price_diff_pct: float | None = None
    if req.cash_price is not None:
        ratio = req.cash_price / max(predicted_fare, 1e-6)
        if ratio <= 0.90:
            verdict = "Book Now"
        elif ratio >= 1.10:
            verdict = "Wait — Overpriced"
        else:
            verdict = "Fair Price"
        price_diff_usd = round(req.cash_price - predicted_fare, 2)
        price_diff_pct = round((ratio - 1.0) * 100.0, 1)
    else:
        verdict = "Estimate Only"

    cpp: float | None = None
    benchmark_cpp: float | None = None
    points_recommendation: str | None = None
    if req.points_required is not None:
        effective_cash = req.cash_price if req.cash_price is not None else predicted_fare
        cpp = round((effective_cash - req.taxes_fees) / req.points_required * 100.0, 2)
        benchmark_cpp = LOYALTY_BENCHMARKS_CPP.get(req.loyalty_program, 1.50)
        points_recommendation = "Redeem Points" if cpp >= benchmark_cpp else "Pay Cash"

    comps_raw = route_stats.get(f"{req.origin}-{req.destination}")
    route_comps = RouteComps(**comps_raw) if comps_raw else None

    return PredictResponse(
        predicted_fare=predicted_fare,
        verdict=verdict,
        price_diff_usd=price_diff_usd,
        price_diff_pct=price_diff_pct,
        cpp=cpp,
        benchmark_cpp=benchmark_cpp,
        points_recommendation=points_recommendation,
        loyalty_program=req.loyalty_program,
        route_comps=route_comps,
    )
