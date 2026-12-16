"""Standalone requests integration & regression tests for PointPulse FastAPI service."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from collections.abc import Generator

import pytest
import requests

BASE_PAYLOAD = {
    "origin": "LAX",
    "destination": "LGA",
    "airline": "United",
    "cabin_class": "coach",
    "stops": 0,
    "is_basic_economy": False,
    "is_refundable": False,
    "days_to_departure": 21,
    "departure_month": 7,
    "day_of_week": 4,
    "departure_hour": 10.0,
    "duration_minutes": 330.0,
    "distance_miles": 2475.0,
    "seats_remaining": 5,
}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_health(base_url: str, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{base_url}/health", timeout=2)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"Server at {base_url} did not become healthy within {timeout}s")


@pytest.fixture(scope="module")
def api_url() -> Generator[str, None, None]:
    external_url = os.environ.get("POINTPULSE_API_URL")
    if external_url:
        yield external_url.rstrip("/")
        return

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.predict:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_for_health(base_url)
        yield base_url
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_root_endpoint(api_url: str) -> None:
    resp = requests.get(f"{api_url}/", timeout=5)
    assert resp.status_code == 200
    body = resp.json()
    assert body["service"] == "PointPulse API"
    assert "/docs" in body["routes"].values()
    assert "/health" in body["routes"].values()
    assert "POST /predict" in body["routes"].values()


def test_health_endpoint(api_url: str) -> None:
    resp = requests.get(f"{api_url}/health", timeout=5)
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["feature_count"] > 0


def test_predict_valid_and_route_comps(api_url: str) -> None:
    resp = requests.post(f"{api_url}/predict", json=BASE_PAYLOAD, timeout=5)
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_fare"] > 0
    assert body["verdict"] == "Estimate Only"
    assert body["route_comps"] is not None
    assert body["route_comps"]["count"] > 0


def test_verdict_thresholds(api_url: str) -> None:
    est = requests.post(f"{api_url}/predict", json=BASE_PAYLOAD, timeout=5).json()[
        "predicted_fare"
    ]

    book_now = requests.post(
        f"{api_url}/predict",
        json={**BASE_PAYLOAD, "cash_price": round(est * 0.75, 2)},
        timeout=5,
    ).json()
    assert book_now["verdict"] == "Book Now"

    fair_price = requests.post(
        f"{api_url}/predict",
        json={**BASE_PAYLOAD, "cash_price": round(est, 2)},
        timeout=5,
    ).json()
    assert fair_price["verdict"] == "Fair Price"

    overpriced = requests.post(
        f"{api_url}/predict",
        json={**BASE_PAYLOAD, "cash_price": round(est * 1.30, 2)},
        timeout=5,
    ).json()
    assert overpriced["verdict"] == "Wait — Overpriced"


def test_cpp_points_optimizer(api_url: str) -> None:
    # High CPP: ($405.60 - $5.60) / 15,000 * 100 = 2.67 CPP >= 1.35 (United) -> Redeem Points
    redeem = requests.post(
        f"{api_url}/predict",
        json={
            **BASE_PAYLOAD,
            "cash_price": 405.60,
            "points_required": 15000,
            "taxes_fees": 5.60,
            "loyalty_program": "United MileagePlus",
        },
        timeout=5,
    ).json()
    assert redeem["cpp"] == pytest.approx(2.67, abs=0.01)
    assert redeem["points_recommendation"] == "Redeem Points"

    # Low CPP: ($155.60 - $5.60) / 25,000 * 100 = 0.60 CPP < 2.00 (Chase UR) -> Pay Cash
    cash = requests.post(
        f"{api_url}/predict",
        json={
            **BASE_PAYLOAD,
            "cash_price": 155.60,
            "points_required": 25000,
            "taxes_fees": 5.60,
            "loyalty_program": "Chase Ultimate Rewards",
        },
        timeout=5,
    ).json()
    assert cash["cpp"] == pytest.approx(0.60, abs=0.01)
    assert cash["points_recommendation"] == "Pay Cash"


def test_validation_errors_422(api_url: str) -> None:
    bad_month = {**BASE_PAYLOAD, "departure_month": 13}
    assert requests.post(f"{api_url}/predict", json=bad_month, timeout=5).status_code == 422

    bad_days = {**BASE_PAYLOAD, "days_to_departure": -5}
    assert requests.post(f"{api_url}/predict", json=bad_days, timeout=5).status_code == 422

    bad_airport = {**BASE_PAYLOAD, "origin": "123"}
    assert requests.post(f"{api_url}/predict", json=bad_airport, timeout=5).status_code == 422

    bad_price = {**BASE_PAYLOAD, "cash_price": -10.0}
    assert requests.post(f"{api_url}/predict", json=bad_price, timeout=5).status_code == 422


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
