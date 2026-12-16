"""Reproducible public flight fare dataset downloader and cleaner for PointPulse.

Downloads a deterministic, seasonally stratified sample from the public US Expedia
flight price dataset (hosted on Hugging Face: matanzig/flight-price-prediction) using
HTTP Range requests so no API keys or full 435 MB download are required.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATASET_URL = (
    "https://huggingface.co/matanzig/flight-price-prediction/resolve/main/sample_test_data.csv"
)
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "flights_clean.csv"

N_CHUNKS = 24
CHUNK_BYTES = 1_000_000  # 1 MB per chunk (~4,500 rows/chunk -> ~100k+ rows total)
TIMEOUT_SECONDS = 30

DURATION_RE = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?")
HOUR_RE = re.compile(r"T(\d{2}):")


def parse_duration_minutes(val: object) -> float:
    """Convert ISO-8601 duration strings like 'PT13H15M' into total minutes."""
    if not isinstance(val, str):
        return np.nan
    match = DURATION_RE.search(val)
    if not match:
        return np.nan
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    total = hours * 60 + minutes
    return float(total) if total > 0 else np.nan


def parse_departure_hour(val: object) -> float:
    """Extract local departure hour (0-23) from the first flight segment timestamp."""
    if not isinstance(val, str):
        return np.nan
    first_seg = val.split("||")[0]
    match = HOUR_RE.search(first_seg)
    return float(int(match.group(1))) if match else np.nan


def fetch_stratified_raw_df(
    url: str = DATASET_URL,
    n_chunks: int = N_CHUNKS,
    chunk_bytes: int = CHUNK_BYTES,
) -> pd.DataFrame:
    """Fetch evenly spaced byte-range chunks across the remote CSV for full-season coverage."""
    head_resp = requests.head(url, allow_redirects=True, timeout=TIMEOUT_SECONDS)
    head_resp.raise_for_status()
    total_size = int(head_resp.headers["Content-Length"])

    # Fetch header line from start of file
    header_resp = requests.get(
        url, headers={"Range": "bytes=0-2048"}, timeout=TIMEOUT_SECONDS
    )
    header_resp.raise_for_status()
    header_line = header_resp.text.splitlines()[0]

    max_start = max(0, total_size - chunk_bytes - 1)
    offsets = np.linspace(0, max_start, num=n_chunks, dtype=np.int64)

    frames: list[pd.DataFrame] = []
    for idx, start in enumerate(offsets):
        end = min(total_size - 1, int(start) + chunk_bytes - 1)
        resp = requests.get(
            url, headers={"Range": f"bytes={start}-{end}"}, timeout=TIMEOUT_SECONDS
        )
        resp.raise_for_status()
        lines = resp.text.splitlines()
        if idx == 0:
            # First chunk starts with header; drop potentially truncated last line
            body_lines = lines[1:-1]
        else:
            # Drop potentially truncated first and last lines
            body_lines = lines[1:-1]

        if not body_lines:
            continue

        csv_buf = io.StringIO("\n".join([header_line, *body_lines]))
        chunk_df = pd.read_csv(csv_buf, low_memory=False)
        frames.append(chunk_df)
        print(f"Fetched chunk {idx + 1}/{n_chunks}: {len(chunk_df):,} rows")

    raw_df = pd.concat(frames, ignore_index=True)
    return raw_df


def clean_flight_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Expedia flight records and engineer PointPulse pricing features."""
    df = raw_df.copy()

    # Drop records missing core target or routing fields
    df = df.dropna(
        subset=[
            "searchDate",
            "flightDate",
            "startingAirport",
            "destinationAirport",
            "totalFare",
            "segmentsAirlineName",
            "segmentsCabinCode",
        ]
    ).copy()

    df["price"] = pd.to_numeric(df["totalFare"], errors="coerce")
    df = df[(df["price"] > 20.0) & (df["price"] <= 3000.0)].copy()

    search_dt = pd.to_datetime(df["searchDate"], errors="coerce")
    flight_dt = pd.to_datetime(df["flightDate"], errors="coerce")
    df = df[search_dt.notna() & flight_dt.notna()].copy()
    search_dt = search_dt.loc[df.index]
    flight_dt = flight_dt.loc[df.index]

    df["days_to_departure"] = (flight_dt - search_dt).dt.days.clip(lower=0)
    df["departure_month"] = flight_dt.dt.month.astype(int)
    df["day_of_week"] = flight_dt.dt.day_of_week.astype(int)

    df["origin"] = df["startingAirport"].astype(str).str.strip().str.upper()
    df["destination"] = df["destinationAirport"].astype(str).str.strip().str.upper()
    df["airline"] = (
        df["segmentsAirlineName"].astype(str).str.split(r"\|\|").str[0].str.strip()
    )
    df["cabin_class"] = (
        df["segmentsCabinCode"]
        .astype(str)
        .str.split(r"\|\|")
        .str[0]
        .str.strip()
        .str.lower()
    )

    df["stops"] = df["segmentsAirlineName"].astype(str).str.count(r"\|\|").astype(int)
    df["is_nonstop"] = (df["stops"] == 0).astype(int)
    df["is_basic_economy"] = (
        df["isBasicEconomy"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    )
    df["is_refundable"] = (
        df["isRefundable"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    )

    df["departure_hour"] = df["segmentsDepartureTimeRaw"].apply(parse_departure_hour)
    df["duration_minutes"] = df["travelDuration"].apply(parse_duration_minutes)
    df["distance_miles"] = pd.to_numeric(df["totalTravelDistance"], errors="coerce")
    df["seats_remaining"] = (
        pd.to_numeric(df["seatsRemaining"], errors="coerce").fillna(5).astype(int)
    )

    # Impute missing numeric values using route-level medians then global median
    for col in ["departure_hour", "duration_minutes", "distance_miles"]:
        route_med = df.groupby(["origin", "destination"])[col].transform("median")
        df[col] = df[col].fillna(route_med).fillna(df[col].median())

    selected_cols = [
        "origin",
        "destination",
        "airline",
        "cabin_class",
        "stops",
        "is_nonstop",
        "is_basic_economy",
        "is_refundable",
        "days_to_departure",
        "departure_month",
        "day_of_week",
        "departure_hour",
        "duration_minutes",
        "distance_miles",
        "seats_remaining",
        "price",
    ]
    cleaned = df[selected_cols].drop_duplicates().reset_index(drop=True)
    return cleaned


def main(output_path: Path = OUTPUT_PATH) -> Path:
    """Download, clean, and save the PointPulse dataset."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading stratified sample from {DATASET_URL} ...")
    raw_df = fetch_stratified_raw_df()
    print(f"Raw sampled rows: {len(raw_df):,}")
    cleaned_df = clean_flight_data(raw_df)
    cleaned_df.to_csv(output_path, index=False)
    print(f"Saved {len(cleaned_df):,} cleaned rows to {output_path}")
    return output_path


if __name__ == "__main__":
    main()
