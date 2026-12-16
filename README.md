# PointPulse — Flight Pricing & Loyalty Points Redemption Optimizer

**PointPulse** is an end-to-end machine learning web service (DataTalks.Club Machine Learning Zoomcamp Capstone 2) that answers two high-value travel questions:

1. **Book Now vs. Wait:** Predicts fair-market cash airfare (`predicted_fare`) from route, carrier, cabin class, stops, booking lead time, seasonality, and flight duration/distance, and compares it to a quoted `cash_price` (`Book Now` / `Fair Price` / `Wait — Overpriced`).
2. **Cash vs. Points Optimizer:** Computes **Cents-Per-Point (CPP)** = `(cash_price - taxes_fees) / points_required * 100`, benchmarks it against major loyalty program valuations (Chase UR, Amex MR, Bilt, Capital One, United, Delta, AA, etc.), and recommends **`Redeem Points`** vs. **`Pay Cash`**.

---

## Dataset & Exploratory Data Analysis

- **Source:** Public US Expedia flight fare dataset (`matanzig/flight-price-prediction` on Hugging Face, no API keys required), downloaded deterministically via HTTP byte-range sampling across all available months (April–November) in [`src/download_data.py`](src/download_data.py).
- **Size:** **125,700** cleaned flight itineraries across **16** columns (`origin`, `destination`, `airline`, `cabin_class`, `stops`, `is_nonstop`, `is_basic_economy`, `is_refundable`, `days_to_departure`, `departure_month`, `day_of_week`, `departure_hour`, `duration_minutes`, `distance_miles`, `seats_remaining`, `price`).
- **EDA ([`notebooks/notebook.ipynb`](notebooks/notebook.ipynb)):** Includes missing value audits, raw `price` & `log1p(price)` distributions, airline/route/stops boxplots, booking lead-time curves, numeric correlation heatmap, **Mutual Information** feature ranking, and **XGBoost** gain-based feature importance.

---

## Model Selection & Evaluation (60 / 20 / 20 Split)

All models were trained on `log1p(price)` using `DictVectorizer` encoding (75,420 train / 25,140 validation / 25,140 test) with explicit hyperparameter tuning, and evaluated in dollar space (`expm1`):

| Model | Tuned Hyperparameters | Val RMSE | Val MAE | Val MdAPE | Val PPE20 |
|---|---|---:|---:|---:|---:|
| **XGBoost Regressor (Winner)** | `max_depth=10`, `learning_rate=0.1`, `n_estimators=500`, `subsample=0.85`, `colsample_bytree=0.85` | **\$97.72** | **\$59.73** | **14.25%** | **64.36%** |
| Random Forest Regressor | `max_depth=18`, `min_samples_leaf=2`, `n_estimators=80` | \$110.86 | \$67.43 | 16.32% | 58.37% |
| Ridge Regression | `alpha=0.1` (+ `StandardScaler`) | \$136.34 | \$91.17 | 23.66% | 42.88% |

**Held-Out Test Set (20%) — Winning XGBoost retrained on 80% full train (`src/train.py`):**
- **RMSE:** `\$96.25`
- **MAE:** `\$58.37`
- **MdAPE:** `13.76%`
- **PPE20** *(predictions within 20% of actual fare)*: `65.51%`

---

## Project Structure

```text
pointpulse/
├── data/
│   └── .gitkeep               # Cleaned CSV saved here by src/download_data.py
├── models/
│   └── model.bin              # Serialized DictVectorizer + XGBRegressor + route comps
├── notebooks/
│   └── notebook.ipynb         # Executed EDA, Mutual Information & multi-model tuning
├── src/
│   ├── download_data.py       # Reproducible public dataset downloader & cleaner
│   ├── train.py               # Trains winning XGBoost and exports models/model.bin
│   └── predict.py             # FastAPI service (GET /, GET /health, POST /predict)
├── tests/
│   └── test_api.py            # Standalone requests integration & regression tests
├── Dockerfile                 # python:3.11-slim + uv sync --frozen --no-dev
├── pyproject.toml
└── uv.lock
```

---

## Reproducible Local Setup (`uv`)

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```powershell
# 1. Install dependencies from uv.lock
uv sync

# 2. (Optional) Re-download and clean the dataset -> data/flights_clean.csv
uv run python src/download_data.py

# 3. (Optional) Retrain the model -> models/model.bin
uv run python -m src.train

# 4. Run the FastAPI service locally
uv run uvicorn src.predict:app --reload --port 8000

# 5. Run integration & regression tests
uv run pytest tests/test_api.py -v
```

---

## Docker Build & Run

```powershell
# Build the container image
docker build -t pointpulse:latest .

# Run on port 8000
docker run --rm -p 8000:8000 pointpulse:latest
```

Verify the running container:
```powershell
curl http://localhost:8000/health
```

---

## API Usage

- `GET /` — Lists valid routes (`/docs`, `/health`, `POST /predict`) and loyalty CPP benchmarks.
- `GET /health` — Returns model readiness, feature count, and indexed route count.
- `GET /docs` — Interactive Swagger UI.
- `POST /predict` — Predicts fair-market airfare, booking verdict, CPP, and points recommendation.

### Example Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "origin": "LAX",
    "destination": "LGA",
    "airline": "United",
    "cabin_class": "coach",
    "stops": 0,
    "days_to_departure": 21,
    "departure_month": 7,
    "day_of_week": 4,
    "departure_hour": 10.0,
    "duration_minutes": 330.0,
    "distance_miles": 2475.0,
    "cash_price": 405.60,
    "points_required": 15000,
    "taxes_fees": 5.60,
    "loyalty_program": "United MileagePlus"
  }'
```

### Example Response

```json
{
  "predicted_fare": 374.12,
  "verdict": "Fair Price",
  "price_diff_usd": 31.48,
  "price_diff_pct": 8.4,
  "cpp": 2.67,
  "benchmark_cpp": 1.35,
  "points_recommendation": "Redeem Points",
  "loyalty_program": "United MileagePlus",
  "route_comps": {
    "median": 334.6,
    "p25": 246.6,
    "p75": 438.6,
    "count": 1043
  }
}
```
