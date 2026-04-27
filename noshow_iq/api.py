"""
api.py — FastAPI application for NoShowIQ.

Routes
------
GET  /          health check
GET  /health    detailed health (model + DB status)
POST /predict   predict no-show risk for one appointment
GET  /history   fetch recent predictions from MongoDB
"""

from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException

from noshow_iq import __version__
from noshow_iq.schemas import (
    AppointmentInput,
    PredictionOutput,
    HealthResponse,
    HistoryResponse,
)
from noshow_iq.model import predict, load_model
from noshow_iq import db as database

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="NoShowIQ",
    description=(
        "Predict whether a patient will skip their medical appointment. "
        "Returns a risk level (low / medium / high) and an actionable recommendation."
    ),
    version=__version__,
)

_model = None


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup():
    global _model

    # 1. Load trained model
    try:
        _model = load_model()
        print("[startup] Model loaded.")
    except FileNotFoundError:
        print("[startup] WARNING: model not found — /predict will return 503.")

    # 2. Connect to MongoDB
    database.connect()


@app.on_event("shutdown")
async def shutdown():
    database.disconnect()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", tags=["health"])
async def root():
    return {"service": "NoShowIQ", "version": __version__, "status": "ok"}


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health():
    db_ok = await database.ping_db()
    return HealthResponse(
        status="ok" if (_model is not None and db_ok) else "degraded",
        model_loaded=_model is not None,
        db_connected=db_ok,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.post("/predict", response_model=PredictionOutput, tags=["prediction"])
async def predict_no_show(appointment: AppointmentInput):
    """Predict no-show risk for a single appointment record."""
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run scripts/train.py first.",
        )

    result = predict(appointment.model_dump(), model=_model)

    # Fire-and-forget persistence (errors are logged, not raised)
    await database.save_prediction(
        input_data=appointment.model_dump(),
        output_data=result,
    )

    return PredictionOutput(**result)


@app.get("/history", response_model=HistoryResponse, tags=["history"])
async def history(limit: int = 20):
    """Return the *limit* most recent predictions from MongoDB."""
    records = await database.get_recent_predictions(limit=limit)
    return HistoryResponse(count=len(records), predictions=records)
