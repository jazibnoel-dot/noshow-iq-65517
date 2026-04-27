# noshow_iq/api.py
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException
from .schemas import AppointmentIn, PredictionOut
from .model import load
from .db import save_prediction, last_predictions, stats_pipeline
 
app = FastAPI(title='NoShowIQ', version='1.0.0')
 
MODEL, FEATURES = load()
 
HIGH_RISK_THRESHOLD = 0.5
 
def to_feature_row(payload: AppointmentIn):
    g_f = 1 if payload.gender == 'F' else 0
    g_m = 1 - g_f
    return [
        payload.age, payload.sms_received, payload.scholarship,
        payload.hypertension, payload.diabetes, payload.alcoholism,
        payload.handicap, g_f, g_m,
        payload.days_in_advance, payload.is_weekend_appt,
    ]
 
def make_recommendation(risk: str, prob: float, sms: int) -> str:
    if risk == 'HIGH':
        if sms == 0:
            return 'Send confirmation SMS now and call 24h before.'
        return 'Call patient 24 hours before to confirm; consider double-booking the slot.'
    return 'No action needed; standard reminder is enough.'
 
@app.get('/health')
def health():
    return {'status': 'ok', 'model_loaded': MODEL is not None}
 
@app.post('/predict', response_model=PredictionOut)
async def predict_endpoint(payload: AppointmentIn):
    try:
        row = to_feature_row(payload)
        proba = float(MODEL.predict_proba([row])[0][1])
        risk = 'HIGH' if proba >= HIGH_RISK_THRESHOLD else 'LOW'
        recommendation = make_recommendation(risk, proba, payload.sms_received)
        await save_prediction(
            payload.model_dump(),
            {
                'features': dict(zip(FEATURES, row)),
                'risk_level': risk,
                'probability': proba,
                'recommendation': recommendation,
            },
        )
        return PredictionOut(risk_level=risk, probability=round(proba, 4),
                             recommendation=recommendation)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/history')
async def history():
    return {'predictions': await last_predictions(20)}
 
@app.get('/stats')
def stats():
    return stats_pipeline()

