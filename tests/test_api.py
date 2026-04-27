# tests/test_api.py
from fastapi.testclient import TestClient
from noshow_iq.api import app
 
client = TestClient(app)
 
BASE = {
    'age': 30, 'gender': 'F', 'sms_received': 0, 'scholarship': 0,
    'hypertension': 0, 'diabetes': 0, 'alcoholism': 0, 'handicap': 0,
    'days_in_advance': 5, 'is_weekend_appt': 0
}
 
def test_health_ok():
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json()['status'] == 'ok'
 
def test_predict_returns_required_keys():
    r = client.post('/predict', json=BASE)
    assert r.status_code == 200
    body = r.json()
    for k in ('risk_level', 'probability', 'recommendation'):
        assert k in body
 
def test_predict_probability_range():
    r = client.post('/predict', json=BASE)
    p = r.json()['probability']
    assert 0.0 <= p <= 1.0
 
def test_predict_high_risk_triggers_call_recommendation():
    payload = {**BASE, 'days_in_advance': 90, 'sms_received': 0}
    body = client.post('/predict', json=payload).json()
    if body['risk_level'] == 'HIGH':
        assert 'SMS' in body['recommendation'] or 'call' in body['recommendation'].lower()
 
def test_predict_invalid_age_returns_422():
    r = client.post('/predict', json={**BASE, 'age': -5})
    assert r.status_code == 422
 
def test_predict_invalid_gender_returns_422():
    r = client.post('/predict', json={**BASE, 'gender': 'X'})
    assert r.status_code == 422
 
def test_history_returns_list():
    client.post('/predict', json=BASE)
    r = client.get('/history')
    assert r.status_code == 200
    assert isinstance(r.json()['predictions'], list)
 
def test_stats_keys_present():
    r = client.get('/stats')
    body = r.json()
    for k in ('total_predictions', 'high_risk_count',
              'low_risk_count', 'average_probability'):
        assert k in body
