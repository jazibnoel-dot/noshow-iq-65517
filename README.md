# NoShowIQ — Patient No-Show Risk Prediction API
 
![CI](https://github.com/jazib-noel/noshow-iq-65517/actions/workflows/ci-cd.yml/badge.svg)
[![PyPI](https://img.shields.io/badge/TestPyPI-noshow--iq-blue)](https://test.pypi.org/project/noshow-iq/)
 
**Live API:** https://jazib-noel-noshow-iq-65517.hf.space
 
## What it does
Given one appointment record, NoShowIQ returns:
- `risk_level`: LOW or HIGH
- `probability`: float between 0 and 1
- `recommendation`: a short action for clinic staff
 
## Quickstart
```bash
git clone https://github.com/jazib-noel/noshow-iq-65517.git
cd noshow-iq-65517
pip install -r requirements.txt
uvicorn noshow_iq.api:app --reload
```
 
## Try the live API
```bash
curl -X POST https://jazib-noel-noshow-iq-65517.hf.space/predict \
  -H 'Content-Type: application/json' \
  -d '{"age": 35, "sms_received": 0, "days_in_advance": 14, "scholarship": 0,
       "hypertension": 0, "diabetes": 0, "alcoholism": 0, "handicap": 0,
       "gender": "F"}'
```
 
## Endpoints
| Method | Path       | Purpose                          |
|--------|------------|----------------------------------|
| GET    | /health    | Liveness probe                   |
| POST   | /predict   | Single appointment prediction    |
| GET    | /history   | Last 20 predictions from MongoDB |
| GET    | /stats     | Aggregated stats (Mongo pipeline)|
 
## Author
Jazib Noel — Reg. 65517 — Riphah International University
