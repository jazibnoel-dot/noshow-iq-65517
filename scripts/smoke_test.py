"""
scripts/smoke_test.py — Quick end-to-end smoke test against a running API.

Usage
-----
    # Against local server
    python scripts/smoke_test.py

    # Against deployed URL
    python scripts/smoke_test.py --url https://your-app.onrender.com
"""

import argparse
import sys

try:
    import httpx
except ImportError:
    print("httpx not installed. Run: pip install httpx")
    sys.exit(1)

SAMPLE_PAYLOAD = {
    "age": 45,
    "gender": "F",
    "scholarship": 0,
    "hipertension": 1,
    "diabetes": 0,
    "alcoholism": 0,
    "handcap": 0,
    "sms_received": 1,
    "days_until_appointment": 7,
}


def run(base_url: str):
    print(f"[smoke] Target: {base_url}\n")
    ok = True

    # 1. Root
    r = httpx.get(f"{base_url}/")
    status = "✅" if r.status_code == 200 else "❌"
    print(f"{status}  GET /           → {r.status_code}")
    if r.status_code != 200:
        ok = False

    # 2. Health
    r = httpx.get(f"{base_url}/health")
    status = "✅" if r.status_code == 200 else "❌"
    print(f"{status}  GET /health     → {r.status_code}  {r.json()}")
    if r.status_code != 200:
        ok = False

    # 3. Predict
    r = httpx.post(f"{base_url}/predict", json=SAMPLE_PAYLOAD)
    status = "✅" if r.status_code in (200, 503) else "❌"
    print(f"{status}  POST /predict   → {r.status_code}  {r.json()}")
    if r.status_code not in (200, 503):
        ok = False

    # 4. History
    r = httpx.get(f"{base_url}/history")
    status = "✅" if r.status_code in (200, 503) else "❌"
    print(f"{status}  GET /history    → {r.status_code}")
    if r.status_code not in (200, 503):
        ok = False

    print("\n[smoke] " + ("All checks passed ✅" if ok else "Some checks FAILED ❌"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()
    run(args.url.rstrip("/"))
