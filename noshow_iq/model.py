"""
model.py — Model training and inference for NoShowIQ.

Algorithm: Random Forest with class_weight='balanced'.

Why balanced?  The dataset is 80 % show / 20 % no-show.  A naive model
always predicting 'show' achieves 80 % accuracy but is completely useless.
class_weight='balanced' forces the classifier to penalise missed no-shows
proportionally more, trading raw accuracy for useful recall on the minority
class.
"""

import os
import joblib
import numpy as np  # noqa: F401  (kept for downstream consumers)
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from noshow_iq.preprocess import preprocess, preprocess_single, FEATURE_COLS

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(__file__)
DEFAULT_MODEL_PATH = os.path.join(_HERE, "..", "models", "noshow_model.joblib")

# ---------------------------------------------------------------------------
# Risk thresholds
# ---------------------------------------------------------------------------
THRESHOLD_LOW = 0.25
THRESHOLD_HIGH = 0.50


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(data_path: str, model_save_path: str = DEFAULT_MODEL_PATH) -> dict:
    """
    Train and persist the Random Forest model.

    Parameters
    ----------
    data_path : str       — Path to raw Kaggle CSV.
    model_save_path : str — Where to save the .joblib artefact.

    Returns
    -------
    dict  — sklearn classification_report as a dict.
    """
    print("[model] Preprocessing data …")
    df = preprocess(data_path)

    X = df[FEATURE_COLS]
    y = df["no_show"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",   # handles 80/20 imbalance
        random_state=42,
        n_jobs=-1,
    )

    print("[model] Training …")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    print(classification_report(y_test, y_pred))

    os.makedirs(os.path.dirname(os.path.abspath(model_save_path)), exist_ok=True)
    joblib.dump(clf, model_save_path)
    print(f"[model] Saved → {model_save_path}")

    return report


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def load_model(model_path: str = DEFAULT_MODEL_PATH):
    """Load the trained model from disk. Raises FileNotFoundError if missing."""
    path = os.path.abspath(model_path)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at {path}. "
            "Run `python scripts/train.py` to train first."
        )
    return joblib.load(path)


def get_risk_level(probability: float) -> str:
    """Map a no-show probability to a human-readable risk tier."""
    if probability < THRESHOLD_LOW:
        return "low"
    elif probability < THRESHOLD_HIGH:
        return "medium"
    else:
        return "high"


def get_recommendation(risk_level: str) -> str:
    """Return an actionable clinic recommendation for the given risk tier."""
    return {
        "low": "Standard reminder 1 day before is sufficient.",
        "medium": (
            "Send an additional SMS 3 days before. "
            "Consider calling if no confirmation is received."
        ),
        "high": (
            "Call the patient directly. "
            "Consider overbooking this slot as a precaution."
        ),
    }[risk_level]


def predict(record: dict, model=None) -> dict:
    """
    Predict no-show risk for a single appointment record.

    Parameters
    ----------
    record : dict           — AppointmentInput fields (raw, before encoding).
    model  : sklearn model  — Pre-loaded model; loaded from disk if None.

    Returns
    -------
    dict  — {risk_level, no_show_probability, recommendation}
    """
    if model is None:
        model = load_model()

    features = preprocess_single(record)
    proba = float(model.predict_proba(features)[0][1])  # P(no-show)
    risk = get_risk_level(proba)

    return {
        "risk_level": risk,
        "no_show_probability": round(proba, 4),
        "recommendation": get_recommendation(risk),
    }
