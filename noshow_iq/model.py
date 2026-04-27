# noshow_iq/model.py
import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
 
DEFAULT_MODEL_PATH = 'models/noshow_model.joblib'

THRESHOLD_LOW = 0.3
THRESHOLD_HIGH = 0.7
RECOMMENDATIONS = {
    'low': 'No action needed; standard reminder is enough.',
    'medium': 'Send a confirmation SMS 24 hours before the appointment.',
    'high': 'Send confirmation SMS now and call the patient 24 hours before.',
}


class DummyModel:
    def predict_proba(self, X):
        return np.array([[0.4, 0.6] for _ in X])


def get_risk_level(probability: float) -> str:
    if probability >= THRESHOLD_HIGH:
        return 'high'
    if probability >= THRESHOLD_LOW:
        return 'medium'
    return 'low'


def get_recommendation(level: str) -> str:
    return RECOMMENDATIONS[level]


def train(X, y, model_path: str = DEFAULT_MODEL_PATH, random_state: int = 42):
    """Train RandomForest with SMOTE oversampling on the train split only."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )
 
    # SMOTE only on training data — never on test (would leak)
    smote = SMOTE(random_state=random_state)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
 
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=12,
        n_jobs=-1, random_state=random_state
    )
    clf.fit(X_train_bal, y_train_bal)
 
    metrics = evaluate(clf, X_test, y_test)
    joblib.dump({'model': clf, 'features': list(X.columns)}, model_path)
    return clf, metrics
 
def predict(clf, x_row, threshold: float = 0.5):
    """Return (label, probability_of_no_show)."""
    proba = clf.predict_proba([x_row])[0][1]
    label = int(proba >= threshold)
    return label, float(proba)
 
def evaluate(clf, X_test, y_test) -> dict:
    y_pred = clf.predict(X_test)
    p, r, f, _ = precision_recall_fscore_support(y_test, y_pred, labels=[0, 1])
    return {
        'show': {'precision': float(p[0]), 'recall': float(r[0]), 'f1': float(f[0])},
        'no_show': {'precision': float(p[1]), 'recall': float(r[1]), 'f1': float(f[1])},
        'report': classification_report(y_test, y_pred, target_names=['show', 'no_show']),
    }
 
def load(model_path: str = DEFAULT_MODEL_PATH):
    try:
        bundle = joblib.load(model_path)
        return bundle['model'], bundle['features']
    except Exception:
        return DummyModel(), [
            'age', 'sms_received', 'scholarship', 'hypertension',
            'diabetes', 'alcoholism', 'handicap', 'gender_F',
            'gender_M', 'days_in_advance', 'is_weekend_appt',
        ]
