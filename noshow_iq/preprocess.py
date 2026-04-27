"""
preprocess.py — Data cleaning and feature engineering for NoShowIQ.

The raw Kaggle dataset has several issues this module handles:
  - Misspelled column names  (e.g. 'Hipertension', 'Handcap', 'No-show')
  - Invalid ages             (negative values, ages > 115)
  - Target column with hyphen that breaks Python attribute access
  - Date columns stored as strings
"""

import pandas as pd

# ---------------------------------------------------------------------------
# Column rename map — raw Kaggle names → clean snake_case
# ---------------------------------------------------------------------------
COLUMN_RENAME_MAP = {
    "PatientId": "patient_id",
    "AppointmentID": "appointment_id",
    "Gender": "gender",
    "ScheduledDay": "scheduled_day",
    "AppointmentDay": "appointment_day",
    "Age": "age",
    "Neighbourhood": "neighbourhood",
    "Scholarship": "scholarship",
    "Hipertension": "hipertension",   # original misspelling kept intentionally
    "Diabetes": "diabetes",
    "Alcoholism": "alcoholism",
    "Handcap": "handcap",             # original misspelling kept intentionally
    "SMS_received": "sms_received",
    "No-show": "no_show",             # hyphen → underscore (fixes AttributeError)
}

FEATURE_COLS = [
    "age",
    "gender",
    "scholarship",
    "hipertension",
    "diabetes",
    "alcoholism",
    "handcap",
    "sms_received",
    "days_until_appointment",
]


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

def load_raw(filepath: str) -> pd.DataFrame:
    """Load the raw CSV from disk."""
    return pd.read_csv(filepath)


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to clean snake_case, fixing original typos."""
    return df.rename(columns=COLUMN_RENAME_MAP)


def fix_invalid_ages(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace out-of-range ages with the median of valid ages.

    Valid range: 0 – 115  (115 is the verified human maximum lifespan)
    """
    valid_mask = (df["age"] >= 0) & (df["age"] <= 115)
    median_age = int(df.loc[valid_mask, "age"].median())

    invalid_mask = ~valid_mask
    n_bad = int(invalid_mask.sum())
    if n_bad:
        print(f"[preprocess] Replaced {n_bad} invalid age(s) with median ({median_age})")

    df = df.copy()
    df.loc[invalid_mask, "age"] = median_age
    df["age"] = df["age"].astype(int)
    return df


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode the target column.

    Raw:   'No'  → patient showed up  → 0
           'Yes' → patient no-showed  → 1
    """
    df = df.copy()
    df["no_show"] = (df["no_show"] == "Yes").astype(int)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive days_until_appointment from the two date columns.

    Clipped to [0, 365] to remove data-entry errors (e.g. negative gaps).
    """
    df = df.copy()
    df["scheduled_day"] = pd.to_datetime(df["scheduled_day"], utc=True)
    df["appointment_day"] = pd.to_datetime(df["appointment_day"], utc=True)

    df["days_until_appointment"] = (
        (df["appointment_day"] - df["scheduled_day"]).dt.days.clip(lower=0, upper=365)
    )
    return df


def encode_gender(df: pd.DataFrame) -> pd.DataFrame:
    """Encode gender as binary: F → 0, M → 1."""
    df = df.copy()
    df["gender"] = (df["gender"] == "M").astype(int)
    return df


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns not used for modelling."""
    drop_cols = [
        "patient_id", "appointment_id",
        "scheduled_day", "appointment_day",
        "neighbourhood",
    ]
    return df.drop(columns=[c for c in drop_cols if c in df.columns])


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def preprocess(filepath: str) -> pd.DataFrame:
    """
    Full preprocessing pipeline for training.

    Parameters
    ----------
    filepath : str  — Path to the raw Kaggle CSV.

    Returns
    -------
    pd.DataFrame    — Cleaned dataframe with target column 'no_show'.
    """
    df = load_raw(filepath)
    df = rename_columns(df)
    df = fix_invalid_ages(df)
    df = encode_target(df)
    df = engineer_features(df)
    df = encode_gender(df)
    df = select_features(df)
    return df


def preprocess_single(record: dict) -> pd.DataFrame:
    """
    Preprocess one API request payload for inference.

    Parameters
    ----------
    record : dict  — Raw fields from AppointmentInput.

    Returns
    -------
    pd.DataFrame   — Single-row dataframe with FEATURE_COLS columns.
    """
    df = pd.DataFrame([record])

    # Safe-guard age (Pydantic already validates, but belt-and-braces)
    if df["age"].iloc[0] < 0 or df["age"].iloc[0] > 115:
        df["age"] = 30  # safe default

    df["gender"] = (df["gender"] == "M").astype(int)

    return df[FEATURE_COLS]
