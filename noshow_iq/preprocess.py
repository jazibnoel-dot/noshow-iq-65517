# noshow_iq/preprocess.py
import pandas as pd
import numpy as np
 
RENAME_MAP = {
    'No-show': 'no_show',
    'Hipertension': 'hypertension',
    'Handcap': 'handicap',
    'SMS_received': 'sms_received',
    'Scholarship': 'scholarship',
    'Diabetes': 'diabetes',
    'Alcoholism': 'alcoholism',
    'Gender': 'gender',
    'Age': 'age',
    'ScheduledDay': 'scheduled_day',
    'AppointmentDay': 'appointment_day',
    'Neighbourhood': 'neighbourhood',
}

NORMALIZE_MAP = {key.lower(): value for key, value in RENAME_MAP.items()}
 
FEATURES = [
    'age', 'sms_received', 'scholarship', 'hypertension', 'diabetes',
    'alcoholism', 'handicap', 'gender_F', 'gender_M',
    'days_in_advance', 'is_weekend_appt'
]

FEATURE_COLS = [
    'age', 'gender', 'scholarship', 'hypertension', 'diabetes',
    'alcoholism', 'handicap', 'sms_received', 'days_until_appointment',
]

DATA_PATH = r"C:\Users\hp\Desktop\project\noshow-iq-65517\data\KaggleV2-May-2016.csv"


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns=RENAME_MAP).copy()


def fix_invalid_ages(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.loc[df['age'] < 0, 'age'] = 30
    df.loc[df['age'] > 115, 'age'] = 30
    return df


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['no_show'] = (df['no_show'].str.strip().str.lower() == 'yes').astype(int)
    return df


def encode_gender(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['gender'] = df['gender'].map({'F': 0, 'M': 1})
    return df


def normalize_record(record: dict) -> dict:
    normalized = {}
    for key, value in record.items():
        normalized_key = NORMALIZE_MAP.get(key.strip().lower(), key.strip().lower())
        normalized[normalized_key] = value
    return normalized


def preprocess_single(record: dict) -> pd.DataFrame:
    df = pd.DataFrame([normalize_record(record)])
    df = fix_invalid_ages(df)
    df = encode_gender(df)
    df['days_until_appointment'] = df['days_until_appointment'].clip(lower=0)
    return df[FEATURE_COLS]


def load_raw(path: str) -> pd.DataFrame:
    """Read the Kaggle CSV exactly as-is."""
    return pd.read_csv(path)
 
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix names, drop bad ages, parse dates, target as 0/1."""
    df = df.rename(columns=RENAME_MAP).copy()
    # Bad ages
    df = df[df['age'] >= 0]
    df = df[df['age'] <= 110]   # 110 is generous; anything above is data error
    # Dates
    df['scheduled_day'] = pd.to_datetime(df['scheduled_day']).dt.date
    df['appointment_day'] = pd.to_datetime(df['appointment_day']).dt.date
    # Target 'Yes' = patient did NOT show -> positive class = 1
    df['no_show'] = (df['no_show'].str.strip().str.lower() == 'yes').astype(int)
    return df
 
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add days_in_advance + is_weekend_appt + one-hot gender."""
    df = df.copy()
    # FEATURE 1 (mandatory): days between booking and appointment
    df['days_in_advance'] = (
        pd.to_datetime(df['appointment_day']) - pd.to_datetime(df['scheduled_day'])
    ).dt.days
    df.loc[df['days_in_advance'] < 0, 'days_in_advance'] = 0
 
    # FEATURE 2: weekend appointment flag (Sat=5, Sun=6)
    df['is_weekend_appt'] = (
        pd.to_datetime(df['appointment_day']).dt.weekday >= 5
    ).astype(int)

    df['days_until_appointment'] = (
        pd.to_datetime(df['appointment_day']) - pd.to_datetime(df['scheduled_day'])
    ).dt.days
    df.loc[df['days_until_appointment'] < 0, 'days_until_appointment'] = 0
 
    # One-hot gender
    df = pd.get_dummies(df, columns=['gender'], prefix='gender').astype({'gender_F': int, 'gender_M': int})
    return df
 
def build_dataset(path: str = DATA_PATH):
    df = load_raw(path)
    df = clean(df)
    df = engineer_features(df)
    X = df[FEATURES]
    y = df['no_show']
    return X, y
