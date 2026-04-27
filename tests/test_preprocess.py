"""tests/test_preprocess.py — Unit tests for the preprocessing pipeline."""

import pandas as pd
import pytest

from noshow_iq.preprocess import (
    rename_columns,
    fix_invalid_ages,
    encode_target,
    engineer_features,
    encode_gender,
    preprocess_single,
    FEATURE_COLS,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def raw_df():
    """Minimal DataFrame that mimics the raw Kaggle CSV."""
    return pd.DataFrame({
        "PatientId": [1, 2, 3],
        "AppointmentID": [100, 101, 102],
        "Gender": ["F", "M", "F"],
        "ScheduledDay": [
            "2016-04-29T18:38:08Z",
            "2016-04-29T16:08:27Z",
            "2016-04-29T16:19:04Z",
        ],
        "AppointmentDay": [
            "2016-04-29T00:00:00Z",
            "2016-05-03T00:00:00Z",
            "2016-05-04T00:00:00Z",
        ],
        "Age": [62, -1, 200],        # -1 and 200 are invalid
        "Neighbourhood": ["JARDIM DA PENHA", "JARDIM DA PENHA", "MARIA ORTIZ"],
        "Scholarship": [0, 0, 0],
        "Hipertension": [1, 0, 0],
        "Diabetes": [0, 0, 0],
        "Alcoholism": [0, 0, 0],
        "Handcap": [0, 0, 0],
        "SMS_received": [0, 0, 0],
        "No-show": ["No", "Yes", "No"],
    })


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_rename_columns_removes_hyphen(raw_df):
    df = rename_columns(raw_df)
    assert "no_show" in df.columns, "'No-show' must become 'no_show'"
    assert "No-show" not in df.columns


def test_rename_columns_all_lowercase(raw_df):
    df = rename_columns(raw_df)
    assert "age" in df.columns
    assert "sms_received" in df.columns


def test_fix_invalid_ages_no_negatives(raw_df):
    df = rename_columns(raw_df)
    df = fix_invalid_ages(df)
    assert (df["age"] >= 0).all()


def test_fix_invalid_ages_no_over_115(raw_df):
    df = rename_columns(raw_df)
    df = fix_invalid_ages(df)
    assert (df["age"] <= 115).all()


def test_encode_target_binary(raw_df):
    df = rename_columns(raw_df)
    df = encode_target(df)
    assert set(df["no_show"].unique()).issubset({0, 1})


def test_encode_target_yes_is_1(raw_df):
    df = rename_columns(raw_df)
    df = encode_target(df)
    # row 1 had "Yes"
    assert df["no_show"].iloc[1] == 1


def test_encode_target_no_is_0(raw_df):
    df = rename_columns(raw_df)
    df = encode_target(df)
    assert df["no_show"].iloc[0] == 0


def test_engineer_features_non_negative_days(raw_df):
    df = rename_columns(raw_df)
    df = engineer_features(df)
    assert (df["days_until_appointment"] >= 0).all()


def test_encode_gender_binary(raw_df):
    df = rename_columns(raw_df)
    df = encode_gender(df)
    assert df["gender"].iloc[0] == 0   # F → 0
    assert df["gender"].iloc[1] == 1   # M → 1


def test_preprocess_single_shape():
    record = {
        "age": 32, "gender": "F", "scholarship": 0,
        "hipertension": 0, "diabetes": 0, "alcoholism": 0,
        "handcap": 0, "sms_received": 1, "days_until_appointment": 5,
    }
    result = preprocess_single(record)
    assert result.shape == (1, len(FEATURE_COLS))


def test_preprocess_single_invalid_age_replaced():
    record = {
        "age": -5, "gender": "F", "scholarship": 0,
        "hipertension": 0, "diabetes": 0, "alcoholism": 0,
        "handcap": 0, "sms_received": 1, "days_until_appointment": 3,
    }
    result = preprocess_single(record)
    assert result["age"].iloc[0] == 30
