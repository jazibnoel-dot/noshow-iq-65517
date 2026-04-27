"""
schemas.py — Pydantic request / response schemas for NoShowIQ.

Keeping schemas separate from api.py makes them easy to import
in tests without pulling in the full FastAPI app.
"""

from pydantic import BaseModel, Field, field_validator


class AppointmentInput(BaseModel):
    """One appointment record sent to POST /predict."""

    age: int = Field(..., ge=0, le=115, description="Patient age in years (0–115)")
    gender: str = Field(..., pattern="^[MF]$", description="'M' or 'F'")
    scholarship: int = Field(..., ge=0, le=1, description="1 = enrolled in Bolsa Família")
    hipertension: int = Field(..., ge=0, le=1)
    diabetes: int = Field(..., ge=0, le=1)
    alcoholism: int = Field(..., ge=0, le=1)
    handcap: int = Field(..., ge=0, le=1)
    sms_received: int = Field(..., ge=0, le=1, description="1 = patient received SMS reminder")
    days_until_appointment: int = Field(
        ..., ge=0, le=365,
        description="Days between scheduling date and appointment date",
    )

    @field_validator("age")
    @classmethod
    def age_in_range(cls, v: int) -> int:
        if v < 0 or v > 115:
            raise ValueError("age must be between 0 and 115")
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 32,
                "gender": "F",
                "scholarship": 0,
                "hipertension": 0,
                "diabetes": 0,
                "alcoholism": 0,
                "handcap": 0,
                "sms_received": 1,
                "days_until_appointment": 5,
            }
        }
    }


class PredictionOutput(BaseModel):
    """Response returned by POST /predict."""

    risk_level: str = Field(..., description="'low', 'medium', or 'high'")
    no_show_probability: float = Field(..., ge=0.0, le=1.0)
    recommendation: str

    model_config = {
        "json_schema_extra": {
            "example": {
                "risk_level": "low",
                "no_show_probability": 0.18,
                "recommendation": "Standard reminder 1 day before is sufficient.",
            }
        }
    }


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    db_connected: bool
    timestamp: str


class HistoryResponse(BaseModel):
    count: int
    predictions: list
