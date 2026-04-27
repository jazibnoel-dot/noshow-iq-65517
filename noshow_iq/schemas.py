# noshow_iq/schemas.py
from pydantic import BaseModel, Field
from typing import Literal
 
class AppointmentIn(BaseModel):
    age: int = Field(ge=0, le=110)
    gender: Literal['F', 'M']
    sms_received: int = Field(ge=0, le=1)
    scholarship: int = Field(ge=0, le=1)
    hypertension: int = Field(ge=0, le=1)
    diabetes: int = Field(ge=0, le=1)
    alcoholism: int = Field(ge=0, le=1)
    handicap: int = Field(ge=0, le=4)
    days_in_advance: int = Field(ge=0, le=365)
    is_weekend_appt: int = Field(default=0, ge=0, le=1)
 
class PredictionOut(BaseModel):
    risk_level: Literal['LOW', 'HIGH']
    probability: float
    recommendation: str
