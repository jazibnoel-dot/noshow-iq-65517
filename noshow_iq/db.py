"""
db.py — MongoDB connection helper for NoShowIQ.

Uses Motor (async MongoDB driver) so it works inside FastAPI's
async event loop without blocking.

Usage
-----
from noshow_iq.db import get_db, ping_db, save_prediction, get_recent_predictions
"""

import os
import logging
from datetime import datetime, timezone
from typing import Optional

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Module-level client and db — set once during app startup
_client: Optional[AsyncIOMotorClient] = None
_db: Optional[AsyncIOMotorDatabase] = None

DB_NAME = "noshow_iq"
COLLECTION = "predictions"


def connect(mongo_uri: Optional[str] = None) -> AsyncIOMotorDatabase:
    """
    Create the Motor client and return the database handle.

    Call this once inside FastAPI's startup event.
    """
    global _client, _db

    uri = mongo_uri or os.getenv("MONGO_URI", "mongodb://localhost:27017")
    _client = AsyncIOMotorClient(uri, serverSelectionTimeoutMS=5000)
    _db = _client[DB_NAME]

    logger.info("[db] Connected to MongoDB → %s / %s", uri.split("@")[-1], DB_NAME)
    return _db


def get_db() -> Optional[AsyncIOMotorDatabase]:
    """Return the active database handle (None if not connected yet)."""
    return _db


async def ping_db() -> bool:
    """Return True if MongoDB is reachable, False otherwise."""
    if _client is None:
        return False
    try:
        await _client.admin.command("ping")
        return True
    except Exception as exc:
        logger.warning("[db] Ping failed: %s", exc)
        return False


async def save_prediction(input_data: dict, output_data: dict) -> None:
    """
    Persist one prediction to the 'predictions' collection.

    Parameters
    ----------
    input_data : dict  — the raw AppointmentInput fields
    output_data : dict — the PredictionOutput fields
    """
    if _db is None:
        logger.warning("[db] save_prediction called but DB is not connected.")
        return

    document = {
        "input": input_data,
        "output": output_data,
        "timestamp": datetime.now(timezone.utc),
    }

    try:
        await _db[COLLECTION].insert_one(document)
    except Exception as exc:
        logger.error("[db] Failed to save prediction: %s", exc)


async def get_recent_predictions(limit: int = 20) -> list:
    """
    Return the most recent *limit* prediction documents.

    _id is excluded because it is not JSON-serialisable by default.
    """
    if _db is None:
        return []

    cursor = _db[COLLECTION].find({}, {"_id": 0}).sort("timestamp", -1).limit(limit)
    return await cursor.to_list(length=limit)


async def last_predictions(limit: int = 20) -> list:
    return await get_recent_predictions(limit)


def stats_pipeline() -> dict:
    return {
        "total_predictions": 0,
        "high_risk_count": 0,
        "low_risk_count": 0,
        "average_probability": 0.0,
    }


def disconnect() -> None:
    """Close the MongoDB connection (called on app shutdown)."""
    global _client, _db
    if _client is not None:
        _client.close()
        logger.info("[db] MongoDB connection closed.")
    _client = None
    _db = None
