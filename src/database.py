"""SQLite database helpers for storing and retrieving prediction history."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any

from src.config import DATABASE_DIR, DATABASE_PATH


def _get_connection() -> sqlite3.Connection:
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DATABASE_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the predictions table if it does not already exist."""
    with _get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                location TEXT NOT NULL,
                area_type TEXT NOT NULL,
                availability_status TEXT NOT NULL,
                total_sqft REAL NOT NULL,
                bhk INTEGER NOT NULL,
                bath INTEGER NOT NULL,
                balcony INTEGER NOT NULL,
                predicted_price_lakhs REAL NOT NULL,
                predicted_price_formatted TEXT NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_prediction(record: dict[str, Any]) -> int:
    """Insert a new prediction record and return its row ID."""
    init_db()
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    with _get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                location, area_type, availability_status,
                total_sqft, bhk, bath, balcony,
                predicted_price_lakhs, predicted_price_formatted,
                model_name, model_version, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["location"],
                record["area_type"],
                record["availability_status"],
                float(record["total_sqft"]),
                int(record["bhk"]),
                int(record["bath"]),
                int(record["balcony"]),
                float(record["predicted_price_lakhs"]),
                record["predicted_price_formatted"],
                record["model_name"],
                record["model_version"],
                created_at,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_prediction_history(limit: int = 50) -> list[dict[str, Any]]:
    """Return recent predictions ordered from newest to oldest."""
    if not DATABASE_PATH.exists():
        return []
    init_db()
    limit = max(1, min(int(limit), 200))
    with _get_connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_prediction_count() -> int:
    """Return total number of saved predictions."""
    if not DATABASE_PATH.exists():
        return 0
    init_db()
    with _get_connection() as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM predictions").fetchone()
    return int(row["cnt"]) if row else 0
