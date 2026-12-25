"""Reusable preprocessing and feature-cleaning helpers.

Both the Jupyter Notebooks (03, 05, 07, 08, 09) and the Flask backend
import these helpers so preprocessing logic is never duplicated.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

# Conversion factors to convert alternative land-area units into square feet
UNIT_TO_SQFT = {
    "sq. meter": 10.7639,
    "sq. yards": 9.0,
    "perch": 272.25,
    "acres": 43560.0,
    "cents": 435.6,
    "guntha": 1089.0,
    "grounds": 2400.0,
}


def normalize_text(value: Any) -> str | None:
    """Trim outer whitespace and collapse repeated internal spaces."""
    if pd.isna(value):
        return None
    text = " ".join(str(value).strip().split())
    return text if text else None


def parse_price_to_lakhs(value: Any) -> float:
    """Convert price strings such as '₹39.07 Lakh' or '₹1.20 Crore' into numeric Lakhs.

    Returns np.nan if the value cannot be parsed.
    """
    if pd.isna(value):
        return np.nan

    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    # Remove currency symbols and commas
    cleaned = text.replace("₹", "").replace(",", "").strip()
    lower = cleaned.lower()

    match = re.search(r"(\d+(?:\.\d+)?)", lower)
    if not match:
        return np.nan

    number = float(match.group(1))
    if "crore" in lower or "cr" in lower:
        return round(number * 100.0, 4)
    if "lakh" in lower or "lac" in lower:
        return round(number, 4)

    return number


def convert_sqft_to_num(value: Any) -> float:
    """Convert total_sqft values into a numeric float in square feet.

    Handles:
    - Plain numeric values (e.g., '1056')
    - Ranges (e.g., '2100 - 2850' -> average 2475.0)
    - Common Indian area units (Sq. Meter, Sq. Yards, Acres, Perch, Cents, Guntha, Grounds)
    """
    if pd.isna(value):
        return np.nan

    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()

    # Handle range format like "2100 - 2850"
    if "-" in text:
        parts = text.split("-")
        if len(parts) == 2:
            try:
                low = float(parts[0].strip())
                high = float(parts[1].strip())
                return round((low + high) / 2.0, 2)
            except ValueError:
                return np.nan

    # Try direct numeric conversion
    try:
        return float(text)
    except ValueError:
        pass

    # Handle unit-suffixed strings (e.g., '34.46Sq. Meter', '5.31Acres')
    lower = text.lower()
    for unit, factor in UNIT_TO_SQFT.items():
        if unit in lower:
            match = re.search(r"(\d+(?:\.\d+)?)", lower)
            if match:
                return round(float(match.group(1)) * factor, 2)

    return np.nan


def extract_bhk(value: Any) -> float:
    """Extract numeric bedroom count (BHK) from strings like '2 BHK', '4 Bedroom', '1 RK'."""
    if pd.isna(value):
        return np.nan
    match = re.search(r"(\d+)", str(value).strip())
    return float(match.group(1)) if match else np.nan


def simplify_availability(value: Any) -> str:
    """Convert availability strings into two clean categories."""
    if pd.isna(value):
        return "Under Construction"
    text = normalize_text(value) or ""
    if text.lower() == "ready to move":
        return "Ready To Move"
    return "Under Construction"


def format_indian_currency(lakhs: float) -> str:
    """Format a price in Lakhs into a readable Indian currency string."""
    if lakhs >= 100:
        return f"₹{lakhs / 100:.2f} Crore"
    return f"₹{lakhs:.2f} Lakh"
