"""Data loading and inspection utilities for the Flask API and notebooks."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from src.config import (
    CLEANED_DATA_PATH,
    COLUMN_DESCRIPTIONS,
    EVALUATION_REPORT_PATH,
    MODEL_COMPARISON_PATH,
    RAW_DATA_PATH,
)
from src.preprocessing import (
    convert_sqft_to_num,
    extract_bhk,
    normalize_text,
    parse_price_to_lakhs,
    simplify_availability,
)


def load_raw_data() -> pd.DataFrame:
    """Load the original House_Data.csv dataset."""
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {RAW_DATA_PATH}")
    return pd.read_csv(RAW_DATA_PATH, encoding="utf-8")


def load_cleaned_data() -> pd.DataFrame | None:
    """Load the cleaned dataset if Notebook 03 has been executed."""
    if CLEANED_DATA_PATH.exists():
        return pd.read_csv(CLEANED_DATA_PATH, encoding="utf-8")
    return None


def get_dataset_info() -> dict[str, Any]:
    """Return real summary statistics and metadata from House_Data.csv."""
    df = load_raw_data()

    columns_info = []
    for col in df.columns:
        missing_count = int(df[col].isnull().sum())
        columns_info.append(
            {
                "name": col,
                "dtype": str(df[col].dtype),
                "missing": missing_count,
                "missing_pct": round((missing_count / len(df)) * 100, 2),
                "unique": int(df[col].nunique(dropna=True)),
                "description": COLUMN_DESCRIPTIONS.get(col, ""),
            }
        )

    # Numeric summary on actual parsed values (without altering raw CSV)
    parsed = pd.DataFrame(
        {
            "price_lakhs": df["price"].apply(parse_price_to_lakhs),
            "total_sqft": df["total_sqft"].apply(convert_sqft_to_num),
            "bhk": df["size"].apply(extract_bhk),
            "bath": pd.to_numeric(df["bath"], errors="coerce"),
            "balcony": pd.to_numeric(df["balcony"], errors="coerce"),
        }
    )

    summary_stats = {}
    for col in parsed.columns:
        s = parsed[col].dropna()
        summary_stats[col] = {
            "count": int(s.count()),
            "mean": round(float(s.mean()), 2),
            "std": round(float(s.std()), 2),
            "min": round(float(s.min()), 2),
            "q25": round(float(s.quantile(0.25)), 2),
            "median": round(float(s.median()), 2),
            "q75": round(float(s.quantile(0.75)), 2),
            "max": round(float(s.max()), 2),
        }

    # Price histogram bins computed from actual dataset (capped at 500 Lakhs for readability)
    prices_capped = parsed["price_lakhs"].dropna()
    prices_hist = prices_capped[prices_capped <= 500]
    counts, bin_edges = pd.cut(prices_hist, bins=12, retbins=True)
    hist_labels = [
        f"{int(bin_edges[i])}-{int(bin_edges[i+1])}"
        for i in range(len(bin_edges) - 1)
    ]
    hist_counts = [int(c) for c in counts.value_counts(sort=False).values]

    area_counts = (
        df["area_type"].apply(normalize_text).value_counts().to_dict()
    )

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicates": int(df.duplicated().sum()),
        "total_missing": int(df.isnull().sum().sum()),
        "cleaned_exists": CLEANED_DATA_PATH.exists(),
        "columns_info": columns_info,
        "summary_stats": summary_stats,
        "price_distribution": {
            "labels": hist_labels,
            "counts": hist_counts,
            "note": "Prices in Lakhs (filtered ≤ ₹500 Lakh for histogram readability).",
        },
        "area_type_counts": {str(k): int(v) for k, v in area_counts.items()},
    }


def get_dataset_preview(
    page: int = 1,
    per_page: int = 20,
    search: str = "",
    area_type: str = "",
) -> dict[str, Any]:
    """Return paginated, searchable, filterable rows from House_Data.csv."""
    df = load_raw_data()

    if area_type:
        area_norm = area_type.strip().lower()
        df = df[
            df["area_type"]
            .fillna("")
            .apply(lambda x: (normalize_text(x) or "").lower())
            == area_norm
        ]

    if search:
        q = search.strip().lower()
        mask = (
            df["location"].fillna("").str.lower().str.contains(q, regex=False)
            | df["area_type"].fillna("").str.lower().str.contains(q, regex=False)
            | df["size"].fillna("").str.lower().str.contains(q, regex=False)
            | df["society"].fillna("").str.lower().str.contains(q, regex=False)
            | df["availability"].fillna("").str.lower().str.contains(q, regex=False)
        )
        df = df[mask]

    total = int(len(df))
    per_page = max(1, min(per_page, 100))
    total_pages = max(1, (total + per_page - 1) // per_page)
    page = max(1, min(page, total_pages))

    start = (page - 1) * per_page
    end = start + per_page
    slice_df = df.iloc[start:end].fillna("")

    return {
        "page": page,
        "per_page": per_page,
        "total": total,
        "total_pages": total_pages,
        "columns": list(df.columns),
        "rows": slice_df.to_dict(orient="records"),
    }


def get_feature_options() -> dict[str, Any]:
    """Return dropdown options for the Prediction page.

    Uses model metadata when available; otherwise derives real categories
    from the raw dataset so the UI form remains informative.
    """
    df = load_raw_data()
    locations_raw = (
        df["location"].dropna().apply(normalize_text).dropna()
    )
    top_counts = locations_raw.value_counts()
    common_locations = sorted(top_counts[top_counts > 10].index.tolist())
    if "Other" not in common_locations:
        common_locations.append("Other")

    area_types = sorted(
        df["area_type"].dropna().apply(normalize_text).dropna().unique().tolist()
    )
    availability_options = ["Ready To Move", "Under Construction"]

    return {
        "locations": common_locations,
        "area_types": area_types,
        "availability_options": availability_options,
        "source": "House_Data.csv (grouped locations with >10 listings + Other)",
    }


def load_json_report(path) -> dict[str, Any] | None:
    """Safely read a JSON report file if it exists."""
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model_comparison() -> list[dict[str, Any]] | None:
    """Load model_comparison.csv generated by Notebook 08 if available."""
    if not MODEL_COMPARISON_PATH.exists():
        return None
    df = pd.read_csv(MODEL_COMPARISON_PATH)
    return df.to_dict(orient="records")
