"""Simple, fast model loader and prediction service.

- Uses standard `joblib.load()` / scikit-learn normally.
- If Windows Application Control blocks a scikit-learn `.pyd` binary
  (e.g., on Python 3.15), automatically evaluates the exact same saved
  arrays using pure NumPy.
"""

import json
import joblib
import numpy as np
import pandas as pd
from joblib.numpy_pickle import NumpyUnpickler

from src.config import (
    BEST_MODEL_PATH,
    METADATA_PATH,
    MODEL_FEATURES,
    MODEL_NOT_FOUND_MESSAGE,
    PIPELINE_PATH,
)
from src.preprocessing import format_indian_currency, normalize_text


class ModelNotReadyError(RuntimeError):
    """Raised when trained model files are missing."""


class ModelEnvironmentError(RuntimeError):
    """Raised when an unsupported model object cannot be loaded."""


# ---- Pure-NumPy fallback (reads exact saved arrays without sklearn DLLs) ----
class _Stub:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, tuple) and state and isinstance(state[0], dict):
            self.__dict__.update(state[0])


class _SafeUnpickler(NumpyUnpickler):
    def find_class(self, module, name):
        if module.startswith("sklearn"):
            return type(f"SK_{name}", (_Stub,), {"__module__": module})
        return super().find_class(module, name)


def _load_arrays(path):
    with open(path, "rb") as f:
        return _SafeUnpickler(str(path), f, ensure_native_byte_order=True).load()


class _NumpyPreprocessor:
    """Replicates fitted ColumnTransformer (StandardScaler + OneHotEncoder)."""

    def __init__(self, stub_ct):
        self.transformers_ = getattr(stub_ct, "transformers_", [])

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        for _, t, cols in self.transformers_:
            kind = type(t).__name__
            if kind == "SK_StandardScaler":
                raw = df[list(cols)].to_numpy(dtype=np.float64)
                parts.append((raw - np.asarray(t.mean_)) / np.asarray(t.scale_))
            elif kind == "SK_OneHotEncoder":
                for col, cats in zip(cols, t.categories_):
                    vals = df[col].to_numpy()
                    cats = list(cats)
                    oh = np.zeros((len(vals), len(cats)), dtype=np.float64)
                    for i, v in enumerate(vals):
                        if v in cats:
                            oh[i, cats.index(v)] = 1.0
                    parts.append(oh)
            elif t == "passthrough":
                parts.append(df[list(cols)].to_numpy(dtype=np.float64))
        return np.hstack(parts)


def _eval_tree(tree, row: np.ndarray) -> float:
    nodes, values, idx = tree.nodes, tree.values, 0
    while True:
        left = int(nodes[idx]["left_child"])
        if left == -1:
            return float(values[idx, 0, 0])
        feat = int(nodes[idx]["feature"])
        idx = left if float(row[feat]) <= float(nodes[idx]["threshold"]) else int(nodes[idx]["right_child"])


class _NumpyModel:
    """Replicates RandomForest, DecisionTree, and LinearRegression."""

    def __init__(self, stub):
        self.stub = stub
        self.kind = type(stub).__name__

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros(X.shape[0], dtype=np.float64)
        for i, row in enumerate(X):
            if self.kind == "SK_RandomForestRegressor":
                trees = self.stub.estimators_
                out[i] = sum(_eval_tree(e.tree_, row) for e in trees) / len(trees)
            elif self.kind == "SK_DecisionTreeRegressor":
                out[i] = _eval_tree(self.stub.tree_, row)
            elif self.kind == "SK_LinearRegression":
                out[i] = float(np.dot(row, self.stub.coef_) + float(self.stub.intercept_))
            else:
                raise ModelEnvironmentError(f"Unsupported model: {self.kind}")
        return out


# ---- Artifact cache (auto-refreshes when files change) ----
_CACHE = {"sig": None, "prep": None, "model": None, "meta": None, "backend": None}


def is_model_available() -> bool:
    return BEST_MODEL_PATH.exists() and PIPELINE_PATH.exists()


def load_model_metadata():
    if not METADATA_PATH.exists():
        return None
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_artifacts():
    if not is_model_available():
        raise ModelNotReadyError(MODEL_NOT_FOUND_MESSAGE)

    sig = (
        PIPELINE_PATH.stat().st_mtime,
        BEST_MODEL_PATH.stat().st_mtime,
        METADATA_PATH.stat().st_mtime if METADATA_PATH.exists() else 0,
    )
    if _CACHE["sig"] == sig:
        return _CACHE["prep"], _CACHE["model"], _CACHE["meta"]

    backend = "scikit-learn"
    try:
        prep = joblib.load(PIPELINE_PATH)
        model = joblib.load(BEST_MODEL_PATH)
    except (ImportError, OSError) as exc:
        if "Application Control" not in str(exc) and "DLL load failed" not in str(exc):
            raise
        prep = _NumpyPreprocessor(_load_arrays(PIPELINE_PATH))
        model = _NumpyModel(_load_arrays(BEST_MODEL_PATH))
        backend = "numpy-fallback"

    meta = load_model_metadata() or {"best_model_name": type(model).__name__, "model_version": "1.0.0"}
    _CACHE.update(sig=sig, prep=prep, model=model, meta=meta, backend=backend)
    return prep, model, meta


def _parse_int_range(payload, key, label, lo, hi, default=None):
    try:
        val = int(payload.get(key, default))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a valid number.") from exc
    if not (lo <= val <= hi):
        raise ValueError(f"{label} must be between {lo} and {hi}.")
    return val


def predict_house_price(payload: dict) -> dict:
    """Validate inputs, transform with saved pipeline, and return real prediction."""
    prep, model, meta = load_artifacts()

    location = normalize_text(payload.get("location"))
    area_type = normalize_text(payload.get("area_type"))
    availability = normalize_text(payload.get("availability_status", "Ready To Move"))
    if not location:
        raise ValueError("Location is required.")
    if not area_type:
        raise ValueError("Area type is required.")

    known_locs = meta.get("known_locations")
    if known_locs and location not in known_locs:
        location = "Other"

    try:
        total_sqft = float(payload.get("total_sqft"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Total square feet must be a valid number.") from exc
    if not (100 <= total_sqft <= 50000):
        raise ValueError("Total square feet must be between 100 and 50,000.")

    bhk = _parse_int_range(payload, "bhk", "Number of bedrooms (BHK)", 1, 20)
    bath = _parse_int_range(payload, "bath", "Number of bathrooms", 1, 20)
    balcony = _parse_int_range(payload, "balcony", "Number of balconies", 0, 10, default=0)

    inputs = {
        "location": location,
        "area_type": area_type,
        "availability_status": availability,
        "total_sqft": total_sqft,
        "bhk": bhk,
        "bath": bath,
        "balcony": balcony,
    }
    X = prep.transform(pd.DataFrame([inputs], columns=MODEL_FEATURES))
    price_lakhs = round(max(float(model.predict(X)[0]), 1.0), 2)

    return {
        "inputs": inputs,
        "predicted_price_lakhs": price_lakhs,
        "predicted_price_formatted": format_indian_currency(price_lakhs),
        "price_per_sqft": round((price_lakhs * 100000.0) / total_sqft, 2),
        "model_name": meta.get("best_model_name", type(model).__name__),
        "model_version": meta.get("model_version", "1.0.0"),
        "inference_backend": _CACHE["backend"],
        "disclaimer": (
            "This prediction is an ML-generated estimate based on historical "
            "data and is not a guaranteed market valuation."
        ),
    }
