"""House Price Prediction System - Simple, clean Flask backend."""

import os
from flask import Flask, jsonify, render_template, request

from src.config import (
    BASE_DIR,
    CLEANED_DATA_PATH,
    EVALUATION_REPORT_PATH,
    MODEL_NOT_FOUND_MESSAGE,
    RAW_DATA_PATH,
)
from src.data_loader import (
    get_dataset_info,
    get_dataset_preview,
    get_feature_options,
    load_json_report,
    load_model_comparison,
)
from src.database import (
    get_prediction_count,
    get_prediction_history,
    init_db,
    save_prediction,
)
from src.prediction import (
    ModelEnvironmentError,
    ModelNotReadyError,
    is_model_available,
    load_model_metadata,
    predict_house_price,
)

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "frontend" / "templates"),
    static_folder=str(BASE_DIR / "frontend" / "static"),
)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-house-price-key")
init_db()

# 10 ML Lifecycle stages shown on the /lifecycle and /about pages
STAGES = [
    ("01", "Problem Definition", "Define objectives, target variable, and regression scope.", "01_Problem_Definition.ipynb"),
    ("02", "Data Collection", "Load House_Data.csv and inspect columns, types, and formats.", "02_Data_Collection.ipynb"),
    ("03", "Data Cleaning & Preprocessing", "Clean prices, sqft ranges, BHK, duplicates, and outliers.", "03_Data_Cleaning_Preprocessing.ipynb"),
    ("04", "Exploratory Data Analysis (EDA)", "Visualize distributions, correlations, and location trends.", "04_Exploratory_Data_Analysis.ipynb"),
    ("05", "Feature Engineering & Selection", "Group rare locations and select the final 7 model features.", "05_Feature_Engineering_Selection.ipynb"),
    ("06", "Model Selection", "Compare Linear Regression, Decision Tree, and Random Forest.", "06_Model_Selection.ipynb"),
    ("07", "Model Training", "Split data, fit preprocessing pipeline, and train 3 models.", "07_Model_Training.ipynb"),
    ("08", "Model Evaluation and Tuning", "Evaluate R², MAE, MSE, RMSE; tune and save the best model.", "08_Model_Evaluation_Tuning.ipynb"),
    ("09", "Model Deployment", "Verify saved artifacts and serve predictions with Flask.", "09_Model_Deployment.ipynb"),
    ("10", "Model Monitoring & Maintenance", "Check SQLite logs, data drift, and retraining workflow.", "10_Model_Monitoring_Maintenance.ipynb"),
]
ML_LIFECYCLE_STAGES = [
    {"number": n, "title": t, "description": d, "notebook": nb}
    for n, t, d, nb in STAGES
]


def _render(template: str, active: str, **extra):
    return render_template(
        template,
        active_page=active,
        model_ready=is_model_available(),
        **extra,
    )


def _error(message: str, status: int = 400, **extra):
    return jsonify({"success": False, "error": message, **extra}), status


# ---- Web Pages ----
@app.route("/")
def index():
    return _render("index.html", "home")


@app.route("/prediction")
def prediction_page():
    return _render("prediction.html", "prediction")


@app.route("/analytics")
def analytics_page():
    return _render("analytics.html", "analytics")


@app.route("/dataset")
def dataset_page():
    return _render("dataset.html", "dataset")


@app.route("/lifecycle")
def lifecycle_page():
    return _render("lifecycle.html", "lifecycle", stages=ML_LIFECYCLE_STAGES)


@app.route("/about")
def about_page():
    return _render("about.html", "about", stages=ML_LIFECYCLE_STAGES)


# ---- REST API ----
@app.route("/api/health")
def api_health():
    meta = load_model_metadata()
    return jsonify({
        "status": "ok",
        "dataset_exists": RAW_DATA_PATH.exists(),
        "cleaned_data_exists": CLEANED_DATA_PATH.exists(),
        "model_ready": is_model_available(),
        "model_name": meta.get("best_model_name") if meta else None,
        "model_version": meta.get("model_version") if meta else None,
        "prediction_count": get_prediction_count(),
    })


@app.route("/api/dataset/info")
def api_dataset_info():
    try:
        return jsonify({"success": True, "data": get_dataset_info()})
    except FileNotFoundError as exc:
        return _error(str(exc), 404)
    except Exception as exc:
        return _error(f"Failed to load dataset info: {exc}", 500)


@app.route("/api/dataset/preview")
def api_dataset_preview():
    try:
        preview = get_dataset_preview(
            page=request.args.get("page", 1, type=int),
            per_page=request.args.get("per_page", 15, type=int),
            search=request.args.get("search", "", type=str),
            area_type=request.args.get("area_type", "", type=str),
        )
        return jsonify({"success": True, "data": preview})
    except FileNotFoundError as exc:
        return _error(str(exc), 404)
    except Exception as exc:
        return _error(f"Failed to preview dataset: {exc}", 500)


@app.route("/api/model/metrics")
def api_model_metrics():
    if not is_model_available():
        return _error(MODEL_NOT_FOUND_MESSAGE, 404, model_ready=False, message=MODEL_NOT_FOUND_MESSAGE)
    return jsonify({
        "success": True,
        "model_ready": True,
        "metadata": load_model_metadata(),
        "evaluation_report": load_json_report(EVALUATION_REPORT_PATH),
    })


@app.route("/api/model/comparison")
def api_model_comparison():
    models = load_model_comparison()
    if models is None:
        return _error(MODEL_NOT_FOUND_MESSAGE, 404, model_ready=False, message=MODEL_NOT_FOUND_MESSAGE)
    return jsonify({"success": True, "models": models})


@app.route("/api/model/features")
def api_model_features():
    meta = load_model_metadata()
    if meta and meta.get("known_locations"):
        return jsonify({
            "success": True,
            "model_ready": is_model_available(),
            "locations": meta["known_locations"],
            "area_types": meta.get("area_types", []),
            "availability_options": meta.get("availability_options", ["Ready To Move", "Under Construction"]),
            "source": "model_metadata.json",
        })
    try:
        return jsonify({"success": True, "model_ready": is_model_available(), **get_feature_options()})
    except Exception as exc:
        return _error(str(exc), 500)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _error("Invalid JSON request body.", 400)

    try:
        result = predict_house_price(payload)
        result["prediction_id"] = save_prediction({
            **result["inputs"],
            "predicted_price_lakhs": result["predicted_price_lakhs"],
            "predicted_price_formatted": result["predicted_price_formatted"],
            "model_name": result["model_name"],
            "model_version": result["model_version"],
        })
        return jsonify({"success": True, "prediction": result})
    except ModelNotReadyError as exc:
        return _error(str(exc), 503)
    except ModelEnvironmentError as exc:
        return _error(str(exc), 500)
    except ValueError as exc:
        return _error(str(exc), 400)
    except Exception as exc:
        return _error(f"Prediction failed: {exc}", 500)


@app.route("/api/predictions/history")
def api_predictions_history():
    history = get_prediction_history(limit=request.args.get("limit", 25, type=int))
    return jsonify({"success": True, "count": len(history), "history": history})


if __name__ == "__main__":
    app.run(
        host=os.environ.get("FLASK_HOST", "127.0.0.1"),
        port=int(os.environ.get("FLASK_PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG", "True").lower() == "true",
    )
