import torch
from flask import Blueprint, current_app, jsonify, request
from pydantic import ValidationError

from drift_eval.serving.schemas import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

api = Blueprint("api", __name__)


@api.route("/health", methods=["GET"])
def health():
    loader = current_app.config["MODEL_LOADER"]
    response = HealthResponse(
        status="ok",
        model_loaded=loader.is_ready,
        gpu_available=torch.cuda.is_available(),
        model_name=loader.model_name,
        model_version=loader.model_version,
    )
    return jsonify(response.model_dump()), 200


@api.route("/predict", methods=["POST"])
def predict():
    loader = current_app.config["MODEL_LOADER"]
    settings = current_app.config["SETTINGS"]

    if not loader.is_ready:
        return jsonify({"error": "Model not loaded"}), 503

    try:
        req = PredictRequest.model_validate(request.get_json(force=True))
    except ValidationError as exc:
        return jsonify({"error": "Invalid request", "detail": exc.errors()}), 422

    try:
        obs_dicts = [o.model_dump() for o in req.observations]
        result = loader.predict(obs_dicts, settings)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 422
    except Exception as exc:
        current_app.logger.exception("Prediction error")
        return jsonify({"error": "Internal server error", "detail": str(exc)}), 500

    response = PredictResponse(**result)
    return jsonify(response.model_dump()), 200


@api.route("/drift-status", methods=["GET"])
def drift_status():
    settings = current_app.config["SETTINGS"]
    try:
        from drift_eval.drift.monitor import DriftMonitor
        report = DriftMonitor.load_latest_report(
            settings.data_baselines_dir / "drift_reports"
        )
        if report is None:
            return jsonify({"status": "NO_REPORT", "message": "No drift reports found"}), 200
        from dataclasses import asdict
        return jsonify(asdict(report)), 200
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@api.route("/metrics", methods=["GET"])
def metrics():
    """Return the latest evaluation metrics from MLflow (most recent run)."""
    try:
        import mlflow
        client = mlflow.tracking.MlflowClient()
        settings = current_app.config["SETTINGS"]
        experiment = client.get_experiment_by_name(settings.mlflow_experiment_name)
        if experiment is None:
            return jsonify({"error": "Experiment not found"}), 404
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="tags.evaluation_week != ''",
            order_by=["start_time DESC"],
            max_results=1,
        )
        if not runs:
            return jsonify({"error": "No evaluation runs found"}), 404
        run = runs[0]
        return jsonify({
            "run_id": run.info.run_id,
            "week": run.data.tags.get("evaluation_week"),
            "metrics": run.data.metrics,
        }), 200
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
