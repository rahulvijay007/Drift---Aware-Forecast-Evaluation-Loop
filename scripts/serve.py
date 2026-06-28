"""Start the Flask model-serving API."""

import argparse
import mlflow

import structlog

from drift_eval.config.settings import get_settings
from drift_eval.serving.app import create_app
from drift_eval.serving.model_loader import ModelLoader

log = structlog.get_logger(__name__)


def main(
    port: int | None = None,
    model_name: str | None = None,
    stage: str = "Production",
    debug: bool = False,
) -> None:
    settings = get_settings()
    port = port or settings.api_port
    model_name = model_name or settings.model_name_lstm

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    log.info("serve: initializing model loader", model_name=model_name, stage=stage)
    loader = ModelLoader.get_instance()
    loader.initialize(settings, model_name=model_name, stage=stage)

    app = create_app(settings=settings, model_loader=loader)

    log.info("serve: starting Flask", port=port, debug=debug)
    app.run(host=settings.api_host, port=port, debug=debug)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start the forecast serving API")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--model", default=None, help="MLflow model name")
    parser.add_argument("--stage", default="Production")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    main(port=args.port, model_name=args.model, stage=args.stage, debug=args.debug)
