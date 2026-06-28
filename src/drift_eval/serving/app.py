import logging

from flask import Flask
from flask_cors import CORS

from drift_eval.config.settings import Settings


def create_app(
    settings: Settings | None = None,
    model_loader=None,
) -> Flask:
    """Flask application factory.

    Accepts optional settings and model_loader for testability.
    In production, create_app() is called with no args and both are
    loaded from environment / MLflow.
    """
    if settings is None:
        settings = Settings()

    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False
    app.config["SETTINGS"] = settings

    CORS(app)

    logging.basicConfig(level=logging.INFO)

    # Attach the model loader (singleton or test double)
    if model_loader is None:
        from drift_eval.serving.model_loader import ModelLoader
        model_loader = ModelLoader.get_instance()

    app.config["MODEL_LOADER"] = model_loader

    from drift_eval.serving.routes import api
    app.register_blueprint(api)

    return app
