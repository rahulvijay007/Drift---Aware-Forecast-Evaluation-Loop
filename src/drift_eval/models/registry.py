import mlflow
import mlflow.pytorch
import structlog

log = structlog.get_logger(__name__)


def load_model_from_mlflow(
    model_name: str,
    version: int | None = None,
    stage: str = "Production",
) -> "ForecastModel":  # noqa: F821
    """Load a registered PyTorch model from MLflow Model Registry.

    If version is provided, loads that specific version.
    Otherwise loads the model at the given stage (default: Production).
    """
    if version is not None:
        uri = f"models:/{model_name}/{version}"
    else:
        uri = f"models:/{model_name}/{stage}"

    log.info("load_model_from_mlflow", uri=uri)
    model = mlflow.pytorch.load_model(uri)
    model.eval()
    return model


def get_latest_version(model_name: str) -> int:
    """Return the latest registered version number for a model."""
    client = mlflow.tracking.MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        raise ValueError(f"No versions found for model '{model_name}'")
    return max(int(v.version) for v in versions)


def register_model(run_id: str, artifact_path: str, model_name: str) -> int:
    """Register an artifact from a run into the MLflow Model Registry.

    Returns the new version number.
    """
    uri = f"runs:/{run_id}/{artifact_path}"
    result = mlflow.register_model(uri, model_name)
    log.info(
        "register_model",
        model_name=model_name,
        version=result.version,
        run_id=run_id,
    )
    return int(result.version)


def promote_to_production(model_name: str, version: int) -> None:
    """Transition a model version to the Production stage."""
    client = mlflow.tracking.MlflowClient()
    client.transition_model_version_stage(
        name=model_name,
        version=str(version),
        stage="Production",
        archive_existing_versions=True,
    )
    log.info("promote_to_production", model_name=model_name, version=version)
