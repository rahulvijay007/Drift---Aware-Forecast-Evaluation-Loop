from pydantic import BaseModel, ConfigDict, Field, model_validator


class Observation(BaseModel):
    datetime: str = Field(..., description="ISO 8601 UTC timestamp, e.g. '2018-01-01T00:00:00Z'")
    MW: float = Field(..., description="Energy consumption in megawatts")
    temperature_c: float | None = Field(default=None, description="Optional ambient temperature")


class PredictRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    observations: list[Observation] = Field(
        ...,
        min_length=168,
        description="At least 168 consecutive hourly observations (one week) required.",
    )
    model_name: str = Field(default="EnergyLSTM")
    model_version: str | None = Field(default=None)

    @model_validator(mode="after")
    def check_min_observations(self) -> "PredictRequest":
        if len(self.observations) < 168:
            raise ValueError(
                f"At least 168 observations required; got {len(self.observations)}"
            )
        return self


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    forecast_mw: list[float] = Field(..., description="24-step ahead forecast in MW")
    horizon_timestamps: list[str] = Field(..., description="ISO 8601 UTC timestamps for each forecast step")
    model_name: str
    model_version: str
    inference_latency_ms: float
    ood_flags: dict[str, bool] = Field(..., description="Per-feature OOD status for the last input row")
    drift_status: str = Field(..., description="GREEN | YELLOW | RED — from latest daily drift report")


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool
    gpu_available: bool
    model_name: str | None = None
    model_version: str | None = None
