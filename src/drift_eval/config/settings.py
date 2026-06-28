from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # --- Paths ---
    data_raw_dir: Path = Field(default=Path("data/raw"))
    data_interim_dir: Path = Field(default=Path("data/interim"))
    data_processed_dir: Path = Field(default=Path("data/processed"))
    data_baselines_dir: Path = Field(default=Path("data/baselines"))

    # --- MLflow ---
    mlflow_tracking_uri: str = Field(default="sqlite:///mlruns.db")
    mlflow_experiment_name: str = Field(default="drift_aware_forecast")

    # --- Ingestion ---
    source_timezone: str = Field(default="US/Eastern")
    gap_short_hours: int = Field(default=6)
    gap_long_hours: int = Field(default=48)
    min_mw_physical: float = Field(default=0.0)
    max_mw_physical: float = Field(default=80_000.0)

    # --- Model architecture ---
    input_window: int = Field(default=168)
    output_horizon: int = Field(default=24)
    lstm_hidden_size: int = Field(default=128)
    lstm_num_layers: int = Field(default=2)
    lstm_dropout: float = Field(default=0.2)
    transformer_d_model: int = Field(default=64)
    transformer_nhead: int = Field(default=4)
    transformer_num_layers: int = Field(default=2)
    transformer_dim_feedforward: int = Field(default=256)
    transformer_dropout: float = Field(default=0.1)

    # --- Training ---
    batch_size: int = Field(default=64)
    learning_rate: float = Field(default=1e-3)
    weight_decay: float = Field(default=1e-4)
    max_epochs: int = Field(default=50)
    early_stopping_patience: int = Field(default=7)
    grad_clip_norm: float = Field(default=1.0)
    grad_accumulation_steps: int = Field(default=2)
    train_ratio: float = Field(default=0.70)
    val_ratio: float = Field(default=0.15)

    # --- Drift detection ---
    psi_threshold: float = Field(default=0.2)
    psi_yellow_threshold: float = Field(default=0.1)
    psi_buckets: int = Field(default=10)
    mape_trend_weeks: int = Field(default=3)
    ood_lower_pct: float = Field(default=1.0)
    ood_upper_pct: float = Field(default=99.0)

    # --- API ---
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=5000)
    model_name_lstm: str = Field(default="EnergyLSTM")
    model_name_transformer: str = Field(default="EnergyTransformer")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        protected_namespaces=("settings_",),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
