"""Ingest raw PJM CSV → validated + imputed interim parquet."""

import argparse
from pathlib import Path

import structlog

from drift_eval.config.settings import get_settings
from drift_eval.ingestion.loader import load_pjm_csv
from drift_eval.ingestion.normalizer import normalize_to_utc
from drift_eval.ingestion.validator import (
    build_validation_report,
    detect_gaps,
    validate_physical_range,
)
from drift_eval.preprocessing.imputer import impute_gaps

log = structlog.get_logger(__name__)


def main(input_path: Path, output_dir: Path | None = None) -> None:
    settings = get_settings()
    output_dir = output_dir or settings.data_interim_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("ingest: loading", path=str(input_path))
    df = load_pjm_csv(input_path)

    log.info("ingest: normalizing to UTC")
    df = normalize_to_utc(df, source_tz=settings.source_timezone)

    log.info("ingest: validating physical range")
    valid_df, flagged_df = validate_physical_range(
        df,
        min_val=settings.min_mw_physical,
        max_val=settings.max_mw_physical,
    )

    log.info("ingest: detecting gaps")
    gap_df = detect_gaps(
        valid_df,
        gap_short_hours=settings.gap_short_hours,
        gap_long_hours=settings.gap_long_hours,
    )

    report = build_validation_report(valid_df, flagged_df, gap_df)
    log.info("ingest: validation report", **{k: v for k, v in vars(report).items() if k != "messages"})
    if report.messages:
        for msg in report.messages:
            log.warning("validation", message=msg)

    log.info("ingest: imputing gaps")
    result_df = impute_gaps(
        valid_df,
        gap_df,
        gap_short_hours=settings.gap_short_hours,
        gap_long_hours=settings.gap_long_hours,
    )

    out_path = output_dir / "pjm_hourly_clean.parquet"
    result_df.to_parquet(out_path)
    log.info("ingest: complete", output=str(out_path), rows=len(result_df))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest raw PJM CSV")
    parser.add_argument("--input", required=True, type=Path, help="Path to AEP_hourly.csv")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    main(args.input, args.output_dir)
