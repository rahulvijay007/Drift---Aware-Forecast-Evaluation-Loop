import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd
import structlog

from drift_eval.config.constants import PSI_LABEL_RED, PSI_YELLOW
from drift_eval.drift.psi import psi_all_features, psi_label

log = structlog.get_logger(__name__)


@dataclass
class DriftReport:
    date: str
    psi_scores: dict[str, float]
    flagged_features: list[str]
    overall_status: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class DriftMonitor:
    """Runs scheduled drift checks and coordinates the evaluation loop.

    Daily:  PSI on all features vs training baseline → DriftReport saved to disk.
    Weekly: Delegates to WeeklyEvaluator; checks MAPE trend for retraining signal.
    """

    def __init__(
        self,
        baseline_df: pd.DataFrame,
        reports_dir: Path,
        psi_threshold: float = PSI_YELLOW,
        psi_buckets: int = 10,
    ) -> None:
        self.baseline_df = baseline_df
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.psi_threshold = psi_threshold
        self.psi_buckets = psi_buckets

    def daily_check(
        self,
        current_window: pd.DataFrame,
        date_label: str | None = None,
    ) -> DriftReport:
        """Compute PSI for each feature and save a drift report JSON."""
        date_label = date_label or datetime.utcnow().strftime("%Y-%m-%d")

        feature_cols = [
            c for c in current_window.columns
            if c in self.baseline_df.columns
        ]

        psi_scores = psi_all_features(
            self.baseline_df,
            current_window,
            feature_cols=feature_cols,
            buckets=self.psi_buckets,
        )

        flagged = [f for f, v in psi_scores.items() if v >= self.psi_threshold]
        overall = PSI_LABEL_RED if flagged else (
            "YELLOW" if any(v >= 0.1 for v in psi_scores.values()) else "GREEN"
        )

        report = DriftReport(
            date=date_label,
            psi_scores=psi_scores,
            flagged_features=flagged,
            overall_status=overall,
        )

        report_path = self.reports_dir / f"{date_label}.json"
        with open(report_path, "w") as f:
            json.dump(asdict(report), f, indent=2)

        log.info(
            "DriftMonitor.daily_check",
            date=date_label,
            flagged_count=len(flagged),
            overall=overall,
        )

        return report

    @staticmethod
    def load_latest_report(reports_dir: Path) -> DriftReport | None:
        """Load the most recent drift report from disk."""
        reports_dir = Path(reports_dir)
        report_files = sorted(reports_dir.glob("*.json"), reverse=True)
        if not report_files:
            return None

        with open(report_files[0]) as f:
            data = json.load(f)

        return DriftReport(**data)
