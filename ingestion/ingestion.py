"""
ingestion/ingestion.py
-----------------------
Data ingestion and schema monitoring service.

Responsibilities:
  1. Poll http://localhost:6500/records at a configurable interval.
  2. Parse and append each batch to a local CSV file.
  3. Detect schema changes (feature count changes) and fire Prometheus metrics
     + Slack alerts.
  4. Detect distribution drift via DriftDetector and alert accordingly.
  5. Handle HTTP 503 gracefully: log, increment counter, alert Slack.
  6. Trigger the retraining pipeline when conditions warrant it.
"""

import csv
import logging
import os
import sys
import time
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Allow importing from sibling packages when running as a script
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from exporter.metrics import (
    datalake_unavailable,
    distribution_drift_detected,
    feature_added,
    feature_removed,
    records_processed_total,
)
from ingestion.drift_detector import DriftDetector

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ingestion")

# ---------------------------------------------------------------------------
# Configuration (overridable via environment variables)
# ---------------------------------------------------------------------------
API_URL = os.getenv("API_URL", "http://localhost:6500/records")
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", "30"))          # seconds
DATA_PATH = Path(os.getenv("DATA_PATH", str(PROJECT_ROOT / "data" / "records.csv")))
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "2.0"))
RETRAIN_EVERY_N = int(os.getenv("RETRAIN_EVERY_N", "5"))       # retrain after N new batches
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "")


# ---------------------------------------------------------------------------
# Slack alerting helper
# ---------------------------------------------------------------------------
def send_slack_alert(message: str) -> None:
    """Fire a Slack notification via the configured incoming webhook."""
    if not SLACK_WEBHOOK_URL:
        logger.warning("SLACK_WEBHOOK_URL not set – skipping Slack notification.")
        return
    try:
        payload = {"text": message, "channel": "#mlops-alerts"}
        resp = requests.post(SLACK_WEBHOOK_URL, json=payload, timeout=10)
        if resp.status_code != 200:
            logger.error("Slack alert failed: %s %s", resp.status_code, resp.text)
    except Exception as exc:
        logger.error("Could not send Slack alert: %s", exc)


# ---------------------------------------------------------------------------
# CSV storage helper
# ---------------------------------------------------------------------------
def append_to_csv(records: list[dict], n_features: int) -> None:
    """
    Append a batch of records to the local CSV file.
    Columns: feature_0, feature_1, ..., feature_{n-1}, label
    """
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Determine column headers
    feature_cols = [f"feature_{i}" for i in range(n_features)]
    headers = feature_cols + ["label"]

    write_header = not DATA_PATH.exists()
    with open(DATA_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        if write_header:
            writer.writeheader()

        for rec in records:
            row = {}
            features = rec.get("features", [])
            for i, col in enumerate(feature_cols):
                row[col] = features[i] if i < len(features) else None
            row["label"] = rec.get("label")
            writer.writerow(row)

    logger.info("Appended %d records to %s.", len(records), DATA_PATH)


# ---------------------------------------------------------------------------
# Schema change detection
# ---------------------------------------------------------------------------
def detect_schema_changes(
    current_n_features: int,
    previous_n_features: int | None,
) -> None:
    """
    Compare current feature count to the previous batch and fire metrics/alerts
    on any additions or removals.

    Note: The live API exposes records as lists of feature values; we treat the
    feature count as the schema descriptor.
    """
    if previous_n_features is None:
        # First batch — nothing to compare against yet.
        return

    if current_n_features > previous_n_features:
        added = current_n_features - previous_n_features
        logger.warning(
            "Schema change: %d new feature(s) added (was %d, now %d).",
            added, previous_n_features, current_n_features
        )
        # Increment Prometheus counter for each new feature
        for _ in range(added):
            feature_added.inc()
        send_slack_alert(
            f"⚠️ *Schema Change* – {added} new feature(s) detected in schema. "
            "Retraining may be required."
        )

    elif current_n_features < previous_n_features:
        removed = previous_n_features - current_n_features
        logger.warning(
            "Schema change: %d feature(s) removed (was %d, now %d).",
            removed, previous_n_features, current_n_features
        )
        for _ in range(removed):
            feature_removed.inc()
        send_slack_alert(
            f"⚠️ *Schema Change* – {removed} feature(s) dropped from schema. "
            "Verify pipeline compatibility."
        )


# ---------------------------------------------------------------------------
# Main ingestion loop
# ---------------------------------------------------------------------------
def run_ingestion(
    single_run: bool = False,
    retrain_callback=None,
) -> None:
    """
    Main loop: poll the API, persist data, detect anomalies, trigger retraining.

    Parameters
    ----------
    single_run : bool
        If True, run a single fetch cycle and return (useful for testing).
    retrain_callback : callable | None
        Optional callable invoked to trigger retraining.  Receives the reason
        string as the first argument.
    """
    detector = DriftDetector(threshold=DRIFT_THRESHOLD)
    previous_n_features: int | None = None
    batches_since_retrain: int = 0

    logger.info("Starting ingestion loop (interval=%ds).", POLL_INTERVAL)

    while True:
        try:
            # ----------------------------------------------------------------
            # 1. Fetch data from the API
            # ----------------------------------------------------------------
            logger.info("Fetching records from %s …", API_URL)
            response = requests.get(API_URL, timeout=15)

            # ----------------------------------------------------------------
            # 2. Handle 503 (simulated data-source downtime)
            # ----------------------------------------------------------------
            if response.status_code == 503:
                logger.error("API returned 503 – data source unavailable.")
                datalake_unavailable.inc()
                send_slack_alert(
                    "🚨 *Data Source Unavailable* – "
                    "The /records endpoint returned 503. Check API availability."
                )
                if single_run:
                    break
                time.sleep(POLL_INTERVAL)
                continue

            response.raise_for_status()  # surface other HTTP errors

            # ----------------------------------------------------------------
            # 3. Parse records
            # ----------------------------------------------------------------
            records: list[dict] = response.json()
            if not records:
                logger.warning("API returned an empty batch – skipping.")
                if single_run:
                    break
                time.sleep(POLL_INTERVAL)
                continue

            # Determine feature count from the first record
            n_features = len(records[0].get("features", []))

            # ----------------------------------------------------------------
            # 4. Schema change detection
            # ----------------------------------------------------------------
            detect_schema_changes(n_features, previous_n_features)
            schema_changed = (
                previous_n_features is not None
                and n_features != previous_n_features
            )
            previous_n_features = n_features

            # ----------------------------------------------------------------
            # 5. Persist batch to CSV
            # ----------------------------------------------------------------
            append_to_csv(records, n_features)

            # ----------------------------------------------------------------
            # 6. Update Prometheus counters
            # ----------------------------------------------------------------
            records_processed_total.inc(len(records))
            batches_since_retrain += 1

            # ----------------------------------------------------------------
            # 7. Distribution drift detection
            # ----------------------------------------------------------------
            drifted = detector.detect(records)
            if drifted:
                distribution_drift_detected.set(1)
                send_slack_alert(
                    "📊 *Distribution Drift Detected* – "
                    "Data distribution has shifted. Model may be stale."
                )
            else:
                distribution_drift_detected.set(0)

            # ----------------------------------------------------------------
            # 8. Trigger retraining if conditions are met
            # ----------------------------------------------------------------
            reason = None
            if schema_changed:
                reason = "schema_change"
            elif drifted:
                reason = "distribution_drift"
            elif batches_since_retrain >= RETRAIN_EVERY_N:
                reason = f"periodic (every {RETRAIN_EVERY_N} batches)"

            if reason and retrain_callback:
                logger.info("Triggering retraining: %s", reason)
                retrain_callback(reason)
                batches_since_retrain = 0

        except requests.exceptions.RequestException as exc:
            logger.error("Network error during fetch: %s", exc)

        except Exception as exc:
            logger.exception("Unexpected error in ingestion loop: %s", exc)

        if single_run:
            break

        time.sleep(POLL_INTERVAL)


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # When running the retrain trigger is optional; import lazily to avoid
    # circular-import issues during testing.
    try:
        from model.retrain_trigger import trigger_retrain  # noqa: PLC0415
        callback = trigger_retrain
    except ImportError:
        logger.warning("retrain_trigger not found – retraining disabled.")
        callback = None

    run_ingestion(retrain_callback=callback)
