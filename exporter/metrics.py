"""
exporter/metrics.py
-------------------
Central Prometheus metric definitions for the MLOps pipeline.
All metrics are defined here and imported wherever needed (ingestion, serving, retraining).
"""

from prometheus_client import Counter, Gauge, Histogram

# --------------------------------------------------------------------------- #
# Gauge: current validation accuracy of the deployed model (0.0 – 1.0)
# Updated after every training / retraining run.
# --------------------------------------------------------------------------- #
model_accuracy = Gauge(
    "model_accuracy",
    "Current validation accuracy of the deployed model (0.0 – 1.0)"
)

# --------------------------------------------------------------------------- #
# Counter: total records ingested from the /records API since startup.
# Incremented by the ingestion script for every record received.
# --------------------------------------------------------------------------- #
records_processed_total = Counter(
    "records_processed_total",
    "Total number of records ingested from the API since startup"
)

# --------------------------------------------------------------------------- #
# Counter: total number of model retraining events.
# Incremented whenever auto-retraining is triggered.
# --------------------------------------------------------------------------- #
retrain_count_total = Counter(
    "retrain_count_total",
    "Total number of times the model has been retrained"
)

# --------------------------------------------------------------------------- #
# Gauge: set to 1 when distribution drift is detected in the current batch,
# 0 otherwise.  Reset to 0 at the start of each ingestion cycle.
# --------------------------------------------------------------------------- #
distribution_drift_detected = Gauge(
    "distribution_drift_detected",
    "Set to 1 when drift is detected in the current batch, 0 otherwise"
)

# --------------------------------------------------------------------------- #
# Counter: number of new features added to the schema since startup.
# --------------------------------------------------------------------------- #
feature_added = Counter(
    "feature_added",
    "Number of features added to the schema since startup"
)

# --------------------------------------------------------------------------- #
# Counter: number of features removed from the schema since startup.
# --------------------------------------------------------------------------- #
feature_removed = Counter(
    "feature_removed",
    "Number of features removed from the schema since startup"
)

# --------------------------------------------------------------------------- #
# Counter: number of times the /records endpoint returned HTTP 503.
# --------------------------------------------------------------------------- #
datalake_unavailable = Counter(
    "datalake_unavailable",
    "Number of times the /records endpoint returned 503"
)

# --------------------------------------------------------------------------- #
# Histogram: latency (seconds) of each /predict API call.
# Buckets are tuned for ML inference (sub-ms to several seconds).
# --------------------------------------------------------------------------- #
response_delay_seconds = Histogram(
    "response_delay_seconds",
    "Latency of each /predict API call in seconds",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
)
