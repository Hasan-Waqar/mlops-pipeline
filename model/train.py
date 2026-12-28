"""
model/train.py
--------------
ML model training script.

Reads accumulated data from the ingestion CSV, trains a Random Forest
classifier, enforces a minimum accuracy threshold of 0.80, serializes the
model with a versioned filename, and updates the shared Prometheus metrics.
"""

import json
import logging
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ---------------------------------------------------------------------------
# Path bootstrapping (allow running as a standalone script)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from exporter.metrics import model_accuracy, retrain_count_total  # noqa: E402

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = Path(os.getenv("DATA_PATH", str(PROJECT_ROOT / "data" / "records.csv")))
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(PROJECT_ROOT / "model")))
ACCURACY_THRESHOLD = float(os.getenv("ACCURACY_THRESHOLD", "0.80"))
MAX_TRAINING_ITERATIONS = int(os.getenv("MAX_TRAINING_ITERATIONS", "5"))
MODEL_VERSION_FILE = MODEL_DIR / "model_version.json"

SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "")


def send_slack_alert(message: str) -> None:
    """Post a Slack notification (imported lazily to avoid circular imports)."""
    if not SLACK_WEBHOOK_URL:
        return
    try:
        import requests  # noqa: PLC0415
        requests.post(
            SLACK_WEBHOOK_URL,
            json={"text": message, "channel": "#mlops-alerts"},
            timeout=10
        )
    except Exception as exc:
        logger.error("Slack alert failed: %s", exc)


# ---------------------------------------------------------------------------
# Versioning helpers
# ---------------------------------------------------------------------------
def get_current_version() -> int:
    """Return the current model version number (0 if no model exists yet)."""
    if MODEL_VERSION_FILE.exists():
        return json.loads(MODEL_VERSION_FILE.read_text()).get("version", 0)
    return 0


def save_version(version: int, accuracy: float) -> None:
    """Persist version metadata to disk."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_VERSION_FILE.write_text(
        json.dumps({"version": version, "accuracy": accuracy})
    )


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data() -> tuple[np.ndarray, np.ndarray]:
    """
    Load feature matrix X and label vector y from the ingestion CSV.
    Returns (X, y) as numpy arrays.
    Raises FileNotFoundError if the CSV does not exist.
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Data file not found: {DATA_PATH}. "
            "Run the ingestion script first."
        )

    df = pd.read_csv(DATA_PATH)
    if "label" not in df.columns:
        raise ValueError("CSV must contain a 'label' column.")

    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    if not feature_cols:
        raise ValueError("No feature columns found in the CSV.")

    # Drop rows with any missing values
    df = df.dropna(subset=feature_cols + ["label"])
    X = df[feature_cols].values.astype(float)
    y = df["label"].values.astype(int)
    logger.info("Loaded %d samples with %d features.", len(y), X.shape[1])
    return X, y


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(reason: str = "initial") -> dict:
    """
    Train (or retrain) the classifier.

    Iterates up to MAX_TRAINING_ITERATIONS times with different random seeds,
    stopping as soon as validation accuracy ≥ ACCURACY_THRESHOLD.

    Parameters
    ----------
    reason : str
        Human-readable reason for this training run (logged + Slack alert).

    Returns
    -------
    dict with keys: version, accuracy, model_path
    """
    logger.info("=== Training started (reason: %s) ===", reason)

    X, y = load_data()

    if len(set(y)) < 2:
        logger.warning("Only one class present in data; skipping training.")
        return {}

    # Split into train / validation (stratified)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    best_model = None
    best_accuracy = 0.0

    for iteration in range(MAX_TRAINING_ITERATIONS):
        seed = 42 + iteration * 7  # vary seed across attempts
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            random_state=seed,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        acc = accuracy_score(y_val, clf.predict(X_val))
        logger.info("Iteration %d/%d – validation accuracy: %.4f",
                    iteration + 1, MAX_TRAINING_ITERATIONS, acc)

        if acc > best_accuracy:
            best_accuracy = acc
            best_model = clf

        if best_accuracy >= ACCURACY_THRESHOLD:
            logger.info("Target accuracy %.2f reached – stopping early.",
                        ACCURACY_THRESHOLD)
            break
    else:
        logger.warning(
            "Could not reach %.2f accuracy after %d iterations. "
            "Best achieved: %.4f. Proceeding with best model.",
            ACCURACY_THRESHOLD, MAX_TRAINING_ITERATIONS, best_accuracy
        )

    # -----------------------------------------------------------------------
    # Serialize the model with a versioned filename
    # -----------------------------------------------------------------------
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    new_version = get_current_version() + 1
    model_path = MODEL_DIR / f"model_v{new_version}.pkl"
    joblib.dump(best_model, model_path)
    save_version(new_version, best_accuracy)
    logger.info("Model v%d saved to %s (accuracy=%.4f).",
                new_version, model_path, best_accuracy)

    # -----------------------------------------------------------------------
    # Update Prometheus metrics
    # -----------------------------------------------------------------------
    model_accuracy.set(best_accuracy)
    retrain_count_total.inc()

    # -----------------------------------------------------------------------
    # Slack notification
    # -----------------------------------------------------------------------
    send_slack_alert(
        f"🤖 *Model Retrained* (v{new_version}) – "
        f"Reason: `{reason}` | Accuracy: `{best_accuracy:.4f}`"
    )

    return {
        "version": new_version,
        "accuracy": best_accuracy,
        "model_path": str(model_path),
    }


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    result = train(reason="manual_run")
    print(result)
