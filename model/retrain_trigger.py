"""
model/retrain_trigger.py
------------------------
Auto-retraining orchestration.

This module is called by the ingestion pipeline when one of the following
conditions is detected:
  1. Model accuracy drops below the configured threshold (0.80).
  2. Significant distribution drift is detected in incoming data.
  3. A schema change (feature added / removed) occurs.

After retraining it optionally re-deploys the container to AWS via the
deploy/deploy.sh script.
"""

import logging
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger("retrain_trigger")

# Whether to automatically run the deploy script after retraining.
AUTO_DEPLOY = os.getenv("AUTO_DEPLOY", "false").lower() == "true"
DEPLOY_SCRIPT = PROJECT_ROOT / "deploy" / "deploy.sh"


def trigger_retrain(reason: str) -> None:
    """
    Orchestrate model retraining and (optionally) redeployment.

    Parameters
    ----------
    reason : str
        Human-readable description of why retraining was triggered.
        Passed through to the training script for logging and Slack alerts.
    """
    logger.info("Retraining triggered. Reason: %s", reason)

    # Import train lazily to keep the module importable even if data is absent.
    try:
        from model.train import train  # noqa: PLC0415
        result = train(reason=reason)
    except FileNotFoundError as exc:
        logger.error("Training aborted – data not available: %s", exc)
        return
    except Exception as exc:
        logger.exception("Training failed unexpectedly: %s", exc)
        return

    if not result:
        logger.warning("Training returned no result; skipping deploy.")
        return

    logger.info(
        "Retraining complete: version=%s, accuracy=%.4f",
        result.get("version"), result.get("accuracy")
    )

    # -----------------------------------------------------------------------
    # Optional: re-deploy to AWS EC2
    # -----------------------------------------------------------------------
    if AUTO_DEPLOY:
        if DEPLOY_SCRIPT.exists():
            logger.info("Launching deploy script: %s", DEPLOY_SCRIPT)
            try:
                subprocess.run(
                    ["bash", str(DEPLOY_SCRIPT)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                logger.info("Deployment completed successfully.")
            except subprocess.CalledProcessError as exc:
                logger.error(
                    "Deploy script failed (exit %d):\n%s",
                    exc.returncode, exc.stderr
                )
        else:
            logger.warning(
                "AUTO_DEPLOY is enabled but deploy script not found: %s",
                DEPLOY_SCRIPT
            )
    else:
        logger.info(
            "AUTO_DEPLOY is disabled. New model saved but not deployed. "
            "Set AUTO_DEPLOY=true to enable automatic redeployment."
        )
