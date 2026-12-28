"""
tests/test_drift.py
-------------------
Unit tests for the distribution drift detection logic.

Tests:
  1. Clearly shifted distribution is flagged as drifted.
  2. Similar distribution is not flagged.
  3. Detector requires minimum baseline batches before flagging.
"""

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.drift_detector import DriftDetector


def make_records(mean: float, std: float, n: int = 20, n_features: int = 2) -> list[dict]:
    """Generate synthetic records with features drawn from N(mean, std)."""
    rng = np.random.default_rng(seed=42)
    data = rng.normal(loc=mean, scale=std, size=(n, n_features))
    return [{"features": row.tolist(), "label": int(row[0] > 0)} for row in data]


class TestDriftDetector:

    def test_drift_detected_on_shifted_distribution(self):
        """
        Scenario: baseline is centered at 0; new batch is centered at 10.
        Expected: drift detected == True.
        """
        detector = DriftDetector(threshold=2.0, min_baseline_batches=2)

        # Build up baseline with batches centered at 0
        for _ in range(2):
            records = make_records(mean=0.0, std=1.0)
            detector.update_baseline(records)

        # Submit a batch clearly shifted to mean=10
        shifted_records = make_records(mean=10.0, std=1.0)
        result = detector.detect(shifted_records)

        assert result is True, (
            "Drift should be detected when batch mean deviates "
            "significantly from baseline"
        )

    def test_no_drift_on_similar_distribution(self):
        """
        Scenario: baseline and new batch both centered at 0 (similar).
        Expected: drift detected == False.
        """
        detector = DriftDetector(threshold=2.0, min_baseline_batches=2)

        for _ in range(2):
            records = make_records(mean=0.0, std=1.0)
            detector.update_baseline(records)

        # Submit another similar batch
        similar_records = make_records(mean=0.1, std=1.0)  # tiny shift, within threshold
        result = detector.detect(similar_records)

        assert result is False, (
            "Drift should NOT be detected when distributions are similar"
        )

    def test_no_drift_before_baseline_established(self):
        """
        Scenario: baseline accumulation not yet complete.
        Expected: detect() returns False (too early to flag drift).
        """
        detector = DriftDetector(threshold=2.0, min_baseline_batches=5)

        # Only provide 2 batches to an accumulator that needs 5
        for _ in range(2):
            records = make_records(mean=0.0, std=1.0)
            detector.detect(records)  # internally calls update_baseline

        # Even with a very shifted batch, not enough baseline
        shifted_records = make_records(mean=100.0, std=1.0)
        result = detector.detect(shifted_records)

        assert result is False, (
            "Drift should not be flagged until the baseline has enough batches"
        )

    def test_drift_threshold_sensitivity(self):
        """
        Scenario: use a very tight threshold (0.5 std) – moderate shift should flag.
        """
        detector = DriftDetector(threshold=0.5, min_baseline_batches=2)

        for _ in range(2):
            records = make_records(mean=0.0, std=1.0)
            detector.update_baseline(records)

        # Moderate shift (mean=1.5, which is 1.5 std from 0)
        shifted_records = make_records(mean=1.5, std=0.5)
        result = detector.detect(shifted_records)

        assert result is True, (
            "With tight threshold, a moderate shift should be detected as drift"
        )

    def test_empty_records_no_crash(self):
        """
        Scenario: empty records list passed to detect.
        Expected: returns False without crashing.
        """
        detector = DriftDetector(threshold=2.0, min_baseline_batches=2)
        result = detector.detect([])
        assert result is False
