"""
ingestion/drift_detector.py
----------------------------
Distribution drift detection logic.
Compares feature-level statistics (mean, std) of the current batch against a
baseline computed from the initial batches.  Flags drift when the z-score of
the mean exceeds a configurable threshold.
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)


class DriftDetector:
    """
    Detects distribution drift for each feature dimension by comparing
    the current batch mean against a running baseline (mean ± std).

    Parameters
    ----------
    threshold : float
        Number of baseline standard deviations a batch mean must deviate
        by to be considered drift.  Default is 2.0.
    min_baseline_batches : int
        Minimum number of batches required before drift detection activates.
    """

    def __init__(self, threshold: float = 2.0, min_baseline_batches: int = 3):
        self.threshold = threshold
        self.min_baseline_batches = min_baseline_batches

        # Running accumulators for baseline statistics (per feature dimension)
        self._baseline_means: list[np.ndarray] = []   # mean of each batch
        self._batch_count: int = 0
        self._n_features: int | None = None

    def _extract_feature_matrix(self, records: list[dict]) -> np.ndarray | None:
        """
        Convert a list of records (each having a 'features' list) into a
        2-D numpy array of shape (n_records, n_features).
        Returns None if the batch is empty or malformed.
        """
        try:
            arrays = [r["features"] for r in records if "features" in r]
            if not arrays:
                return None
            return np.array(arrays, dtype=float)
        except Exception as exc:
            logger.warning("Could not extract feature matrix: %s", exc)
            return None

    def update_baseline(self, records: list[dict]) -> None:
        """
        Incorporate a new batch into the baseline distribution.
        Should be called for the first `min_baseline_batches` batches.
        """
        matrix = self._extract_feature_matrix(records)
        if matrix is None:
            return

        # Store per-feature means from this batch
        batch_mean = matrix.mean(axis=0)
        self._baseline_means.append(batch_mean)
        self._n_features = matrix.shape[1]
        self._batch_count += 1
        logger.debug("Baseline updated (%d batches accumulated).", self._batch_count)

    def detect(self, records: list[dict]) -> bool:
        """
        Detect whether the current batch drifts from the baseline.

        Returns
        -------
        bool
            True if drift is detected for at least one feature dimension,
            False otherwise.  Always returns False until the baseline is
            sufficiently established.
        """
        if self._batch_count < self.min_baseline_batches:
            # Not enough history — incorporate this batch into the baseline
            # and report no drift yet.
            self.update_baseline(records)
            logger.info(
                "Baseline accumulation in progress (%d/%d batches).",
                self._batch_count, self.min_baseline_batches
            )
            return False

        matrix = self._extract_feature_matrix(records)
        if matrix is None:
            return False

        # Align feature dimensions; if they differ we already handle schema
        # drift elsewhere, so only check matching dimensions.
        n_feat = min(matrix.shape[1], self._n_features or matrix.shape[1])
        current_mean = matrix[:, :n_feat].mean(axis=0)

        # Compute baseline statistics across accumulated batch means
        baseline_arr = np.array([m[:n_feat] for m in self._baseline_means])
        baseline_mean = baseline_arr.mean(axis=0)
        # Use a minimum std of 0.1 (10% of a typical unit-scale feature) to
        # prevent z-score explosion when the baseline is very uniform (std ≈ 0).
        # This avoids false positives for naturally stable features.
        baseline_std = np.maximum(baseline_arr.std(axis=0), 0.1)

        # Z-score of current batch mean relative to baseline
        z_scores = np.abs((current_mean - baseline_mean) / baseline_std)
        drifted_features = np.where(z_scores > self.threshold)[0]

        if drifted_features.size > 0:
            logger.warning(
                "Distribution drift detected! Features %s drifted "
                "(z-scores: %s, threshold: %.1f).",
                drifted_features.tolist(),
                z_scores[drifted_features].tolist(),
                self.threshold
            )
            # Update baseline with current batch to adapt over time
            self.update_baseline(records)
            return True

        # No drift — still update baseline to track gradual shifts
        self.update_baseline(records)
        logger.debug("No drift detected (max z-score: %.2f).", z_scores.max())
        return False
