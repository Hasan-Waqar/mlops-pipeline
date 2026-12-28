"""
tests/test_schema.py
--------------------
Unit tests for schema change detection logic in the ingestion module.

Tests:
  1. When a new feature is added, feature_added counter increments.
  2. When a feature is removed, feature_removed counter increments.
  3. No change when feature counts are equal.
"""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
# ---------------------------------------------------------------------------
# Ensure project root is on the path
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Helpers: simulate ingestion.detect_schema_changes without real Prometheus
# ---------------------------------------------------------------------------
def run_schema_detection(current_n: int, previous_n: int | None) -> dict:
    """
    Call detect_schema_changes with mocked Prometheus counters and capture
    how many times each counter was incremented.
    """
    added_calls = []
    removed_calls = []

    with patch("ingestion.ingestion.feature_added") as mock_added, \
         patch("ingestion.ingestion.feature_removed") as mock_removed, \
         patch("ingestion.ingestion.send_slack_alert"):

        mock_added.inc = MagicMock(side_effect=lambda: added_calls.append(1))
        mock_removed.inc = MagicMock(side_effect=lambda: removed_calls.append(1))

        from ingestion.ingestion import detect_schema_changes
        detect_schema_changes(current_n, previous_n)

    return {"added": len(added_calls), "removed": len(removed_calls)}


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

class TestSchemaChangeDetection:

    def test_feature_added(self):
        """
        Scenario: previous batch had 2 features, current batch has 3.
        Expected: feature_added counter incremented once; feature_removed not.
        """
        result = run_schema_detection(current_n=3, previous_n=2)
        assert result["added"] == 1, (
            "feature_added should be incremented once when one feature is added"
        )
        assert result["removed"] == 0, (
            "feature_removed should not fire when features are added"
        )

    def test_multiple_features_added(self):
        """
        Scenario: previous batch had 2 features, current batch has 5.
        Expected: feature_added counter incremented 3 times.
        """
        result = run_schema_detection(current_n=5, previous_n=2)
        assert result["added"] == 3
        assert result["removed"] == 0

    def test_feature_removed(self):
        """
        Scenario: previous batch had 3 features, current batch has 2.
        Expected: feature_removed counter incremented once; feature_added not.
        """
        result = run_schema_detection(current_n=2, previous_n=3)
        assert result["added"] == 0
        assert result["removed"] == 1, (
            "feature_removed should be incremented once when one feature is removed"
        )

    def test_multiple_features_removed(self):
        """
        Scenario: previous batch had 5 features, current batch has 2.
        Expected: feature_removed counter incremented 3 times.
        """
        result = run_schema_detection(current_n=2, previous_n=5)
        assert result["added"] == 0
        assert result["removed"] == 3

    def test_no_schema_change(self):
        """
        Scenario: both batches have the same number of features.
        Expected: neither counter incremented.
        """
        result = run_schema_detection(current_n=3, previous_n=3)
        assert result["added"] == 0
        assert result["removed"] == 0

    def test_first_batch_no_comparison(self):
        """
        Scenario: previous_n is None (first batch ever seen).
        Expected: no counters incremented (nothing to compare against).
        """
        result = run_schema_detection(current_n=4, previous_n=None)
        assert result["added"] == 0
        assert result["removed"] == 0
