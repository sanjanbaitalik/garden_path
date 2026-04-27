"""Tests for recovery metric computation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.recovery import _find_recovery_point, compute_recovery_metrics


class TestFindRecoveryPoint:
    """Tests for the recovery point finder."""

    def test_immediate_recovery(self):
        """If diff drops below epsilon right away, recovery is immediate."""
        diffs = [(5, 2.0), (6, 0.1), (7, 0.2), (8, 0.3)]
        point = _find_recovery_point(diffs, epsilon=0.5, k=2)
        assert point == 6

    def test_delayed_recovery(self):
        """Recovery should be detected after the required consecutive count."""
        diffs = [(5, 2.0), (6, 1.0), (7, 0.8), (8, 0.3), (9, 0.1), (10, 0.2)]
        point = _find_recovery_point(diffs, epsilon=0.5, k=2)
        assert point == 8

    def test_no_recovery(self):
        """If diff never drops below epsilon, return None."""
        diffs = [(5, 2.0), (6, 1.5), (7, 1.0), (8, 0.8)]
        point = _find_recovery_point(diffs, epsilon=0.5, k=2)
        assert point is None

    def test_interrupted_recovery(self):
        """If the streak is interrupted, keep looking."""
        diffs = [(5, 2.0), (6, 0.1), (7, 1.0), (8, 0.2), (9, 0.1), (10, 0.3)]
        point = _find_recovery_point(diffs, epsilon=0.5, k=2)
        assert point == 8

    def test_empty_diffs(self):
        """Empty input should return None."""
        point = _find_recovery_point([], epsilon=0.5, k=2)
        assert point is None


class TestComputeRecoveryMetrics:
    """Tests for compute_recovery_metrics."""

    def test_basic_recovery(self):
        """Basic test with a simple ambig-control pair."""
        rows = []
        # Ambiguous sentence: spike at disambiguation (word 5)
        for i in range(10):
            surp = 8.0 if i == 5 else 3.0
            rows.append({
                "item_id": "t1", "model_name": "gpt2",
                "model_family": "causal", "structure_type": "NP/Z",
                "condition": "ambiguous", "word_index": i,
                "word": f"w{i}", "surprisal": surp,
                "is_disambiguator": i == 5,
            })
        # Control sentence: no spike
        for i in range(10):
            rows.append({
                "item_id": "t1", "model_name": "gpt2",
                "model_family": "causal", "structure_type": "NP/Z",
                "condition": "unambiguous", "word_index": i,
                "word": f"w{i}", "surprisal": 3.0,
                "is_disambiguator": i == 5,
            })

        df = pd.DataFrame(rows)
        result = compute_recovery_metrics(df, epsilon=0.5, k=1, window_W=5)

        assert len(result) == 1
        assert result.iloc[0]["disambiguation_delta"] == pytest.approx(5.0)
        assert result.iloc[0]["recovery_lag"] is not None
