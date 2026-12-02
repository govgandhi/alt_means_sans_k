"""Check balance diagnostics against exact small matrices; run with pytest."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_balance import measures


def test_balanced_rank_deficient_factors() -> None:
    center = np.array([[3.0, 0.0], [4.0, 0.0]])
    context = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 0.0]])
    result = measures(center, context)
    assert result["relative_imbalance"] == 0.0
    np.testing.assert_allclose(result["raw_norm"], result["balanced_norm"])


def test_small_initialization_is_not_relative_balance() -> None:
    center = np.array([[1e-5, 0.0], [0.0, 2e-5]])
    result = measures(center, np.zeros_like(center))
    assert result["relative_imbalance"] == 1.0
    assert result["relative_norm_l2_difference"] == 1.0


def test_equal_row_norms_do_not_imply_factor_balance() -> None:
    center = np.array([[1.0, 0.0], [0.6, 0.8]])
    context = np.linalg.inv(center).T
    result = measures(center, context)
    np.testing.assert_allclose(center @ context.T, np.eye(2), atol=1e-15)
    np.testing.assert_allclose(result["raw_norm"], result["balanced_norm"])
    assert result["relative_imbalance"] > 0.5
