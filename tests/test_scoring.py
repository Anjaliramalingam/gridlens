"""
Tests for scoring utilities.
"""

import pytest

from gridlens.eval.scoring import exact_match, set_f1


class TestExactMatch:
    @pytest.mark.parametrize("pred,truth,expected", [
        (True, True, True),
        (False, True, False),
        ("yes", True, True),
        ("no", False, True),
        ("Yes", True, True),
        (3, 3, True),
        (3, 4, False),
        ("hello", "hello", True),
        ("hello", "HELLO", True),
        (None, True, False),
    ])
    def test_exact_match(self, pred, truth, expected):
        assert exact_match(pred, truth) == expected


class TestSetF1:
    def test_perfect_match(self):
        assert set_f1(["a", "b", "c"], ["a", "b", "c"]) == pytest.approx(1.0)

    def test_no_overlap(self):
        assert set_f1(["a", "b"], ["c", "d"]) == pytest.approx(0.0)

    def test_partial_overlap(self):
        f1 = set_f1(["a", "b", "c"], ["a", "b"])
        # precision = 2/3, recall = 1.0, f1 = 2 * (2/3) / (5/3) = 0.8
        assert f1 == pytest.approx(0.8)

    def test_empty_both(self):
        assert set_f1([], []) == pytest.approx(1.0)

    def test_empty_pred(self):
        assert set_f1([], ["a"]) == pytest.approx(0.0)
