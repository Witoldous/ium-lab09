"""Lab 9: testy progu jakości z evaluate.py."""

import pytest

from evaluate import parse_args, quality_gate


@pytest.mark.parametrize(
    "acc, threshold, ok",
    [(0.9722, 0.90, True), (0.90, 0.90, True), (0.8611, 0.90, False), (1.0, 1.01, False)],
)
def test_quality_gate(acc, threshold, ok):
    """Próg jest włącznie: accuracy równa progowi przechodzi."""
    assert quality_gate(acc, threshold) is ok


def test_min_accuracy_from_cli():
    assert parse_args(["--min-accuracy", "0.9"]).min_accuracy == 0.9


def test_min_accuracy_default_from_env(monkeypatch):
    monkeypatch.setenv("MIN_ACCURACY", "0.75")
    assert parse_args([]).min_accuracy == 0.75
