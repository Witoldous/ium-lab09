"""Lab 9: testy progu jakości z evaluate.py."""

import pytest
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from evaluate import build_metrics, parse_args, quality_gate
from train import build_pipeline, save_model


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


def test_build_metrics(tmp_path):
    """metrics.json opisuje model: accuracy, próg, wynik bramki i hiperparametry."""
    X, y = load_wine(return_X_y=True, as_frame=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    model = build_pipeline().fit(X_tr, y_tr)
    path = tmp_path / "model.pkl"
    save_model(model, path)
    m = build_metrics(model, X_te, y_te, 0.9, model_path=path)
    assert 0 <= m["accuracy"] <= 1 and m["n_test"] == len(y_te)
    assert m["quality_gate_passed"] == (m["accuracy"] >= 0.9)
    assert set(m["f1_per_class"]) == {"0", "1", "2"}
    assert m["params"]["C"] == model.named_steps["clf"].C
    assert len(m["model_sha256"]) == 64
