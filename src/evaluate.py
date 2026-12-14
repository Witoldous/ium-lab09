"""Ewaluacja zapisanego modelu na zbiorze testowym (bez ponownego treningu).

Lab 9: próg jakości. Przy accuracy poniżej --min-accuracy skrypt kończy się kodem 1,
co zatrzymuje pipeline w Jenkinsie tak samo jak nieudany test.
"""

import argparse
import hashlib
import json
import os
import sys
from datetime import UTC, datetime

import joblib
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report, f1_score

from data_prep import TEST_PATH, load_xy

# Zadanie 4: ścieżki artefaktów z pliku .env
load_dotenv()
MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")
RESULTS_PATH = os.getenv("RESULTS_PATH", "wyniki.txt")
# Lab 9: metryki w formacie JSON, archiwizowane razem z modelem
METRICS_PATH = os.getenv("METRICS_PATH", "models/metrics.json")


def evaluate(model, X_test, y_test):
    """Zwraca accuracy i raport klasyfikacji dla danych testowych."""
    y_pred = model.predict(X_test)
    return accuracy_score(y_test, y_pred), classification_report(y_test, y_pred, digits=4)


def build_metrics(model, X_test, y_test, min_accuracy, model_path=MODEL_PATH):
    """Słownik metryk opisujących model: wynik, próg, hiperparametry i pochodzenie."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    with open(model_path, "rb") as f:
        model_sha = hashlib.sha256(f.read()).hexdigest()
    clf = model.named_steps["clf"]
    return {
        "accuracy": round(acc, 4),
        "f1_macro": round(f1_score(y_test, y_pred, average="macro"), 4),
        "f1_per_class": {k: round(v["f1-score"], 4) for k, v in report.items() if k.isdigit()},
        "n_test": len(y_test),
        "min_accuracy": min_accuracy,
        "quality_gate_passed": quality_gate(acc, min_accuracy),
        "params": {"C": clf.C, "max_iter": clf.max_iter},
        "model_sha256": model_sha,
        "build": os.getenv("BUILD_NUMBER"),
        "git_commit": os.getenv("GIT_COMMIT"),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def quality_gate(accuracy, min_accuracy):
    """True, jeśli model spełnia próg jakości."""
    return accuracy >= min_accuracy


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Ewaluacja modelu z progiem jakości")
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=float(os.getenv("MIN_ACCURACY", "0")),
        help="minimalna accuracy na zbiorze testowym (domyślnie MIN_ACCURACY albo 0)",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    model = joblib.load(MODEL_PATH)  # ten sam format co w train.py
    # Zbiór testowy z etapu Data prep -> model nie widział tych danych
    X_test, y_test = load_xy(TEST_PATH)
    acc, report = evaluate(model, X_test, y_test)

    text = (
        f"Model: {MODEL_PATH}\nDane testowe: {len(X_test)} próbek\nAccuracy: {acc:.4f}\n\n{report}"
    )
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"Zapisano wyniki do {RESULTS_PATH}")

    metrics = build_metrics(model, X_test, y_test, args.min_accuracy)
    os.makedirs(os.path.dirname(METRICS_PATH) or ".", exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"Zapisano metryki do {METRICS_PATH}")

    if not quality_gate(acc, args.min_accuracy):
        print(f"PRÓG JAKOŚCI NIESPEŁNIONY: accuracy {acc:.4f} < {args.min_accuracy:.4f}")
        sys.exit(1)
    print(f"Próg jakości spełniony: accuracy {acc:.4f} >= {args.min_accuracy:.4f}")
