"""Ewaluacja zapisanego modelu na zbiorze testowym (bez ponownego treningu).

Lab 9: próg jakości. Przy accuracy poniżej --min-accuracy skrypt kończy się kodem 1,
co zatrzymuje pipeline w Jenkinsie tak samo jak nieudany test.
"""

import argparse
import os
import sys

import joblib
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report

from data_prep import TEST_PATH, load_xy

# Zadanie 4: ścieżki artefaktów z pliku .env
load_dotenv()
MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")
RESULTS_PATH = os.getenv("RESULTS_PATH", "wyniki.txt")


def evaluate(model, X_test, y_test):
    """Zwraca accuracy i raport klasyfikacji dla danych testowych."""
    y_pred = model.predict(X_test)
    return accuracy_score(y_test, y_pred), classification_report(y_test, y_pred, digits=4)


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

    if not quality_gate(acc, args.min_accuracy):
        print(f"PRÓG JAKOŚCI NIESPEŁNIONY: accuracy {acc:.4f} < {args.min_accuracy:.4f}")
        sys.exit(1)
    print(f"Próg jakości spełniony: accuracy {acc:.4f} >= {args.min_accuracy:.4f}")
