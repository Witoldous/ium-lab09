"""Zadanie 1: wczytywanie i podział danych (zbiór wine z lab. 2).

Funkcje load_data i split_data nie mają efektów ubocznych (żadnych printów ani zapisów
do plików), więc można je bezpiecznie importować w train.py, evaluate.py i w testach.
"""

import os

import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

# Zadanie 4: konfiguracja z pliku .env (wartości domyślne na wypadek braku klucza)
load_dotenv()
DATA_PATH = os.getenv("DATA_PATH", "data/wine.csv")
TARGET_COLUMN = os.getenv("TARGET_COLUMN", "target")
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
# Lab 9: wynik etapu Data prep - zbiory gotowe do treningu i ewaluacji
TRAIN_PATH = os.getenv("TRAIN_PATH", "data/prepared/train.csv")
TEST_PATH = os.getenv("TEST_PATH", "data/prepared/test.csv")


def load_data(path=DATA_PATH):
    """Wczytuje dane z pliku CSV i zwraca DataFrame.

    Brak pliku zgłasza FileNotFoundError (zachowanie pandas), a pusty plik ValueError.
    """
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError as e:
        raise ValueError(f"Plik {path} jest pusty") from e


def split_data(df, test_size=TEST_SIZE, seed=RANDOM_SEED, target=TARGET_COLUMN):
    """Dzieli DataFrame na (X_train, X_test, y_train, y_test) z zachowaniem proporcji klas."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df musi być obiektem pandas.DataFrame")
    if df.empty:
        raise ValueError("Zbiór danych jest pusty")
    if target not in df.columns:
        raise ValueError(f"Brak kolumny docelowej '{target}' w danych")
    if not 0 < test_size < 1:
        raise ValueError("test_size musi należeć do przedziału (0, 1)")

    X = df.drop(columns=target)
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def clean_data(df, target=TARGET_COLUMN):
    """Usuwa wiersze z brakami i duplikaty; zwraca (czysty DataFrame, słownik z liczbą usuniętych)."""
    if target not in df.columns:
        raise ValueError(f"Brak kolumny docelowej '{target}' w danych")
    n_missing = int(df.isna().any(axis=1).sum())
    df = df.dropna()
    n_dupl = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    if df.empty:
        raise ValueError("Po czyszczeniu nie zostały żadne dane")
    return df, {"braki": n_missing, "duplikaty": n_dupl}


def prepare(raw_path=DATA_PATH, train_path=TRAIN_PATH, test_path=TEST_PATH):
    """Etap Data prep: surowy CSV -> czyszczenie -> podział -> train.csv i test.csv."""
    df, removed = clean_data(load_data(raw_path))
    X_train, X_test, y_train, y_test = split_data(df)
    for path, X, y in [(train_path, X_train, y_train), (test_path, X_test, y_test)]:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        X.assign(**{y.name: y}).to_csv(path, index=False)
    return df, removed, len(X_train), len(X_test)


def load_xy(path, target=TARGET_COLUMN):
    """Wczytuje przygotowany zbiór (train.csv / test.csv) jako (X, y)."""
    df = load_data(path)
    return df.drop(columns=target), df[target]


if __name__ == "__main__":
    # Etap Data prep: zbiór wine (pobrany z sklearn, jeśli brak pliku) -> zbiory w data/prepared/
    from sklearn.datasets import load_wine

    if not os.path.exists(DATA_PATH):
        os.makedirs(os.path.dirname(DATA_PATH) or ".", exist_ok=True)
        load_wine(as_frame=True).frame.to_csv(DATA_PATH, index=False)
        print(f"Pobrano zbiór wine do {DATA_PATH}")

    df, removed, n_train, n_test = prepare()
    print(f"Dane: {DATA_PATH}, {df.shape[0]} wierszy x {df.shape[1]} kolumn")
    print(f"Usunięte wiersze: braki={removed['braki']}, duplikaty={removed['duplikaty']}")
    print(f"Klasy: {df[TARGET_COLUMN].value_counts().sort_index().to_dict()}")
    print(f"Zapisano {TRAIN_PATH} ({n_train} próbek) i {TEST_PATH} ({n_test} próbek)")
