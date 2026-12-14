# Zadanie 1: obraz z pipeline'em z lab. 3 (data_prep -> train -> evaluate)

# --- Etap 1: instalacja zależności narzędziem uv do osobnego venv ---
FROM python:3.11-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.14 /uv /bin/uv
# Lab 8: zależności z pyproject.toml w wersjach z uv.lock (te same co w Jenkinsie).
# Najpierw same pliki zależności: warstwa z bibliotekami trafia do cache
# i nie jest przebudowywana przy zmianach w kodzie
COPY pyproject.toml uv.lock ./
RUN UV_PROJECT_ENVIRONMENT=/opt/venv uv sync --locked --no-install-project --no-cache

# --- Etap 2: obraz końcowy ---
FROM python:3.11-slim
COPY --from=builder /opt/venv /opt/venv
# Lab 8: uv także w obrazie końcowym, bo obraz jest agentem Jenkinsa (uv sync / uv run w Jenkinsfile).
# UV_PYTHON_DOWNLOADS=never: uv używa Pythona 3.11 z obrazu zamiast pobierać własny
COPY --from=ghcr.io/astral-sh/uv:0.11.14 /uv /uvx /bin/
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Tylko to, co potrzebne do uruchomienia pipeline'u i testów
COPY src/data_prep.py src/train.py src/evaluate.py src/pipeline.py src/
COPY .env.example pyproject.toml ./
COPY tests/ tests/
CMD ["python", "src/train.py"]
