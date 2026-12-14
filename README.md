# IUM – Lab 8: Jenkinsfile (pipeline jako kod)

Pipeline ML z lab. 5 (zbiór wine, `StandardScaler` + `LogisticRegression`) budowany w Jenkinsie z lab. 7
przez job typu **Pipeline** (*Pipeline script from SCM*, ścieżka `Jenkinsfile`).

```
Jenkinsfile                       # pipeline: Checkout → Obraz Docker → Build → Lint → Test → Train, post: archiveArtifacts
pyproject.toml, uv.lock           # zależności (dev: pytest, ruff) w wersjach zablokowanych przez uv
Dockerfile                        # obraz z lab. 5 (python:3.11-slim) + uv; agent Jenkinsa (ium-trainer:1.0)
jenkins/Dockerfile                # Jenkins LTS z lab. 7 + klient docker
jenkins/run_jenkins.sh            # start Jenkinsa z gniazdem Dockera hosta i wolumenem jenkins_home
jenkins/jobs/ium-lab08/config.xml # eksport konfiguracji joba Pipeline
src/, tests/                      # kod i testy pytest z lab. 5
```

Etapy:

| Etap | Gdzie | Co robi |
|---|---|---|
| Checkout | węzeł Jenkinsa | `checkout scm` (domyślny checkout wyłączony: `skipDefaultCheckout()`) |
| Obraz Docker | węzeł Jenkinsa | `docker build -t ium-trainer:1.0 .` |
| Build | kontener `ium-trainer:1.0` | `uv sync --locked` → `.venv` w workspace dokładnie z `uv.lock` |
| Lint | kontener | `uv run ruff format --check .`, `uv run ruff check .` |
| Test | kontener | `uv run pytest` + raport JUnit |
| Train | kontener | `train.py` + `evaluate.py` → `models/model.pkl`, `models/wyniki.txt` |
| post success | węzeł Jenkinsa | `archiveArtifacts` modelu i wyników |

Lokalnie:

```bash
./jenkins/run_jenkins.sh       # http://localhost:8080
uv sync && uv run ruff format --check . && uv run ruff check . && uv run pytest
```
