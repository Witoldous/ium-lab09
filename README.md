# IUM – Lab 9: pełny potok ML w Jenkinsfile

Pipeline ML z lab. 5 (zbiór wine, `StandardScaler` + `LogisticRegression`) budowany w Jenkinsie z lab. 7
przez job typu **Pipeline** (*Pipeline script from SCM*, ścieżka `Jenkinsfile`), z parametrem `C`
(*Build with Parameters*) i progiem jakości modelu `MIN_ACCURACY = 0.90`.

```
Jenkinsfile                       # pipeline: Checkout → Obraz Docker → Build → Lint → Test → Data prep → Train → Evaluate, post: archiveArtifacts
pyproject.toml, uv.lock           # zależności (dev: pytest, ruff) w wersjach zablokowanych przez uv
Dockerfile                        # obraz z lab. 5 (python:3.11-slim) + uv; agent Jenkinsa (ium-trainer:1.0)
jenkins/Dockerfile                # Jenkins LTS z lab. 7 + klient docker
jenkins/run_jenkins.sh            # start Jenkinsa z gniazdem Dockera hosta i wolumenem jenkins_home
jenkins/jobs/ium-lab09/config.xml # eksport konfiguracji joba Pipeline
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
| Data prep | kontener | `data_prep.py`: czyszczenie (braki, duplikaty), podział → `data/prepared/train.csv`, `test.csv` |
| Train | kontener | `train.py --C $C` → `models/model.pkl` |
| Evaluate | kontener | `evaluate.py --min-accuracy 0.90` → `models/metrics.json`, `wyniki.txt`; kod 1 poniżej progu |
| post success | węzeł Jenkinsa | `archiveArtifacts` modelu, metryk i wyników |

Lokalnie:

```bash
./jenkins/run_jenkins.sh       # http://localhost:8080
uv sync && uv run ruff format --check . && uv run ruff check . && uv run pytest
```
