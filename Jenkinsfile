// Lab 8-9: pipeline jako kod (potok ML) dla projektu ML z lab. 5
// (zbiór wine, StandardScaler + LogisticRegression)
pipeline {
    // Checkout i budowanie obrazu na węźle Jenkinsa (klient docker + demon hosta)
    agent any

    options {
        skipDefaultCheckout()           // checkout jako jawny, pierwszy etap
        timestamps()
        buildDiscarder(logRotator(numToKeepStr: '20'))
    }

    // Lab 9: wartość podawana przy starcie (Build with Parameters), bez zmiany Jenkinsfile
    parameters {
        string(name: 'C', defaultValue: '1.0',
               description: 'Odwrotność siły regularyzacji LogisticRegression (liczba > 0)')
    }

    environment {
        IMAGE = 'ium-trainer:1.0'       // obraz z Dockerfile z lab. 4/5
    }

    stages {
        stage('Checkout') {
            steps {
                script {
                    // Lab 9: commit przebiegu trafia do metrics.json (zmienna GIT_COMMIT)
                    env.GIT_COMMIT = checkout(scm).GIT_COMMIT
                }
                sh 'git log -1 --format="%h %s"'
            }
        }

        stage('Obraz Docker') {
            steps {
                // Dockerfile z lab. 5: python:3.11-slim + uv; warstwy z cache demona
                sh 'docker build -t "$IMAGE" .'
            }
        }

        // Kolejne etapy w kontenerze z obrazem z lab. 4/5, ten sam workspace
        stage('W kontenerze ium-trainer') {
            agent {
                docker {
                    image 'ium-trainer:1.0'
                    reuseNode true
                }
            }
            environment {
                // cache uv w workspace (wolumen jenkins_home): kolejne przebiegi
                // nie pobierają bibliotek; kontener działa jako uid 1000 bez HOME
                UV_CACHE_DIR = "${WORKSPACE}/.uv-cache"
                UV_NO_PROGRESS = '1'
                // konfiguracja pipeline'u ML (klucze jak w .env.train z lab. 5)
                CV_REPEATS = '0'
                MODEL_PATH = 'models/model.pkl'
                RESULTS_PATH = 'models/wyniki.txt'
                METRICS_PATH = 'models/metrics.json'
                // Lab 9: próg jakości modelu (accuracy na zbiorze testowym)
                MIN_ACCURACY = '0.90'
                // params.C ma wartość domyślną także w 1. przebiegu, gdy zmiennej $C jeszcze nie ma
                TRAIN_C = "${params.C}"
            }
            stages {
                stage('Build') {
                    steps {
                        sh 'python --version && uv --version'
                        // wariant 2 (pyproject.toml): --locked = wersje z uv.lock,
                        // błąd, gdy uv.lock nie pasuje do pyproject.toml
                        sh 'uv sync --locked'
                    }
                }

                // Fail fast: tani lint przed testami (import sklearn/pandas)
                stage('Lint') {
                    steps {
                        sh 'uv run ruff format --check .'
                        sh 'uv run ruff check .'
                    }
                }

                stage('Test') {
                    steps {
                        // .venv z etapu Build; raport JUnit dla Jenkinsa
                        sh 'uv run pytest -v --junitxml=reports/junit.xml'
                    }
                    post {
                        always {
                            junit 'reports/junit.xml'
                        }
                    }
                }

                // Lab 9: dawny etap Train (trening + ewaluacja) rozdzielony na osobne kroki ML
                stage('Data prep') {
                    steps {
                        // surowy CSV -> czyszczenie -> data/prepared/train.csv i test.csv
                        sh 'uv run python src/data_prep.py'
                    }
                }

                stage('Train') {
                    steps {
                        // parametr jako zmienna środowiskowa, nie wklejany w treść skryptu
                        sh 'uv run python src/train.py --C "$TRAIN_C"'
                    }
                }

                // Bramka jakości: accuracy < MIN_ACCURACY -> kod wyjścia 1 -> koniec przebiegu
                stage('Evaluate') {
                    steps {
                        sh 'uv run python src/evaluate.py --min-accuracy "$MIN_ACCURACY"'
                    }
                }
            }
        }
    }

    // Model i opisujące go metryki jako artefakty tylko po udanym przebiegu wszystkich etapów
    post {
        success {
            archiveArtifacts artifacts: 'models/model.pkl, models/metrics.json, models/wyniki.txt',
                             fingerprint: true, onlyIfSuccessful: true
        }
    }
}
