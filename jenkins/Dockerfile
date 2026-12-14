# Jenkins z lab. 7 + klient Dockera: agent { docker { ... } } i budowanie
# obrazu z lab. 5. Demon Dockera jest na hoście (gniazdo z run_jenkins.sh).
FROM jenkins/jenkins:lts
COPY --from=docker:27.3.1-cli /usr/local/bin/docker /usr/local/bin/docker
