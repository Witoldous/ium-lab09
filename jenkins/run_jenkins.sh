#!/usr/bin/env bash
# Jenkins z lab. 7 (ten sam wolumen jenkins_home) z dostępem do Dockera hosta.
#  -v /var/run/docker.sock  Jenkins steruje demonem Dockera hosta
#                           (kontenery agentów powstają obok Jenkinsa)
#  --group-add 0            gniazdo w Docker Desktop: root:root 0660, więc
#                           użytkownik jenkins (uid 1000) dostaje grupę 0
set -euo pipefail
cd "$(dirname "$0")"
docker build -t ium-jenkins:lts-docker .
docker rm -f jenkins 2>/dev/null || true
docker run -d --name jenkins --restart unless-stopped \
  -p 8080:8080 -p 50000:50000 \
  -v jenkins_home:/var/jenkins_home \
  -v /var/run/docker.sock:/var/run/docker.sock \
  --group-add 0 \
  ium-jenkins:lts-docker
