#!/usr/bin/env bash
# Installs Docker on Ubuntu 24.04 and starts the application on port 80.
# Use it as EC2 user data, or run it over SSH: sudo bash setup.sh
# Running it again updates the code and restarts changed containers.
set -euxo pipefail

REPO=${REPO:-https://github.com/231969-max/model-training-diabeties-ds-.git}
BRANCH=${BRANCH:-main}
APP_DIR=${APP_DIR:-/opt/diabetes-triage}

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y git docker.io docker-compose-v2 docker-buildx
systemctl enable --now docker

# The Angular build needs more memory than a 1 GB instance has.
if [ ! -f /swapfile ]; then
  fallocate -l 2G /swapfile
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

if [ -d "$APP_DIR/.git" ]; then
  git -C "$APP_DIR" fetch --depth 1 origin "$BRANCH"
  git -C "$APP_DIR" checkout -B "$BRANCH" FETCH_HEAD
else
  git clone --depth 1 --branch "$BRANCH" "$REPO" "$APP_DIR"
fi

cd "$APP_DIR"
docker compose -f compose.yaml -f compose.prod.yaml up -d --build --wait --wait-timeout 300
curl -fsS http://localhost/api/health
