#!/usr/bin/env bash
# deploy/deploy.sh
# ----------------
# Automated deployment script for the MLOps inference service.
#
# Usage:
#   ./deploy/deploy.sh
#
# Required environment variables:
#   DOCKER_USERNAME   – Docker Hub username
#   DOCKER_PASSWORD   – Docker Hub access token
#   EC2_HOST          – Public IP or DNS of the EC2 instance
#   EC2_USER          – SSH username (e.g., ubuntu)
#   EC2_SSH_KEY       – Path to the private SSH key file (PEM)
#   IMAGE_TAG         – Docker image tag (default: latest)
#
# The script performs:
#   1. Build the Docker image from serving/Dockerfile
#   2. Push the image to Docker Hub
#   3. SSH into EC2 and pull + restart the container

set -euo pipefail

# ---------------------------------------------------------------------------
# Configuration (with defaults)
# ---------------------------------------------------------------------------
IMAGE_NAME="${DOCKER_USERNAME:-your_dockerhub_user}/mlops-inference"
IMAGE_TAG="${IMAGE_TAG:-latest}"
GIT_SHA="${GITHUB_SHA:-$(git rev-parse --short HEAD 2>/dev/null || echo 'local')}"
CONTAINER_NAME="mlops-inference"
APP_PORT="${APP_PORT:-8000}"
SLACK_WEBHOOK_URL="${SLACK_WEBHOOK_URL:-}"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }

# ---------------------------------------------------------------------------
# 1. Build Docker image
# ---------------------------------------------------------------------------
log "Building Docker image: ${IMAGE_NAME}:${IMAGE_TAG}"
docker build \
  -t "${IMAGE_NAME}:${IMAGE_TAG}" \
  -t "${IMAGE_NAME}:${GIT_SHA}" \
  -f serving/Dockerfile \
  .
log "Build complete."

# ---------------------------------------------------------------------------
# 2. Push to Docker Hub
# ---------------------------------------------------------------------------
log "Logging in to Docker Hub …"
echo "${DOCKER_PASSWORD}" | docker login -u "${DOCKER_USERNAME}" --password-stdin

log "Pushing ${IMAGE_NAME}:${IMAGE_TAG} …"
docker push "${IMAGE_NAME}:${IMAGE_TAG}"
docker push "${IMAGE_NAME}:${GIT_SHA}"
log "Push complete."

# ---------------------------------------------------------------------------
# 3. SSH into EC2 and deploy
# ---------------------------------------------------------------------------
log "Deploying to EC2 at ${EC2_HOST} …"

ssh -o StrictHostKeyChecking=no \
    -i "${EC2_SSH_KEY}" \
    "${EC2_USER}@${EC2_HOST}" << REMOTE_SCRIPT
set -euo pipefail

# Pull the latest image
docker pull ${IMAGE_NAME}:${IMAGE_TAG}

# Stop and remove the existing container (ignore errors if not running)
docker stop ${CONTAINER_NAME} 2>/dev/null || true
docker rm   ${CONTAINER_NAME} 2>/dev/null || true

# Start the new container
docker run -d \
  --name ${CONTAINER_NAME} \
  --restart unless-stopped \
  -p ${APP_PORT}:8000 \
  -e SLACK_WEBHOOK_URL="${SLACK_WEBHOOK_URL}" \
  ${IMAGE_NAME}:${IMAGE_TAG}

echo "Container started successfully."
REMOTE_SCRIPT

# ---------------------------------------------------------------------------
# 4. Verify deployment health
# ---------------------------------------------------------------------------
log "Waiting for service to become healthy …"
sleep 10

HTTP_STATUS=$(curl -s -o /dev/null -w "%{http_code}" \
  "http://${EC2_HOST}:${APP_PORT}/health" --max-time 15 || echo "000")

if [ "${HTTP_STATUS}" == "200" ]; then
  log "✅ Deployment successful – /health returned HTTP 200."
else
  log "❌ Health check failed – HTTP status: ${HTTP_STATUS}"
  exit 1
fi

log "Deployment complete: ${IMAGE_NAME}:${IMAGE_TAG} running on ${EC2_HOST}:${APP_PORT}"
