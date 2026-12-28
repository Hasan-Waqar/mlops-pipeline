# ---------------------------------------------------------------------------
# Multi-stage Docker image for the MLOps inference service
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS base

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Dependencies stage – install Python packages
# ---------------------------------------------------------------------------
FROM base AS deps

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Runtime stage
# ---------------------------------------------------------------------------
FROM deps AS runtime

# Copy project source (only what the serving container needs)
COPY exporter/ ./exporter/
COPY serving/   ./serving/
COPY model/     ./model/

# The data directory is created at runtime; model .pkl files are either
# baked in or mounted via a Docker volume.
RUN mkdir -p /app/data

# Expose the API port
EXPOSE 8000

# Health-check so Docker / EC2 knows when the service is ready
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Run the FastAPI server via uvicorn
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
