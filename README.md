# End-to-End MLOps Pipeline

A production-style ML system that **watches its own data, retrains itself, deploys
itself and pages you on Slack** when something goes wrong.

It polls a live data API, detects schema changes and distribution drift, retrains a
model when the data shifts (with an accuracy gate), serves predictions from a FastAPI
container on **AWS EC2**, and is monitored with **Prometheus, Grafana and
Alertmanager**. Every push runs through a **GitHub Actions** pipeline that lints,
tests, builds, pushes to Docker Hub and redeploys to EC2.

Built as my MLOps course project at FAST-NUCES (Spring 2026).

## Architecture

```
                         ┌──────────── local / monitoring host ─────────────┐
 live data API ──poll──► │ ingestion ─► schema check ─► drift detector       │
   (/records)            │                    │              │              │
                         │                    └──► retrain ◄─┘              │
                         │                         (accuracy ≥ 0.80 gate)   │
                         │                                                  │
                         │ Prometheus ◄──scrape /metrics──┐                 │
                         │ Grafana    ◄── dashboards      │                 │
                         │ Alertmanager ──► Slack #mlops-alerts             │
                         └────────────────────────────────┼─────────────────┘
                                                          │
 git push ─► GitHub Actions: lint ─► test ─► build ─► push ─► SSH deploy ─► AWS EC2
                                                             ┌───────────────────┐
                                                             │ FastAPI (Docker)  │
                                                             │ POST /predict     │
                                                             │ GET  /metrics     │
                                                             │ GET  /health      │
                                                             └───────────────────┘
```

## What it does

**Data ingestion and monitoring** (`ingestion/`)
- Polls an HTTP data API on an interval and appends records to a local store
- Detects **schema changes**, when features are added or removed between batches
- Detects **distribution drift** by comparing each batch's feature means against a
  baseline: drift is flagged when the z-score exceeds 2.0
- Survives the API going down: `503` responses are counted, logged and alerted on

**Training and auto-retraining** (`model/`)
- Random Forest classifier with an **accuracy gate**: training retries with new seeds
  until validation accuracy is at least 0.80
- Retraining is triggered automatically by **drift**, **schema changes**, **low
  accuracy**, or every N batches
- Models are versioned (`model_v{N}.pkl` + `model_version.json`), and each retrain
  posts the reason and new accuracy to Slack

**Serving** (`serving/`)
- FastAPI inference API in a multi-stage Docker image with a built-in health check
- Loads the newest versioned model at startup (and retries if none exists yet), and times every request

**Observability** (`exporter/`, `prometheus/`, `grafana/`, `alertmanager/`)
- 8 custom Prometheus metrics: model accuracy, records processed, retrain count, drift
  flag, features added/removed, data-source outages, and prediction latency (histogram)
- Provisioned Grafana dashboard
- **7 alert rules** routed to Slack, with inhibition so a full drift alert suppresses
  the weaker feature-drift alert:

| Alert | Fires when |
|---|---|
| `DataLakeUnavailable` | the data API returns 503 |
| `FeatureAdded` / `FeatureRemoved` | the schema changes |
| `DistributionDrift` / `FeatureDriftDetected` | batch statistics drift from the baseline |
| `HighResponseLatency` | p95 `/predict` latency > 1 s |
| `LowModelAccuracy` | model accuracy < 0.80 |

**CI/CD** (`.github/workflows/mlops-ci.yml`)
1. **Lint and test:** flake8 + 19 pytest unit tests (schema detection, drift detection,
   `/predict`) + an accuracy-gate check that fails the build below 0.80
2. **Build and push:** Docker image tagged `latest` and with the git SHA, pushed to Docker Hub
3. **Deploy:** SSH to EC2, swap the running container, and fail the pipeline if `/health`
   doesn't return 200

## Run it

```bash
pip install -r requirements.txt
pytest tests/ -v                      # 19 tests

cp .env.example .env                  # set API_URL and the other values
python -m ingestion.ingestion         # start collecting data
python -m model.train                 # train the first model
uvicorn serving.app:app --port 8000   # local API: /predict, /metrics, /health
```

**Monitoring stack:**

```bash
echo "https://hooks.slack.com/services/..." > alertmanager/slack_webhook   # gitignored
# set your API host in prometheus/prometheus.yml
docker compose up -d     # Prometheus :9090, Grafana :3000, Alertmanager :9093
```

**CI/CD:** lint and tests run on every push. To enable build and deploy, add
`DOCKER_USERNAME`, `DOCKER_PASSWORD`, `EC2_HOST`, `EC2_USER`, `EC2_SSH_KEY` and
`SLACK_WEBHOOK_URL` as Actions secrets, and set the repository variable
`DEPLOY_ENABLED=true`.
`deploy/deploy.sh` does the same deployment by hand.

The data API used during the course was provided by the instructor and is not
public. Point `API_URL` at any endpoint that returns JSON records with
`feature_*` columns and a `label`.

## Stack

Python · scikit-learn · FastAPI · Docker · AWS EC2 · GitHub Actions · Docker Hub ·
Prometheus · Grafana · Alertmanager · Slack · pytest
