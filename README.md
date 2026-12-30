# NASA Turbofan Engine Predictive Maintenance

End-to-end Machine Learning engineering system for predicting Remaining Useful Life (RUL) on the **NASA C-MAPSS** (Commercial Modular Aero-Propulsion System Simulation) simulated turbofan engine degradation dataset.

> **Dataset Notice:** NASA C-MAPSS is a simulated engine degradation dataset (`FD001`–`FD004`) containing engine unit identifiers, operational cycles, 3 operational settings, and 21 sensor measurements (26 columns total).

## Architecture Overview

The project follows a modular, configuration-driven ML engineering structure:
- `config/`: YAML schemas, model hyperparameters, and database settings.
- `src/components/`: Ingestion, validation, transformation, feature engineering, model training, evaluation, and local pushing.
- `src/configuration/`: MongoDB Atlas and MLflow connection managers.
- `src/data_access/`: Idempotent MongoDB Atlas data access layer.
- `src/entity/`: Typed configuration, artifact, and estimator dataclasses.
- `src/pipeline/`: Reproducible training and prediction pipelines.
- `src/local_storage/`: Local model and preprocessing artifact storage.
- `app.py`, `templates/`, `static/`: FastAPI backend and HTML/CSS/JS dashboard.
- `tests/`: Pytest unit and integration test suites.

## Local Setup

1. Create and activate a Python virtual environment (Python 3.10+):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   ```
2. Install dependencies and the local package:
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```
3. Copy environment template:
   ```bash
   copy .env.example .env
   ```

## MongoDB Atlas Setup & Data Architecture

MongoDB Atlas integration is configured via environment variables and `config/database.yaml`.

### 1. Atlas Cluster, User & Network Setup
1. **Cluster**: `nasacluster.c42iihc.mongodb.net` (Free Tier M0, 512 MB storage limit).
2. **Database User**: `suyashv560_db_user` with `readWrite` privileges on `nasa_predictive_maintenance`.
3. **Network Access**: Add your current IP address (or deployment IP) in Atlas *Security -> Network Access -> IP Access List*.
4. **Local `.env` Configuration** (never commit `.env`; `.gitignore` excludes it):
   ```env
   MONGO_URI=mongodb+srv://suyashv560_db_user:<password>@nasacluster.c42iihc.mongodb.net/?retryWrites=true&w=majority
   MONGO_DATABASE=nasa_predictive_maintenance
   ```

### 2. Connection Testing
Verify connectivity safely without printing the URI or credentials:
```bash
python -c "from src.configuration.mongo_db_connection import MongoDBClient; c = MongoDBClient(); c.connect(); print(c.get_storage_stats()); c.close()"
```

### 3. Database & Collection Schema (`nasa_predictive_maintenance`)
- **`engine_readings`**: Cycle-level records with fields `subset`, `split` (`train`/`test`), `unit_number`, `cycle`, `operating_setting_1`..`3`, and `sensor_1`..`21`.
  - Unique compound index: `(subset, split, unit_number, cycle)`.
- **`engine_metadata`**: Per-engine summary (`subset`, `split`, `unit_number`, `total_cycles`, `min_cycle`, `max_cycle`).
  - Unique compound index: `(subset, split, unit_number)`.
- **`test_rul_labels`**: Official test RUL labels (`subset`, `unit_number`, `rul`).
  - Unique compound index: `(subset, unit_number)`.
- **`prediction_history`**: Reserved for FastAPI prediction logs in later phases.

### 4. Dataset Ingestion Workflow & Storage Limits
- Ingestion is idempotent using batched `bulk_write` upserts (`$setOnInsert`, batch size `1000`).
- Use `notebook/02_mongodb_data_ingestion.ipynb` or `DataIngestion().ingest_subset_to_mongodb("FD001")`, starting with `FD001` before `FD002`–`FD004`.
- **Estimated Atlas Free Tier Footprint** (BSON + compound unique indexes vs. 512 MB limit):
  - `FD001` (33,727 readings): ~24.53 MB
  - `FD002` (87,750 readings): ~63.82 MB
  - `FD003` (41,316 readings): ~30.03 MB
  - `FD004` (102,463 readings): ~74.48 MB
  - **Combined (`FD001`–`FD004`)**: ~192.86 MB (fits within 512 MB, and `dbStats` is checked automatically prior to upload).

## Development Phases

This repository is built strictly phase by phase:
- **Phase 1**: Project setup, directory structure, environment, and documentation.
- **Phase 2**: Dataset inspection, extraction, and verification.
- **Phase 3**: DVC initialization and dataset versioning.
- **Phase 4–5**: MongoDB Atlas preparation, ingestion notebook, and verified upload.
- **Phase 6–10**: Validation, transformation, feature engineering, Traditional ML & PyTorch LSTM training, and MLflow evaluation.
- **Phase 11–14**: Local model storage, FastAPI + frontend, Pytest suite, and Docker/CI/CD.

## DVC Data Versioning & Reproducibility

Raw datasets in `data/raw/CMAPSSData/` are tracked with DVC (not committed directly to Git) and backed by a local DVC remote (`local_remote` -> `.dvc_remote`).

Common DVC workflows:
- **Track new or updated data**:
  ```bash
  python -m dvc add data/raw/CMAPSSData
  git add data/raw/CMAPSSData.dvc data/raw/.gitignore
  ```
- **Push data to the configured remote**:
  ```bash
  python -m dvc push
  ```
- **Pull data from the configured remote**:
  ```bash
  python -m dvc pull
  ```
- **Restore workspace data to match a Git commit**:
  ```bash
  python -m dvc checkout
  ```
- **Reproduce pipeline stages (`dvc.yaml` -> `dvc.lock`)**:
  ```bash
  python -m dvc repro
  ```

## Docker & CI/CD

### Run Locally with Docker Compose
Ensure `.env` exists locally (never baked into the image) and `artifacts/models/FD001/production/` contains a trained model bundle:
```bash
docker compose up --build
```
The FastAPI dashboard and API will be available at `http://localhost:8000`.

### GitHub Actions Workflows
- [`.github/workflows/ci.yaml`](.github/workflows/ci.yaml): Runs static compilation (`compileall`) and isolated unit tests on push/PR to `main`.
- [`.github/workflows/docker.yaml`](.github/workflows/docker.yaml): Builds and publishes the Docker image to Docker Hub **only after CI succeeds**, using repository secrets `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`.
