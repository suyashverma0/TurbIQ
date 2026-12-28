# AGENTS.md — Project Engineering Rules

## 1. Architecture & Coding Standards
- Follow an Insurix-inspired modular architecture (`src/components`, `src/configuration`, `src/constants`, `src/data_access`, `src/entity`, `src/exception`, `src/logger`, `src/local_storage`, `src/pipeline`, `src/utils`).
- Use Python type hints, modular functions/classes, structured logging, custom exceptions, and configuration-driven pipelines (`config/*.yaml`).
- Keep raw dataset files unmodified in `data/raw/CMAPSSData/`.

## 2. Strictly Excluded Technologies
Do NOT introduce, import, or add as optional dependencies:
- AWS, Amazon S3, Amazon ECR, Amazon EC2, AWS SDK (`boto3`, `botocore`), or AWS credentials
- Prometheus, Grafana, Evidently
- Production monitoring or drift detection
- Streamlit

## 3. Data Integrity & Leakage Prevention
- Never invent or hardcode dataset statistics; derive all counts, dimensions, and metrics from actual files.
- Split training data by `unit_number` (engine-wise), never random row-level splits.
- Keep official `test_FD00X.txt` and `RUL_FD00X.txt` separate; never use official test labels during training or feature engineering.
- Fit all scalers/transformers strictly on training data.
- Support optional RUL capping (`cap_rul`) only through explicit configuration in `config/model.yaml`.

## 4. Security & Secrets
- Never hardcode MongoDB Atlas credentials, URIs, or passwords in code, notebooks, configs, or tests.
- Never commit `.env`. Only `.env.example` with placeholders may be tracked.
- Never print full MongoDB connection URIs or secrets in logs or terminal output.
- Do not connect to MongoDB Atlas until credentials are explicitly provided and authorized by the user.

## 5. Testing & Reproducibility
- Use `pytest` for all unit and integration tests.
- Ordinary unit tests must run without requiring live MongoDB Atlas credentials (use mocks/isolated dependencies).
- Generate DVC metadata and MLflow runs via their actual CLI/API commands, never fake files.
- Work strictly phase by phase and obtain user approval before advancing to the next phase.
