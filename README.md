# G113 - Metro Station Crowd Prediction (MP011)

## Project Information

- Course: SCSE3040 - MLOps
- Problem ID: MP011
- Group ID: G113
- Problem: Metro Station Crowd Prediction - Lucknow

## Group Members

| Enrolment Number | Name |
|---|---|
| S24CSEU0166 | Vanshika |
| S24CSEU0174 | Vedanshi Mishra |
| S24CSEU0117 | Aviral Srivastava |
| S24CSEU0187 | Vishesh Gautam |

## Project Overview

This project develops an MLOps pipeline for predicting metro station crowd levels using the provided MP011 dataset.

## Repository Structure

- data/raw/ - Raw dataset files and DVC tracking files
- src/mp011/ - Project source code
- reports/findings.yaml - Dataset investigation findings and project results
- tests/ - Automated tests
- app/ - API application
- models/ - Model-related files
- predictions/ - Generated predictions
- k8s/ - Kubernetes deployment configuration
- .github/workflows/ - GitHub Actions workflows

## Dataset

The project uses the group-provided MP011 dataset. The raw training and later datasets are tracked using DVC.

## Team

Group G113 - Bennett University

## Quickstart & Reproducibility

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Obtain Datasets

`train.csv` and `later.csv` are tracked by DVC (`data/raw/train.csv.dvc`, `data/raw/later.csv.dvc`) and are not committed to Git.

- Place the original `train.csv` and `later.csv` from your group's MP011 zip into `data/raw/` (or run `dvc pull` if a DVC remote is configured).
- Never open and resave the CSVs in Excel (that changes their file hash).

### 3. Run Stage 1 Data Validation

```bash
python -m mp011.validate_data
```

On Windows PowerShell, if `src` is not installed as a package:

```powershell
$env:PYTHONPATH="src"; python -m mp011.validate_data
```

### 4. Train Models & Register Champion (Stage 2)

```bash
python -m mp011.train --params params.yaml
```

This reads `params.yaml`, cleans `data/raw/train.csv`, trains 3 CPU-compatible models (`Ridge`, `RandomForestRegressor`, `HistGradientBoostingRegressor`), logs runs (including `data_sha256` and `val_mae`) to `sqlite:///mlflow.db`, registers the best model with alias `champion`, exports `models/model.joblib`, and updates `reports/findings.yaml`.

Stage 4 keeps v1 in `models/model_v1.joblib`; `models/model.joblib` is v2, the champion loaded by the API.

### 5. View MLflow Experiments

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 6. Load the Champion Model

```python
from mp011.predict import load_joblib_model, load_champion_from_mlflow

# From local artifact:
model = load_joblib_model("models/model.joblib")

# Or from MLflow Model Registry:
model = load_champion_from_mlflow()
```

### 7. Run Automated Tests

```bash
pytest -v
```

### 8. Running in Google Colab (Optional)

1. Clone the repository in Colab and `cd G113-MP011-MLOps`.
2. Install dependencies: `!pip install -r requirements.txt`.
3. Upload the original `train.csv` and `later.csv` to `data/raw/`.
4. Run training: `!PYTHONPATH=src python -m mp011.train --params params.yaml`.
5. Run tests: `!pytest -v`.
6. Download `mlflow.db`, `models/model.joblib`, and `reports/findings.yaml` back into your local repository before committing.

## Stage 3: Model Deployment and MLOps

### 1. FastAPI Application

A REST API was developed using FastAPI to serve metro crowd predictions.

**Endpoints:**
- `GET /health` – Checks whether the API is running.
- `POST /predict` – Accepts input features and returns the predicted metro station crowd level.

The prediction endpoint integrates with the Stage 2 prediction pipeline through `predict_records()` and uses the trained model artifact.

Input validation is implemented using Pydantic.

### 2. Logging and Error Handling

- JSON-formatted application logs are generated.
- Prediction success and failure events are logged.
- Logs are written to standard output for container monitoring.

### 3. Docker Deployment

A Docker image was created to package the FastAPI application, dependencies, source code, and trained model.

**Docker image:** `mp011-api:1.0`

The application runs inside a container on port `8000`.

### 4. Kubernetes Deployment

The application was deployed using Kubernetes.

- Deployment name: `mp011-api`
- Number of replicas: 4
- Service name: `mp011-svc`
- Service type: ClusterIP
- Container port: `8000`
- Readiness and liveness probes: `/health`

All four application pods reached the Running and Ready state.

### 5. Continuous Integration (GitHub Actions)

A GitHub Actions workflow was configured to automatically run tests whenever changes are pushed to the `main` branch.

The workflow:
1. Checks out the repository.
2. Sets up Python 3.12.
3. Installs project dependencies.
4. Executes the test suite using pytest.

The latest GitHub Actions workflow completed successfully.

### 6. Testing and Validation

The following checks were performed:

- API health endpoint tested successfully.
- Prediction endpoint tested successfully.
- Docker image built and container executed successfully.
- Kubernetes deployment and service applied successfully.
- All four Kubernetes pods reached Ready status.
- Kubernetes service tested using port forwarding.
- Automated test suite: **12 tests passed**.
- GitHub Actions CI workflow: **Passed**.

### Stage 3 Outcome

The Metro Station Crowd Prediction project was integrated with the Stage 2 prediction pipeline and deployed through a FastAPI application packaged using Docker and orchestrated using Kubernetes. Automated testing and continuous integration were also configured using GitHub Actions.

## Stage 4: Monitoring, Retraining, and Final Prediction

Run the complete Stage 4 workflow with:

```bash
python -m mp011.monitor --params params.yaml
```

The workflow computes 10-bin PSI for every numeric model feature, measures v1 MAE separately by metro line, retrains v2 on cleaned training data plus the first 70% of `later.csv`, compares both models on the final 30%, and applies the 15% promotion rule. The workflow updates `reports/findings.yaml`, registers v2 in MLflow, and writes `predictions/holdout_predictions.csv`.

### Stage 4 Results

| Check | Result |
|---|---|
| Most drifted column (PSI, 10 bins) | `rain_mm` (PSI 6.76; all other columns < 0.08) |
| v1 MAE on `later.csv` by line | Blue 269.3, Red 296.9, **Yellow 577.6** |
| Worst-served group | `Yellow Line` |
| v1 MAE on last 30% of `later.csv` | 375.08 |
| v2 MAE on last 30% of `later.csv` | 313.21 (16.5% lower) |
| Promotion rule (v2 at least 15% lower) | Met: **v2 promoted** to `@champion` (registry version 2) |
| Holdout predictions | `predictions/holdout_predictions.csv`, 250 rows, from v2 |

Note: the Stage 2 runs (`train.py`) were produced in Google Colab and the Stage 4 `v2_retrain` run (`monitor.py`) on a local Windows machine. The experiment's artifact location stored in `mlflow.db` is `/content/G113-MP011-MLOps/mlruns/1`, so logging new runs needs that path to be writable (as in Colab), or a fresh database.
