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
