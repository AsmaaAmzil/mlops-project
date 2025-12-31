# Distributed PyTorch Training with DVC & Kubeflow

This project is a complete, runnable example of the assignment:

**“Distributed PyTorch Model Training with DVC & Kubeflow (DVC + Elastic Training + CPU-mode testing)”**

In plain language:

- **We download and prepare a dataset** (CIFAR-10).
- **We train a neural network model** using multiple CPU processes (distributed training).
- **We evaluate the model** and generate easy-to-read results (metrics + a confusion matrix).
- **We orchestrate the whole workflow in Kubeflow** so it runs as a repeatable pipeline.
- **We version data and results with DVC** so experiments can be reproduced.

---

## 1) Assignment goals (what you can demonstrate)

- **Distributed training on CPU**: Training runs with multiple processes using PyTorch Distributed (backend: `gloo`).
- **DVC versioning**: Data and outputs can be tracked and reproduced.
- **Kubeflow orchestration**: A Kubeflow Pipeline runs `prepare -> train -> evaluate`.
- **“Elastic” training (clarified)**: In this project, *elastic* means **job-level resiliency** via **Kubeflow step retries** (if a step fails, Kubeflow can re-run it). This is **not** “dynamic cluster membership” elastic training.
- **CPU-mode testing**: Everything is designed to run locally on a CPU-only machine.

---

## 2) High-level architecture (simple explanation)

Think of the project as a simple factory line with three stations.

Diagram in words:

1. **Prepare Data**
   - Downloads CIFAR-10 and saves prepared dataset files.
2. **Train Model (distributed on CPU)**
   - Starts multiple CPU processes that collaborate to train one model faster.
   - Saves a trained model checkpoint.
3. **Evaluate Model**
   - Loads the trained model.
   - Produces results (metrics + confusion matrix image).

Where things run:

- **Local mode**: you run scripts from your terminal.
- **Kubeflow mode**: Kubeflow runs the same steps inside Kubernetes as a pipeline.

---

## 3) What each technology does (and why we use it)

- **PyTorch (distributed training)**
  - PyTorch trains the neural network.
  - “Distributed” means training uses **more than one process** (even on CPU) to speed up and to match real-world training patterns.

- **DVC (data and experiment versioning)**
  - DVC tracks large files (datasets, models, metrics) without committing them directly to Git.
  - It makes experiments reproducible: you can return to an older version of data/model outputs.

- **Kubeflow Pipelines (orchestration)**
  - Kubeflow turns your workflow into a **repeatable pipeline** with clear steps.
  - You can run it again with different parameters and see logs per step.

- **“Elastic” training in this project (important clarification)**
  - Some people use “elastic training” to mean that workers can join/leave while training continues.
  - In *this assignment implementation*, we interpret “elastic” as **job-level resiliency**:
    - if a step fails (e.g., temporary network issue), **Kubeflow can retry the step**.
    - the workflow is resilient and repeatable, even if a single run fails.

- **CPU-only mode (local testing)**
  - Everything is configured to run without GPUs.
  - This makes the project runnable on a standard laptop/desktop.

---

## 4) Step-by-step execution flow (from data to results)

When you run the project (locally or in Kubeflow), the flow is:

1. **Prepare data**
   - CIFAR-10 is downloaded.
   - Train/validation/test splits are created.
2. **Train model (distributed CPU)**
   - Multiple CPU worker processes collaborate to train the model.
   - The best model is saved as a checkpoint.
3. **Evaluate**
   - The saved model is loaded.
   - A JSON metrics file and a confusion matrix image are produced.

---

## 5) Run locally (Windows / CPU)

### 5.1 Prerequisites

- Python 3.10+ recommended (CPU)
- Git
- (Optional) DVC installed via `requirements.txt`

### 5.2 Setup

```powershell
python -m venv .venv
.
.\.venv\Scripts\Activate

# IMPORTANT: upgrade pip using the venv python
python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

### 5.3 Train on CPU (single process)

```powershell
python -m src.training.train --config config/params.yaml --cpu --world-size 1
```

### 5.4 Train on CPU (distributed: multiple processes)

This is the “distributed PyTorch” part of the assignment.

```powershell
python -m src.training.train --config config/params.yaml --cpu --world-size 2 --dist-backend gloo
```

Optional overrides (supported by `train.py`):

```powershell
python -m src.training.train --config config/params.yaml --cpu --num-epochs 2 --batch-size 64 --checkpoint-dir checkpoints
```

### 5.5 Evaluate

```powershell
python -m src.training.evaluate --config config/params.yaml --model-path checkpoints/model_best.pth --output-dir output
```

### 5.6 Run tests

```powershell
python -m pip install pytest
pytest -v
```

---

## 6) DVC: versioning data and results

### 6.1 What DVC tracks here

- **Data** (optional): raw/processed datasets
- **Model checkpoints**: `checkpoints/`
- **Evaluation outputs**: `output/`

### 6.2 Configure the DVC remote (local folder remote)

This repository is set up to work well on Windows using a local folder remote, for example:

- `file:///C:/Users/admin/CascadeProjects/dvc-storage`

Commands:

```powershell
dvc init
dvc remote add -d local file:///C:/Users/admin/CascadeProjects/dvc-storage
```

If your project already has DVC initialized, you can just verify:

```powershell
dvc remote list
```

### 6.3 Run the DVC pipeline

The repo includes a minimal `dvc.yaml` aligned to the scripts.

Run:

```powershell
dvc repro
```

Push tracked outputs to the remote:

```powershell
dvc push
```

---

## 7) Run on Kubeflow (pipeline orchestration)

### 7.1 Prerequisites

- A Kubernetes cluster (local: Minikube)
- Kubeflow Pipelines installed
- `kubectl` configured for your cluster

### 7.2 Build the Docker image for Kubeflow

For local Minikube builds (so the cluster can use the image without pushing to Docker Hub), run:

```powershell
minikube -p minikube docker-env --shell powershell | Invoke-Expression
docker build -t windsurf-training:latest .
```

### 7.3 Compile the Kubeflow pipeline

```powershell
python kubeflow-pipeline.py
```

This generates:

- `pytorch_training_pipeline.yaml`

### 7.4 Open the Kubeflow UI

```powershell
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8080:80
```

Open in your browser:

- `http://localhost:8080`

### 7.5 Upload and run

In the Kubeflow UI:

1. Go to **Pipelines**
2. Click **Upload pipeline** and select `pytorch_training_pipeline.yaml`
3. Click **Create run**
4. Start the run

### 7.6 “Elastic” behavior in Kubeflow (step retries)

If a step fails, you can:

- re-run the pipeline, or
- configure retries so Kubeflow automatically retries failed steps.

That retry behavior is what this project uses to satisfy “elastic” as **resilient job execution**.

---

## 8) Expected outputs (what you should see)

After a successful run:

- **Trained model checkpoint**
  - Local: `checkpoints/model_best.pth`
  - Kubeflow: produced inside the training step container at the configured output path.

- **Training metrics**
  - Local: JSON metrics/logs depending on configuration
  - Kubeflow: the training step writes a `training_metrics.json` file in the model output directory.

- **Evaluation results**
  - `output/evaluation_metrics.json` (human-readable JSON)
  - `output/confusion_matrix.png` (image)

In Kubeflow, you can view logs for each step in the UI.

---

## 9) How to reproduce (quick checklist)

1. Create venv and install dependencies.
2. Run local training (`--world-size 2 --cpu`) to demonstrate distributed CPU training.
3. Run evaluation to generate metrics and confusion matrix.
4. (Optional) Run `dvc repro` and `dvc push` to demonstrate versioning.
5. Compile pipeline (`python kubeflow-pipeline.py`), upload YAML, run in Kubeflow.
6. Save screenshots/logs from the Kubeflow run.

---

## 10) Troubleshooting (common issues)

### 10.1 Pip upgrade error (Windows)

If you see:

> To modify pip, please run: ...\.venv\Scripts\python.exe -m pip install --upgrade pip

Always run:

```powershell
python -m pip install --upgrade pip
```

### 10.2 Python 3.13 dependency issues

Your install logs show `cp313` wheels and failures like:

- `No matching distribution found for torch-optimizer>=0.9.0`
- Some packages require Python `<3.13`

Recommended fix:

- Use **Python 3.10 or 3.11** for best PyTorch ecosystem compatibility.

Create a venv using that Python version, then reinstall.

Also: in many repos, `torch-optimizer` is optional. If you do not need it, you can remove it from `requirements.txt` or pin to a version that supports your Python.

---

## Project structure (where to look)

```
.
├── config/                  # Configuration files
│   ├── params.yaml          # Training parameters
│   └── k8s/                 # Kubernetes manifests
├── data/                    # Data directory (tracked by DVC)
│   ├── raw/                 # Raw data files
│   └── processed/           # Processed data
├── models/                  # Model checkpoints
├── notebooks/               # Jupyter notebooks
├── src/                     # Source code
│   ├── data/                # Data loading and processing
│   ├── models/              # Model definitions
│   ├── training/            # Training scripts
│   ├── utils/               # Utility functions
│   └── __init__.py
├── tests/                   # Test files
├── .dvc/                    # DVC configuration
├── .gitignore
├── dvc.yaml                # DVC pipeline definition
├── requirements.txt         # Python dependencies
└── setup.py                # Package setup
```

## License

This project is licensed under the MIT License.