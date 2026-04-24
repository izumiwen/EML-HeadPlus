# EML-Head++: Robust ML Pipeline for Stability Research

[![CI](https://github.com/izumiwen/EML-HeadPP/actions/workflows/ci.yml/badge.svg)](https://github.com/izumiwen/EML-HeadPP/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

Research framework for **Exponential-Logarithmic (EML)** stability experiments, designed with production-grade ML design patterns.

---

## 🚀 Overview

This repository provides a scalable and modular environment for comparing EML variants against state-of-the-art baselines like **KAN** and **PySR**. By refactoring research code into a structured **Pipeline**, we ensure reproducibility, extensibility, and MLOps readiness.

### Core Objectives
- **Stability Analysis**: Evaluate EML-Raw, PosOnly, Stable, and Anneal variants.
- **Symbolic Regression**: Benchmark against traditional Symbolic Regression (PySR) and Kolmogorov-Arnold Networks (KAN).
- **Automated Experimentation**: Drive large-scale sweeps via YAML configuration.

---

## 🏗️ Architecture & Design Patterns

We adhere to the best practices outlined in [ML Design Patterns](https://github.com/msaroufim/ml-design-patterns) to ensure code quality:

### 1. Pipeline Pattern
The experiment workflow is strictly decoupled into independent stages:
`Data Preparation` → `Model Strategy Initialization` → `Orchestrated Training` → `Evaluation & Artifact Export`.
- **Location**: `src/eml_head/pipeline.py`

### 2. Strategy Pattern
Model architectures and optimization logic are interchangeable. You can switch between `EML`, `KAN`, or `MLP` by simply changing the `configs/*.yaml` without touching the training core.
- **Location**: `src/eml_head/models/`

### 3. Observer/Callback Pattern
Infrastructure concerns like logging, early stopping, and checkpointing are handled via callbacks. This keeps the `trainer` logic clean and focused on mathematics.
- **Location**: `src/eml_head/callbacks/`

---

## 📂 Repository Structure

```text
.
├── configs/            # YAML configurations for all experiments
├── src/eml_head/       # Core source code
│   ├── pipeline.py     # High-level Pipeline Controller
│   ├── models/         # Model Strategies (EML, KAN, MLP)
│   ├── trainer/        # Optimization and training loops
│   ├── data/           # Data generation and preprocessing
│   └── callbacks/      # Observers for metrics and artifacts
├── data/               # Local data storage (Managed by DVC)
├── models/             # Trained weights and artifacts (Managed by DVC)
├── tests/              # Unit and integration tests
├── .github/workflows/  # CI/CD pipelines
├── pyproject.toml      # Project metadata and dependencies
└── README.md
```

---

## 🛠️ Getting Started (Local Environment)

### Prerequisites
- Python 3.11+
- [Optional] Julia (for PySR baseline support)

### Installation
```bash
# Clone the repository
git clone https://github.com/izumiwen/EML-HeadPP.git
cd EML-HeadPP

# Setup virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -e .
```

### Running Experiments
We provide a `configs/template.yaml` for you to define custom hyper-parameters. Copy it and customize it:
```bash
cp configs/template.yaml configs/my_experiment.yaml
```

Execute a single run based on your config:
```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)/src
python -m eml_head.cli run --config configs/my_experiment.yaml
```

Run a multi-seed sweep across variants:
```bash
python -m eml_head.cli sweep --config configs/my_experiment.yaml
```

---

## 🐳 Getting Started (Docker)

For a fully reproducible, isolated sandbox environment that includes Julia and all Python dependencies, you can use Docker.

### 1. Build the Image
This will install all system dependencies and "warm-up" PySR by downloading the necessary Julia packages.
```bash
docker build -t eml-head:latest .
```

### 2. Run a Quick Test
Launch an ephemeral container to test the basic ML pipeline:
```bash
docker run --rm eml-head:latest
```

### 3. Run Experiments with Local Artifacts
To save your experimental data (`runs/`, `notes/`) onto your host machine while using the Docker environment to process it:
```bash
mkdir -p runs notes
docker run --rm \
    -v $(pwd)/runs:/app/runs \
    -v $(pwd)/notes:/app/notes \
    eml-head:latest \
    python3 -m eml_head.cli sweep --config configs/template.yaml
```

---

## 📈 MLOps Integration

- **DVC (Data Version Control)**: We use DVC to track large datasets and model weights, keeping our Git history lightweight.
- **GitHub Actions**: 
  - **CI**: Automated linting and testing on every PR.
  - **CML (Continuous Machine Learning)**: [In Progress] Automated report generation in PR comments.
- **Experiment Tracking**: Integrated support for local `metrics.json` tracking, with easy hooks for **MLflow** or **W&B** via the Callback system.

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
