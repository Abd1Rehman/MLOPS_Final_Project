# MLOps Health Project: Federated Learning with Drift Detection

This project demonstrates an **end-to-end MLOps system** for health risk prediction using multiple data sources, including **wearable devices, air quality sensors, and weather data**, trained with **Federated Learning (FL)**. The system also includes **data drift simulation, monitoring, and a dashboard for visualization**.

---

## 🚀 Project Overview

* **Goal:** Predict health risks (e.g., pollution-related illness) in real-time while keeping data distributed across multiple nodes (hospitals, cities, devices).
* **Key Components:**

  * **Data Simulation & Drift:** Create drifted versions of datasets for realistic testing.
  * **Federated Learning:** Train models on distributed nodes without centralizing data.
  * **CI/CD Workflow:** Automated tests and dependency management using **GitHub Actions**.
  * **Monitoring & Visualization:** MLflow tracking and Streamlit dashboard for insights.

---

## 📂 Folder Structure

```
mlops_health_project/
│
├─ data/                 # Original datasets
├─ data_drifted/         # Drifted datasets
├─ drift_logs/           # Drift detection logs
├─ models/               # Trained models
├─ mlruns/               # MLflow experiment logs
├─ src/                  # Source code (server, client, drift simulation)
├─ dashboard/            # Streamlit dashboard
├─ .github/workflows/    # GitHub Actions CI/CD workflow
├─ Dockerfile
├─ docker-compose.yml
└─ README.md
```

---

## ⚙️ Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Abd1Rehman/MLOPS_Final_Project.git
cd MLOPS_Final_Project
```

### 2. Create Virtual Environment

```bash
python -m venv mlops_fl
source mlops_fl/bin/activate      # Linux/Mac
mlops_fl\Scripts\activate         # Windows
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run Docker Compose (Local Demo)

```bash
docker-compose up --build
```

* **Server:** [http://localhost:8081](http://localhost:8081)
* **MLflow UI:** [http://localhost:5000](http://localhost:5000)
* **Dashboard:** [http://localhost:8501](http://localhost:8501)

---

## 🧪 Data Drift Simulation

Run the script to generate drifted datasets:

```bash
python src/simulate_drift.py
```

* Drifted datasets are saved in `data_drifted/`.

---

## 📈 Visualization

* Drift detection logs are in `drift_logs/`.
* Use the visualization script:

```bash
python src/visualize_drift.py
```

* Outputs charts in `drift_analysis.png`.

---

## ⚙️ CI/CD Workflow (GitHub Actions)

* Workflow located in `.github/workflows/ci.yml`.
* Automatically runs on **push to main branch**:

  * Installs dependencies
  * Runs unit tests / scripts (can be extended)
* Demo steps:

  1. Edit a file (e.g., `README.md`) and push.
  2. Open **Actions tab** on GitHub to see workflow run.
  3. Successful run → ✅ shows your CI/CD implementation.

---

## 📌 Notes

* This project is designed for **local demonstration**.
* The workflow can be extended to automatically build Docker images or deploy models.
* All datasets are **simulated or open-source**.

---

## 👨‍💻 Authors

* Abdul Rehman

---

## 📄 References

* Federated Learning concepts: [https://federated.ai](https://federated.ai)
* MLflow documentation: [https://mlflow.org/docs/latest/index.html](https://mlflow.org/docs/latest/index.html)
* Docker & Docker Compose: [https://docs.docker.com/](https://docs.docker.com/)
