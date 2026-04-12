# 🚀 CemFormer-X

> **A Transformer-Based Decision Foundation Model for Low-Carbon Cement Production and Logistics**
---

## 📌 Overview

**CemFormer-X** is an AI-driven framework designed to optimize the Ordinary Portland Cement (OPC) manufacturing process and its associated supply chain. By combining machine learning surrogates with decision transformers, the system balances competing objectives:

- **Maximizing** product quality
- **Minimizing** operational costs
- **Reducing** $CO_{2}$ emissions

The project addresses the fact that cement production is a major global source of carbon, with logistics alone contributing nearly 10% of total industry emissions.

---

## 🧠 Core Research Contributions

### 1. Production Optimization (The Kiln)
- **Surrogate Modeling**: Utilizes XGBoost to represent complex chemistry and process behavior (1400–1500 °C).
- **Constraint-Aware Control**: Employs Pyomo for Mixed-Integer Nonlinear Programming (MINLP) to ensure mass balance and quality standards.
- **Decision Transformers**: Transitions from traditional solvers to a Transformer-based architecture that learns from historical and simulated trajectories to predict optimal kiln settings.

### 2. Intelligent Logistics (The Supply Chain)
- **Sensor-Driven Detection**: Real-time vehicle state recognition using IMU sensors (accelerometers/gyroscopes) to bypass GPS signal limitations.
- **RL-Enhanced Order Matching**: A Deep Double Q-Network (DDQN) integrated with the Hungarian Algorithm to optimize fleet utilization and reduce "deadhead" (empty) mileage.
- **Adaptive Routing**: A hybrid routing model that adapts to real-time traffic to lower fuel consumption.

---

## 🛠️ Tech Stack

| Component | Technologies |
| :--- | :--- |
| **Optimization** | Python, Pyomo, Gurobi/IPOPT |
| **Surrogates** | XGBoost, Scikit-learn |
| **Deep Learning** | PyTorch (Decision Transformers, CNN, BiGRU) |
| **Reinforcement Learning**| Stable Baselines3, DDQN |
| **Data Handling** | Pandas, NumPy, Joblib |
| **Dashboard UI** | Streamlit |

---

## 📊 Objectives & KPIs

The model optimizes for a Pareto Front, exploring trade-offs between:
- **Operational Cost**: Raw materials, energy, and logistics.
- **Emissions**: CO₂ from calcination, fuel combustion, and transport.
- **Circularity**: Increasing the use of alternative raw materials and waste-derived fuels.
- **Logistics Improvements**: Targeted 12.4% reduction in emissions and an improved order matching rate (>92%).

---

## 🚀 Getting Started

First, install the required dependencies:

```bash
pip install -r requirements.txt
```

To explore **CemFormer-X** locally, you can use the interactive Streamlit dashboards:

```bash
# Launch the main interactive unified dashboard
streamlit run unified_dashboard.py
```

### Alternatively, interact with the modular dashboards:
```bash
# Launch generic Dashboard UI
streamlit run Dashboard/streamlit_app.py
```

### Run Specific Subsystems and Pipelines (CLI Tools):
- **Generate Data / Trajectories:** 
  ```bash
  python training/build_trajectories.py
  ```
- **Evaluate Baselines & Papers:** 
  ```bash
  python evaluation/generate_paper_graphs.py
  ```

---

## � Repository Structure

```text
cemformer-x/
│
├── Dashboard/                 # Modular Streamlit dashboard apps and layouts
├── ai_explainability/         # XAI modules (e.g., xai_module.py) for model transparency
├── analytics/                 # Bottleneck detectors and analytics utilities
├── baselines/                 # Baseline models (XGBoost, DDQN with Hungarian algorithm)
├── data/                      # Trajectories, datasets, and emission factors
├── evaluation/                # Scripts to generate paper graphs and logistics tests
├── explainability/            # Additional interpretability UI logic
├── integration/               # Supply chain and kiln bridges (supply_chain_bridge.py)
├── models/                    # Decision Transformer architecture and logistics RL
├── results/                   # Generated evaluation results (graphs, logs)
├── safety/                    # Safety checks & alerts for operations (safety_alerts.py)
├── training/                  # Scripts for building trajectories and adding data
│
├── constants.py               # Shared application constants
├── requirements.txt           # Project dependencies
├── simple_figure.py           # Quick visualization tool
├── unified_dashboard.py       # Main entry point for the Streamlit web-app
└── README.md                  # Project documentation (You are here!)
```

---

## 📜 References

1. Miao, S., et al. (2025). *"Intelligent Logistics Optimization for Carbon Emission Reduction in Cement Industry: A Sensor-Driven Dynamic Order Matching Approach"*.
2. *"AI-Guided Multi-Objective Optimization Framework for Ordinary Portland Cement (OPC) Supply Chain"* (Internal Research Publication).