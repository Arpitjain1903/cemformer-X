
# 🚀 CemFormer-X
      Transformer-Based Decision Foundation Model for Low-Carbon Cement Production and Logistics

## 📌 Overview
      CemFormer-X is an AI-driven framework designed to optimize the Ordinary Portland Cement (OPC) manufacturing process and       its associated supply chain. By combining machine learning surrogates with decision transformers, the system balances       competing objectives: maximizing product quality, minimizing operational costs, and reducing $CO_{2}$ emissions.The       project addresses the fact that cement production is a major global source of carbon, with logistics alone contributing       nearly 10% of total industry emissions.

## 🧠 Core Research Contributions

1. Production Optimization (The Kiln)

  -  Surrogate Modeling: Utilizes XGBoost to represent complex chemistry and process behavior (1400–1500 °C).

  -  Constraint-Aware Control: Employs Pyomo for Mixed-Integer Nonlinear Programming (MINLP) to    ensure mass balance and quality standards.

  - Decision Transformers: Transitions from traditional solvers to a Transformer-based architecture that learns from historical and simulated trajectories to predict optimal kiln settings.

2. Intelligent Logistics (The Supply Chain)

  - Sensor-Driven Detection: Real-time vehicle state recognition using IMU sensors (accelerometers/gyroscopes) to bypass GPS signal limitations.

  - RL-Enhanced Order Matching: A Deep Double Q-Network (DDQN) integrated with the Hungarian Algorithm to optimize fleet utilization and reduce "deadhead" (empty) mileage.

  - Adaptive Routing: A hybrid Dijkstra/A and RL model* for routing that adapts to real-time traffic to lower fuel consumption.

## 🛠️ Tech Stack
    Component                 Technologies

     Optimization              Python, Pyomo, Gurobi/IPOPT
     
     Surrogates                XGBoost, Scikit-learnDeep 

     Learning                  PyTorch (Transformers, CNN, BiGRU)

     Reinforcement Learning    Stable Baselines3, DDQN

     Data Handling             Pandas, NumPy, Joblib

## 📊 Objectives & KPIs
The model optimizes for a Pareto Front, where trade-offs between the following metrics are explored:

  -   Minimize Operational Cost: Sum of raw materials, energy, and logistics.
    
  -   Minimize Emissions: CO₂ from calcination, fuel combustion, and transport.
    
  -   Maximize Circularity: Increasing the use of alternative raw materials and waste-derived fuels.
    
  -   Logistics KPIs: Targeted 12.4% reduction in emissions and improved order matching rate (>92%).
  

## 🚀 Getting Started
1. Generate Trajectories
Generate the synthetic experience data needed to train the Decision Transformer:

* Bash
  python src/data_gen.py

2. Train Surrogate Models
Train the XGBoost models that act as the "Virtual Factory":
* Bash
  # This script trains the quality and     emissions proxies
  python src/train_surrogates.py

3. Run Optimization
Find the optimal kiln settings for a specific production target:
* Bash
  python src/optimizer.py
   
###  📜 References
        Miao, S., et al. (2025). "Intelligent Logistics Optimization for Carbon Emission Reduction in Cement Industry: A         Sensor-Driven Dynamic Order Matching Approach".
        
        "AI-Guided Multi-Objective Optimization Framework for Ordinary Portland Cement (OPC) Supply Chain" (Internal Research)
## 📁 Repository Structure
       cemformer-x/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│ ├── raw/ # Raw sensor, production, logistics data
│ ├── processed/ # Cleaned & normalized datasets
│ ├── trajectories/ # Offline trajectories for Decision Transformer
│ └── emission_factors.yaml
│
├── baselines/
│ ├── xgboost_surrogates/
│ │ ├── train_surrogates.py
│ │ └── saved_models/
│ │ ├── quality_surrogate.pkl
│ │ └── emissions_surrogate.pkl
│ │
│ ├── pyomo_optimizer/
│ │ └── optimize_process.py
│ │
│ └── ddqn_hungarian/ # Logistics baseline (future)
│
├── models/
│ ├── decision_transformer/
│ │ ├── opc_decision_transformer.py
│ │ ├── carbon_tokens.py
│ │ └── physics_mask.py
│ │
│ ├── transformers/
│ │ └── spatio_temporal_encoder.py
│ │
│ └── __init__.py
│
├── training/
│ ├── build_trajectories.py
│ ├── train_dt.py
│ └── losses.py
│
├── evaluation/
│ ├── evaluate_baselines.py
│ ├── pareto_analysis.py
│ └── robustness_tests.py
│
├── experiments/
│ ├── exp_01_baseline.yaml
│ ├── exp_02_cemformer.yaml
│ └── logs/
│
├── notebooks/
│ └── sanity_checks.ipynb
│
└── results/
├── tables/
└── figures/