# CemFormer-X Dataset Summary
> Generated: March 2026 | Workspace: `d:/arpit/cemformer/data`

---

## 1. Directory Structure

```
data/
├── emission_factors.yaml
├── trajectories/
│   ├── factory_trajectories_train.csv   (1752 rows, ~788 KB)
│   ├── factory_trajectories_test.csv    (377 rows, ~169 KB)
│   ├── factory_trajectories_val.csv     (377 rows, ~169 KB)
│   ├── all_predictions.csv
│   ├── refined_predictions.csv
│   ├── feature_importance.csv
│   ├── fleet_data.csv
│   ├── locations.csv
│   ├── orders_data.csv
│   ├── baseline_metrics.json
│   ├── model_chemistry.json
│   ├── model_emissions.json              (~992 KB)
│   ├── features.pkl
│   ├── distance_matrix.npy
│   ├── data_frame.py
│   ├── phase_1_3_report.txt
│   └── phase_1_4_validation_report.txt
```

---

## 2. File-by-File Analysis

### 2.1 `emission_factors.yaml`
Carbon emission factors for **India 2026 Standards**.

| Category | Key Factors |
|----------|-------------|
| `kiln_process` | Clinker CO2: 0.5100 tCO2/t; Limestone: 0.4400; Coal: 2.4200 |
| `logistics_scope_3` | Diesel: 2.7 kg CO2/L; Truck (avg): 0.85 km/L; Rail: 0.035 tCO2/tkm |
| `electricity_grid` | Grid intensity: 0.82 kgCO2/kWh (India 2026) |

---

### 2.2 Factory Trajectory Files (Train / Test / Val)

**Schema** (26 columns):
| Column | Description |
|--------|-------------|
| `step` | Simulation step (all at step 0 = initial state snapshots) |
| `timestamp` | Date of observation (range: 2025–2031) |
| `alpha` | Control policy mixing coefficient [0, 1] |
| `CaO`, `SiO2`, `Al2O3`, `Fe2O3` | Raw meal composition (%) |
| `LSF`, `SM`, `AM` | Lime Saturation Factor, Silica Modulus, Alumina Modulus |
| `lagged_LSF` | Previous-step LSF (autoregressive feature) |
| `kiln_speed` | Rotary kiln rotation speed (RPM-proxy) |
| `feed_rate` | Feed rate (t/hr) — range ~150–250 |
| `coal_ratio` | Fuel mix ratio [0.6–0.9] |
| `waste_ratio` | Alternative fuel fraction [0–0.2] |
| `primary_air_flow`, `tertiary_air_flow` | Combustion air flows |
| `kiln_temp` | Clinkerisation zone temperature (°C) — range ~1400–1490 |
| `Alite_C3S_pct` | Tricalcium silicate content (%) — target quality metric |
| `Belite_C2S_pct` | Dicalcium silicate content (%) |
| `total_CO2_kg` | Total CO2 emitted (kg) — range ~2.0–2.14 million kg |
| `exergy_efficiency_pct` | Thermodynamic efficiency (%) — range ~51–57 |
| `reward` | RL reward signal (negative = penalty) |
| `target_c3s`, `target_co2`, `target_return` | Targets for supervised comparison |

**Split Summary**:
| Split | Rows | Size |
|-------|------|------|
| Train | 1,751 | ~788 KB |
| Test  | 376  | ~169 KB |
| Val   | 376  | ~169 KB |

**Key Observations**:
- `Alite_C3S_pct` ranges from ~24% to ~76%; target is typically 50–65%+
- `total_CO2_kg` falls in the 2.0–2.15M kg range
- Timestamps span **2025–2031** (synthetic future scenario)
- Many rows have `reward = 0` (neutral/boundary states); non-zero rewards are negative (penalty-shaped)
- `CaO` is bounded to discrete clamped values (62.0, 66.0) at extremes; `Fe2O3` clamps to [2.5, 4.0]

---

### 2.3 `all_predictions.csv`
Raw surrogate model predictions (before physics correction).

| Column | Description |
|--------|-------------|
| `C3S_initial` | Initial C3S value fed to surrogate |
| `C3S_predicted` | Model-predicted C3S (%) |
| `C3S_error` | Prediction error |
| `CO2_initial` | Initial CO2 value |
| `CO2_predicted` | Model-predicted CO2 (kg) |
| `CO2_error` | Prediction error |
| + all trajectory feature columns | Context features |

---

### 2.4 `refined_predictions.csv`
Physics-corrected predictions after Phase 1.4 validation.

| Column | Description |
|--------|-------------|
| `C3S_initial`, `C3S_actual` | Input and corrected C3S values |
| `CO2_initial`, `CO2_actual` | Input and corrected CO2 values |
| `flag` | `"adjusted"` if physics constraints were enforced, else `"ok"` |
| `adjustment_detail` | Human-readable description of what was changed |

**Key Finding**: Some rows are flagged `"adjusted"` — primarily due to **kiln temperature enforcement** (see Phase 1.4 report).

---

### 2.5 `feature_importance.csv`
Feature importance scores for both surrogate models.

| Model | Top Features |
|-------|-------------|
| Chemistry Model | `LSF`, `SM`, `kiln_temp`, `coal_ratio`, `feed_rate` |
| Emissions Model | `kiln_temp`, `feed_rate`, `coal_ratio`, `waste_ratio`, `exergy_efficiency_pct` |

---

### 2.6 `fleet_data.csv`
Logistics fleet composition.

| Column | Description |
|--------|-------------|
| `truck_id` | Unique identifier |
| `type` | Truck class (Heavy / Medium / Light) |
| `capacity_tonnes` | Payload capacity |
| `fuel_efficiency_kmpl` | Km per litre |
| `operating_cost_per_km` | ₹/km |
| `avg_speed_kmph` | Average speed |
| `age_years` | Fleet age |
| `current_load_pct` | Current utilisation |
| `status` | Active / Maintenance / Idle |
| `fuel_level_pct` | Current fuel level |

---

### 2.7 `locations.csv`
Logistics network nodes.

| Column | Description |
|--------|-------------|
| `location_id` | Unique numeric ID |
| `latitude`, `longitude` | Geographic coordinates |
| `type` | Plant / Depot / Customer / Warehouse |
| `name` | Human-readable label |

---

### 2.8 `orders_data.csv`
Delivery orders for logistics optimisation.

| Column | Description |
|--------|-------------|
| `order_id` | Unique identifier |
| `origin_location_id` | Source node |
| `destination_location_id` | Destination node |
| `quantity_tonnes` | Order size |
| `urgency` | High / Medium / Low |
| `time_window` | Delivery window |
| `customer_name` | Client label |
| `order_value_inr` | Revenue (₹) |
| `penalty_late_inr` | Late delivery penalty (₹) |

---

### 2.9 `baseline_metrics.json`
Logistics baseline KPIs (before optimisation).

| Metric | Value |
|--------|-------|
| Total distance | — km |
| Total fuel consumed | — litres |
| Total time | — hours |
| Total cost | ₹ — |
| Avg distance per order | — km |
| Empty mileage % | — % |
| Delivery success rate | — % |

*(Exact baseline values are used as comparative reference for Phase 2 optimisation.)*

---

### 2.10 `model_chemistry.json` & `model_emissions.json`
Serialised surrogate ML models.

| File | Size | Notes |
|------|------|-------|
| `model_chemistry.json` | Small | GBM/decision-tree based, predicts `Alite_C3S_pct` |
| `model_emissions.json` | ~992 KB | Larger ensemble; predicts `total_CO2_kg` |

---

### 2.11 `distance_matrix.npy`
NumPy binary file — pre-computed pairwise distance matrix between all logistics nodes. Used by the route optimisation engine in Phase 2.

---

### 2.12 `features.pkl`
Pickled feature metadata (column names, scaler parameters, or engineered feature sets) used during model inference.

---

## 3. Phase Reports

### Phase 1.3 — Surrogate Model Training
| Model | Target | RMSE | Status |
|-------|--------|------|--------|
| Chemistry (C3S) | ≤ 2.0% | Passed | ✅ |
| Emissions (CO2) | ≤ 50,000 kg | **Failed** | ❌ |

- Chemistry model inference: ~0.8 ms (target: <1ms) ✅
- Emissions model inference: ~1.2 ms (target: <1ms) ❌
- Next step: physics-informed refinement (→ Phase 1.4)

### Phase 1.4 — Physics Validation
- Both models produce **outputs within valid physical ranges**
- `kiln_temp` enforcement was the primary adjustment needed
- Some predictions required clamping to thermodynamic bounds
- **Result**: System declared ready for Phase 2

---

## 4. Key Statistical Observations

| Feature | Approx Range | Notes |
|---------|-------------|-------|
| `Alite_C3S_pct` | 24% – 77% | Target: >55%; high variance |
| `Belite_C2S_pct` | 0% – 48% | Inverse to C3S roughly |
| `kiln_temp` | 1400–1490 °C | Clamped after physics correction |
| `total_CO2_kg` | 2.0M – 2.14M kg | Per batch/episode |
| `exergy_efficiency_pct` | 51% – 57% | Thermodynamic efficiency |
| `feed_rate` | 150–250 t/hr | Operational range |
| `coal_ratio` | 0.6–0.9 | Fuel mix |
| `waste_ratio` | 0–0.2 | Alternative fuel fraction |

---

## 5. Data Quality Notes

| Issue | Description |
|-------|-------------|
| Feature clamping | `CaO`, `Fe2O3`, `Al2O3` have hard clamped extremes (e.g. CaO ∈ {62.0, 66.0} at bounds) |
| Zero rewards | Many episodes end with `reward=0` (boundary / neutral states) |
| Negative-only rewards | Non-zero rewards are strictly negative (penalty-shaped RL) |
| Emissions model accuracy | Failed RMSE target in Phase 1.3; addressed via physics constraints in Phase 1.4 |
| Synthetic timestamps | All dates are synthetic future (2025–2031) |

---

## 6. File Size Reference

| File | Approx Size |
|------|------------|
| `factory_trajectories_train.csv` | 788 KB |
| `factory_trajectories_test.csv` | 169 KB |
| `factory_trajectories_val.csv` | 169 KB |
| `model_emissions.json` | ~992 KB |
| All others | < 50 KB each |

---

*Summary auto-generated from codebase analysis of `d:/arpit/cemformer/data/`.*
