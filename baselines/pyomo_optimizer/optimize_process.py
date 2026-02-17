import pyomo.environ as pyo
from pyomo.environ import ConcreteModel, Set, Var, Constraint, Objective, SolverFactory

def create_optimization_model(alpha=0.7, current_chemistry=None, prev_controls=None):
    model = ConcreteModel()

    if current_chemistry is None:
        current_chemistry = {'CaO': 64.2, 'SiO2': 21.3, 'Al2O3': 5.5, 'Fe2O3': 3.4}

    # --- DECISION VARIABLES (Expanded to 20-feature context) ---
    model.feed_rate = Var(bounds=(180, 250), initialize=200.0)
    model.coal_ratio = Var(bounds=(0.05, 0.15), initialize=0.11)
    model.waste_ratio = Var(bounds=(0.0, 0.50), initialize=0.10) 
    model.kiln_temp = Var(bounds=(1400, 1550), initialize=1450.0) 
    model.kiln_speed = Var(bounds=(3.5, 5.0), initialize=4.5)
    model.primary_air = Var(bounds=(30.0, 60.0), initialize=45.0) # [NEW]
    model.tertiary_air = Var(bounds=(40.0, 80.0), initialize=60.0) # [NEW]

    # --- PHYSICS CONSTRAINTS ---
    
    # 1. Alite (C3S) Quality Constraint
    # We use the Bogue formula as a hard constraint for the optimizer
    c3s_potential = (4.07 * current_chemistry['CaO']) - (7.60 * current_chemistry['SiO2']) - \
                    (6.72 * current_chemistry['Al2O3']) - (1.43 * current_chemistry['Fe2O3'])
    
    def quality_rule(m):
        # Temp must be sufficient for C3S formation (clinkering zone > 1400C)
        # We ensure quality potential stays above 55%
        return c3s_potential * (m.kiln_temp / 1450.0) >= 55.0
    model.QUALITY_CONS = Constraint(rule=quality_rule)

    # 2. Thermodynamic Energy Balance
    heat_req = 3200 + (current_chemistry['CaO'] * 5) # MJ/t
    def energy_rule(m):
        energy_in = (m.coal_ratio * 28) + (m.waste_ratio * 18) # MJ/kg fuel
        return energy_in * m.feed_rate >= heat_req * (m.feed_rate / 1000)
    model.ENERGY_BALANCE = Constraint(rule=energy_rule)

    # --- OBJECTIVE FUNCTION ---
    def multi_objective_rule(m):
        # A. Emissions (Scope 1 & 2)
        calcination_co2 = 0.525 * m.feed_rate * (current_chemistry['CaO'] / 100.0)
        fuel_co2 = (m.coal_ratio * m.feed_rate * 2.42) + (m.waste_ratio * m.feed_rate * 1.0)
        total_emissions = calcination_co2 + fuel_co2

        # B. Exergy Destruction Penalty
        # High waste ratios and excess air increase exergy destruction
        exergy_loss = (m.waste_ratio * 200.0) + (m.primary_air * 5.0) + (m.tertiary_air * 2.0)

        # C. Stability & Financials
        revenue = m.feed_rate * 85.0
        costs = (m.coal_ratio * m.feed_rate * 130.0) + (m.waste_ratio * m.feed_rate * 30.0)
        
        stability_penalty = 0.0
        if prev_controls is not None:
            stability_penalty = 150.0 * (m.kiln_speed - prev_controls[0])**2

        # Final Score
        financial_score = revenue - costs - (total_emissions * 60.0) - stability_penalty
        return (alpha * financial_score) - ((1 - alpha) * exergy_loss)

    model.OBJ = Objective(rule=multi_objective_rule, sense=pyo.maximize)
    return model

def solve_optimization(alpha_weight=0.7, chemistry=None, prev_controls=None):
    model = create_optimization_model(alpha_weight, chemistry, prev_controls)
    solver = SolverFactory('ipopt') # Best for this non-linear chemistry model
    if solver.available():
        solver.solve(model, tee=False)
    return model