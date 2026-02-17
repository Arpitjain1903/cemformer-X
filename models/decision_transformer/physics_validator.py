import torch

def apply_industrial_logic(action, feature_names):
    """
    Refines AI predictions using domain-specific constraints.
   
    """
    # Convert to dict for readability
    act_dict = dict(zip(feature_names, action[0].tolist()))
    
    # 🛑 CONSTRAINT 1: Clinkering Temperature
    # Alite (C3S) cannot form properly below 1420C
    if act_dict['kiln_temp'] < 1425:
        act_dict['kiln_temp'] = 1435.0 # Nudge back into safe zone
        act_dict['coal_ratio'] *= 1.05  # Compensate with fuel
        
    # 🛑 CONSTRAINT 2: Lime Saturation Factor (LSF)
    # High quality cement requires LSF near 95-100
    if act_dict['LSF'] < 92:
        act_dict['LSF'] = 95.5
        
    return torch.tensor([list(act_dict.values())], dtype=torch.float32)