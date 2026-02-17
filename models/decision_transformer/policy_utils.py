import torch
import numpy as np
import os

# --- 1. CORRECT PATH LOGIC ---
current_dir = os.path.dirname(os.path.abspath(__file__)) 
project_root = os.path.dirname(os.path.dirname(current_dir)) 

MEAN = np.load(os.path.join(project_root, 'models', 'mean.npy'))
STD = np.load(os.path.join(project_root, 'models', 'std.npy'))

def get_pareto_action(model, state, history, alpha):
    device = state.device
    seq_len = history.shape[1] # This is 20 in your current setup
    
    # 1. Normalize State
    state_np = state.cpu().numpy().reshape(1, -1)
    state_scaled = (state_np - MEAN) / STD
    state_tensor = torch.tensor(state_scaled, dtype=torch.float32).to(device)
    
    # 2. MATCH DIMENSIONS: Broadcast state and alpha to match history sequence length
    # State needs to be [1, 20, 20] and Reward needs to be [1, 20, 1]
    state_seq = state_tensor.repeat(1, seq_len, 1) 
    reward_seq = torch.full((1, seq_len, 1), alpha, dtype=torch.float32).to(device)

    # 3. AI Prediction
    with torch.no_grad():
        # Now all tensors are [1, 20, Dim]
        action_seq_scaled = model(state_seq, history, reward_seq)
        
        # We only care about the prediction for the very last timestep
        action_scaled = action_seq_scaled[:, -1, :]

    # 4. Inverse Normalize
    action_scaled_np = action_scaled.cpu().numpy()
    action_raw_np = (action_scaled_np * STD) + MEAN
    
    return torch.tensor(action_raw_np, dtype=torch.float32).to(device)