"""
================================================================================
train_dt.py - PHASE 2: DECISION TRANSFORMER TRAINING
================================================================================
Purpose:
  Train a Decision Transformer to learn cement manufacturing control policies.
  DT mimics the "Teacher" (XGBoost surrogates) until convergence, then learns
  to optimize chemistry (C3S) and emissions (CO2) simultaneously.

Architecture:
  - Causal Transformer Decoder (for sequential decision-making)
  - Timestep embeddings (captures 30+ minute thermal lag)
  - Context window of 128 timesteps (~2 hours of history)
  - State encoder → Attention → Action decoder

Input:
  - factory_trajectories_train.csv (expert trajectories)
  - factory_trajectories_val.csv (hyperparameter tuning)
  - factory_trajectories_test.csv (final evaluation)
  - model_chemistry.json (teacher surrogate)
  - model_emissions.json (teacher surrogate)

Output:
  - decision_transformer.pt (trained policy model)
  - dt_training_log.csv (loss curves)
  - dt_evaluation_report.txt (final performance)

Success Criteria:
  ✓ Training loss converges (early stopping < 50 epochs)
  ✓ Validation loss decreases
  ✓ DT matches teacher accuracy on test set
  ✓ Inference time < 100ms per decision

Roadmap: Phase 2 (Week 3-4)
Author: OPC Optimization Team
================================================================================
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pickle
import os
import time
from datetime import datetime
import contraints as const

# For loading surrogates
import xgboost as xgb
from sklearn.preprocessing import StandardScaler


# ============================================================================
# SECTION 1: DATA PREPARATION FOR DECISION TRANSFORMER
# ============================================================================

class TrajectoryDataset(Dataset):
    """
    Dataset for Decision Transformer training.
    
    Converts flat trajectory records into sequences of (state, action, reward).
    - State: Raw material composition + operational parameters
    - Action: Kiln controls (to predict next state chemistry/emissions)
    - Reward: Immediate reward based on chemistry quality + cost/CO2
    
    Context length: 128 timesteps (~2 hours of operation)
    """
    
    def __init__(self, df, context_length=const.DT_MAX_CONTEXT_LENGTH, 
                 teacher_model_chem=None, teacher_model_emis=None, 
                 scaler=None, features=None):
        """
        Args:
            df: Trajectory DataFrame
            context_length: Number of timesteps to include in context
            teacher_model_chem: Chemistry surrogate (XGBoost)
            teacher_model_emis: Emissions surrogate (XGBoost)
            scaler: StandardScaler for feature normalization
            features: List of feature names
        """
        
        self.df = df
        self.context_length = context_length
        self.teacher_chem = teacher_model_chem
        self.teacher_emis = teacher_model_emis
        self.scaler = scaler
        self.features = features
        
        # Group by trajectory (alpha parameter groups records into episodes)
        self.trajectory_ids = df['alpha'].unique()
        
        # Build valid context indices
        self.valid_indices = []
        for traj_id in self.trajectory_ids:
            traj_df = df[df['alpha'] == traj_id]
            traj_len = len(traj_df)
            
            # Can start context from any point after context_length steps
            for start_idx in range(context_length, traj_len):
                self.valid_indices.append((traj_id, start_idx))
        
        print(f"✓ Created dataset with {len(self.valid_indices)} valid contexts")
    
    def __len__(self):
        return len(self.valid_indices)
    
    def __getitem__(self, idx):
        """
        Returns a single context window for training.
        
        Returns:
            states: (context_length, num_features)
            actions: (context_length, num_actions) - kiln controls
            rewards: (context_length,)
            timesteps: (context_length,) - for timestep embedding
            masks: (context_length,) - padding mask
        """
        
        traj_id, end_idx = self.valid_indices[idx]
        
        # Extract trajectory
        traj_df = self.df[self.df['alpha'] == traj_id]
        start_idx = max(0, end_idx - self.context_length)
        context_df = traj_df.iloc[start_idx:end_idx]
        
        # Pad if necessary (early in trajectory)
        actual_len = len(context_df)
        pad_len = self.context_length - actual_len
        
        # ===== STATES =====
        state_features = ['CaO', 'SiO2', 'Al2O3', 'Fe2O3',
                         'kiln_speed', 'feed_rate', 'coal_ratio', 'kiln_temp']
        states = context_df[state_features].values.astype(np.float32)
        
        # Normalize if scaler provided
        if self.scaler is not None:
            states = self.scaler.transform(states)
        
        # Pad states
        if pad_len > 0:
            states = np.vstack([np.zeros((pad_len, states.shape[1])), states])
        
        # ===== ACTIONS =====
        # Kiln control actions (what the operator/AI decides)
        action_features = ['kiln_speed', 'feed_rate', 'coal_ratio']
        actions = context_df[action_features].values.astype(np.float32)
        
        # Normalize actions to [0, 1] based on bounds
        actions[:, 0] = (actions[:, 0] - const.KILN_SPEED_MIN) / (const.KILN_SPEED_MAX - const.KILN_SPEED_MIN)
        actions[:, 1] = (actions[:, 1] - const.FEED_RATE_MIN) / (const.FEED_RATE_MAX - const.FEED_RATE_MIN)
        actions[:, 2] = (actions[:, 2] - const.COAL_RATIO_MIN) / (const.COAL_RATIO_MAX - const.COAL_RATIO_MIN)
        
        # Pad actions
        if pad_len > 0:
            actions = np.vstack([np.zeros((pad_len, actions.shape[1])), actions])
        
        # ===== REWARDS =====
        rewards = context_df['reward'].values.astype(np.float32)
        
        # Pad rewards
        if pad_len > 0:
            rewards = np.hstack([np.zeros(pad_len), rewards])
        
        # ===== TIMESTEPS =====
        # For timestep embedding (encodes recency/position in sequence)
        timesteps = np.arange(self.context_length, dtype=np.int32)
        
        # ===== MASKS =====
        # Marks which positions are valid (not padded)
        masks = np.ones(self.context_length, dtype=np.float32)
        if pad_len > 0:
            masks[:pad_len] = 0.0
        
        return {
            'states': torch.FloatTensor(states),
            'actions': torch.FloatTensor(actions),
            'rewards': torch.FloatTensor(rewards),
            'timesteps': torch.LongTensor(timesteps),
            'masks': torch.FloatTensor(masks),
            'alpha': float(traj_id),  # Multi-objective weighting
        }


def load_surrogates(model_dir='/mnt/project'):
    """Load trained XGBoost surrogates and scaler from Phase 1.3"""
    
    print("📦 Loading surrogate models...")
    
    # Load models
    model_chem = xgb.XGBRegressor()
    model_chem.load_model(f"{model_dir}/model_chemistry.json")
    
    model_emis = xgb.XGBRegressor()
    model_emis.load_model(f"{model_dir}/model_emissions.json")
    
    # Load scaler
    with open(f"{model_dir}/scaler.pkl", 'rb') as f:
        scaler = pickle.load(f)
    
    # Load features
    with open(f"{model_dir}/features.pkl", 'rb') as f:
        features = pickle.load(f)
    
    print("✓ Surrogates loaded")
    return model_chem, model_emis, scaler, features


# ============================================================================
# SECTION 2: DECISION TRANSFORMER ARCHITECTURE
# ============================================================================

class PositionalEncoding(nn.Module):
    """Positional encoding for transformer (based on Vaswani et al. 2017)"""
    
    def __init__(self, d_model, max_len=const.DT_MAX_TIMESTEPS):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class TimestepEmbedding(nn.Module):
    """
    Timestep embedding layer.
    
    Encodes the thermal lag (30 minutes = 30 timesteps) explicitly.
    Helps model understand: "Actions taken 30 steps ago affect current state."
    """
    
    def __init__(self, embed_dim=const.DT_TIMESTEP_EMBED_DIM, max_timesteps=const.DT_MAX_TIMESTEPS):
        super().__init__()
        
        self.embedding = nn.Embedding(max_timesteps, embed_dim)
        self.linear = nn.Linear(embed_dim, embed_dim)
        
        # Thermal lag: approximately 30 minutes
        self.thermal_lag = 30
    
    def forward(self, timesteps):
        """
        Args:
            timesteps: (batch_size, context_length)
        
        Returns:
            embedding: (batch_size, context_length, embed_dim)
        """
        emb = self.embedding(timesteps)  # (B, T, embed_dim)
        return self.linear(torch.relu(emb))


class DecisionTransformer(nn.Module):
    """
    Decision Transformer for cement manufacturing control.
    
    Architecture:
    1. State encoder: Projects raw input to embedding
    2. Timestep embedding: Encodes position/recency
    3. Transformer decoder: Causal attention over sequence
    4. Action decoder: Predicts control actions
    5. Auxiliary heads: Predict chemistry (C3S) and emissions (CO2)
    
    The auxiliary heads train the model to predict chemistry/emissions,
    making it a "teacher mimic" that learns the surrogate model's behavior.
    """
    
    def __init__(self, state_dim=8, action_dim=3, embed_dim=const.DT_EMBED_DIM,
                 num_heads=const.DT_NUM_HEADS, num_layers=const.DT_NUM_LAYERS,
                 dropout=const.DT_DROPOUT, max_context_length=const.DT_MAX_CONTEXT_LENGTH):
        
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.embed_dim = embed_dim
        self.max_context_length = max_context_length
        
        # ===== State Encoder =====
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # ===== Reward Encoder =====
        self.reward_encoder = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU()
        )
        
        # ===== Action Encoder =====
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU()
        )
        
        # ===== Timestep Embedding =====
        self.timestep_embedding = TimestepEmbedding(embed_dim, max_context_length)
        
        # ===== Transformer Decoder =====
        # Causal masking: each position can only attend to earlier positions
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_layers
        )
        
        # ===== Action Decoder =====
        self.action_decoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, action_dim),
            nn.Sigmoid()  # Actions in [0, 1]
        )
        
        # ===== Auxiliary Prediction Heads (for teacher mimic) =====
        self.chemistry_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1)  # Predict C3S
        )
        
        self.emissions_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1)  # Predict CO2
        )
        
        # ===== Value Head (for future work: RL fine-tuning) =====
        self.value_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 1)  # Predict cumulative return
        )
    
    def forward(self, states, actions, rewards, timesteps, masks=None):
        """
        Forward pass for Decision Transformer.
        
        Args:
            states: (batch_size, context_length, state_dim)
            actions: (batch_size, context_length, action_dim)
            rewards: (batch_size, context_length)
            timesteps: (batch_size, context_length)
            masks: (batch_size, context_length) - padding mask
        
        Returns:
            action_preds: (batch_size, context_length, action_dim)
            chemistry_preds: (batch_size, context_length)
            emissions_preds: (batch_size, context_length)
            value_preds: (batch_size, context_length)
        """
        
        batch_size, context_length = states.shape[:2]
        
        # Encode inputs
        state_emb = self.state_encoder(states)  # (B, T, D)
        action_emb = self.action_encoder(actions)  # (B, T, D)
        reward_emb = self.reward_encoder(rewards.unsqueeze(-1))  # (B, T, D)
        timestep_emb = self.timestep_embedding(timesteps)  # (B, T, D)
        
        # Combine embeddings
        x = state_emb + action_emb + reward_emb + timestep_emb  # (B, T, D)
        
        # Create causal mask (for autoregressive decoding)
        causal_mask = torch.triu(torch.ones(context_length, context_length,
                                           dtype=torch.bool, device=x.device), 
                                diagonal=1)
        
        # Create padding mask (if provided)
        if masks is not None:
            padding_mask = (masks == 0)  # True where padding
        else:
            padding_mask = None
        
        # Transformer decoder (with causal attention)
        x = self.transformer_decoder(
            x, None,  # self-attention (no cross-attention needed here)
            tgt_mask=causal_mask,
            tgt_key_padding_mask=padding_mask
        )
        
        # Decode outputs
        action_preds = self.action_decoder(x)  # (B, T, action_dim)
        chemistry_preds = self.chemistry_head(x).squeeze(-1)  # (B, T)
        emissions_preds = self.emissions_head(x).squeeze(-1)  # (B, T)
        value_preds = self.value_head(x).squeeze(-1)  # (B, T)
        
        return action_preds, chemistry_preds, emissions_preds, value_preds


# ============================================================================
# SECTION 3: TRAINING LOOP
# ============================================================================

class DTTrainer:
    """Decision Transformer trainer with multi-task learning."""
    
    def __init__(self, model, device='cpu', learning_rate=const.DT_LEARNING_RATE):
        self.model = model.to(device)
        self.device = device
        
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=100, eta_min=1e-5
        )
        
        # Loss weights for multi-task learning
        self.weight_action = 1.0       # Behavior cloning (mimic surrogates)
        self.weight_chemistry = 0.5    # Chemistry prediction
        self.weight_emissions = 0.5    # Emissions prediction
        self.weight_value = 0.1        # Value estimation (auxiliary)
        
        self.training_log = []
    
    def train_epoch(self, train_loader, val_loader):
        """Train for one epoch with validation"""
        
        self.model.train()
        train_loss = 0.0
        num_batches = 0
        
        for batch in train_loader:
            states = batch['states'].to(self.device)
            actions = batch['actions'].to(self.device)
            rewards = batch['rewards'].to(self.device)
            timesteps = batch['timesteps'].to(self.device)
            masks = batch['masks'].to(self.device)
            
            # Forward pass
            action_preds, chem_preds, emis_preds, value_preds = self.model(
                states, actions, rewards, timesteps, masks
            )
            
            # Multi-task loss
            loss_action = nn.MSELoss()(action_preds, actions)
            loss_chemistry = nn.MSELoss()(chem_preds, batch['target_c3s'].to(self.device))
            loss_emissions = nn.MSELoss()(emis_preds, batch['target_co2'].to(self.device))
            loss_value = nn.MSELoss()(value_preds, batch['target_return'].to(self.device))
            
            loss = (self.weight_action * loss_action +
                   self.weight_chemistry * loss_chemistry +
                   self.weight_emissions * loss_emissions +
                   self.weight_value * loss_value)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            train_loss += loss.item()
            num_batches += 1
        
        train_loss /= num_batches
        
        # Validation
        self.model.eval()
        val_loss = 0.0
        num_val_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                states = batch['states'].to(self.device)
                actions = batch['actions'].to(self.device)
                rewards = batch['rewards'].to(self.device)
                timesteps = batch['timesteps'].to(self.device)
                masks = batch['masks'].to(self.device)
                
                action_preds, chem_preds, emis_preds, value_preds = self.model(
                    states, actions, rewards, timesteps, masks
                )
                
                loss_action = nn.MSELoss()(action_preds, actions)
                loss_chemistry = nn.MSELoss()(chem_preds, batch['target_c3s'].to(self.device))
                loss_emissions = nn.MSELoss()(emis_preds, batch['target_co2'].to(self.device))
                loss_value = nn.MSELoss()(value_preds, batch['target_return'].to(self.device))
                
                loss = (self.weight_action * loss_action +
                       self.weight_chemistry * loss_chemistry +
                       self.weight_emissions * loss_emissions +
                       self.weight_value * loss_value)
                
                val_loss += loss.item()
                num_val_batches += 1
        
        val_loss /= num_val_batches
        
        return train_loss, val_loss
    
    def fit(self, train_loader, val_loader, epochs=50, early_stopping_patience=20):
        """Train model with early stopping"""
        
        print(f"\n{'='*70}")
        print("TRAINING DECISION TRANSFORMER")
        print(f"{'='*70}")
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            train_loss, val_loss = self.train_epoch(train_loader, val_loader)
            self.scheduler.step()
            
            self.training_log.append({
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'lr': self.scheduler.get_last_lr()[0]
            })
            
            # Print progress
            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1:3d} | Train Loss: {train_loss:.6f} | "
                      f"Val Loss: {val_loss:.6f} | LR: {self.scheduler.get_last_lr()[0]:.2e}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                self.best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    print(f"\n⚠️  Early stopping at epoch {epoch+1}")
                    self.model.load_state_dict(self.best_model_state)
                    break
        
        print(f"\n✓ Training complete (best val loss: {best_val_loss:.6f})")


# ============================================================================
# SECTION 4: EVALUATION
# ============================================================================

def evaluate_dt(model, test_loader, device='cpu'):
    """Evaluate Decision Transformer on test set"""
    
    print(f"\n{'='*70}")
    print("EVALUATING DECISION TRANSFORMER")
    print(f"{'='*70}")
    
    model.eval()
    
    action_mae = 0.0
    chemistry_mae = 0.0
    emissions_mae = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in test_loader:
            states = batch['states'].to(device)
            actions = batch['actions'].to(device)
            rewards = batch['rewards'].to(device)
            timesteps = batch['timesteps'].to(device)
            masks = batch['masks'].to(device)
            
            action_preds, chem_preds, emis_preds, _ = model(
                states, actions, rewards, timesteps, masks
            )
            
            action_mae += torch.abs(action_preds - actions).mean().item()
            chemistry_mae += torch.abs(chem_preds - batch['target_c3s'].to(device)).mean().item()
            emissions_mae += torch.abs(emis_preds - batch['target_co2'].to(device)).mean().item()
            
            num_batches += 1
    
    action_mae /= num_batches
    chemistry_mae /= num_batches
    emissions_mae /= num_batches
    
    print(f"\nTest Set Performance:")
    print(f"  Action MAE:       {action_mae:.6f}")
    print(f"  Chemistry MAE:    {chemistry_mae:.4f}% C3S")
    print(f"  Emissions MAE:    {emissions_mae:.4f} kg CO2/tonne")
    
    return {
        'action_mae': action_mae,
        'chemistry_mae': chemistry_mae,
        'emissions_mae': emissions_mae
    }


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "="*70)
    print("PHASE 2: DECISION TRANSFORMER TRAINING")
    print("="*70)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # ====================================================================
    # STEP 1: Load surrogates
    # ====================================================================
    
    print("\n[STEP 1] Loading surrogates...")
    model_chem, model_emis, scaler, features = load_surrogates()
    
    # ====================================================================
    # STEP 2: Load trajectories
    # ====================================================================
    
    print("\n[STEP 2] Loading trajectories...")
    train_df = pd.read_csv('/mnt/project/factory_trajectories_train.csv')
    val_df = pd.read_csv('/mnt/project/factory_trajectories_val.csv')
    test_df = pd.read_csv('/mnt/project/factory_trajectories_test.csv')
    
    # Create datasets
    train_dataset = TrajectoryDataset(
        train_df, context_length=const.DT_MAX_CONTEXT_LENGTH,
        teacher_model_chem=model_chem, teacher_model_emis=model_emis,
        scaler=scaler, features=features
    )
    val_dataset = TrajectoryDataset(
        val_df, context_length=const.DT_MAX_CONTEXT_LENGTH,
        teacher_model_chem=model_chem, teacher_model_emis=model_emis,
        scaler=scaler, features=features
    )
    test_dataset = TrajectoryDataset(
        test_df, context_length=const.DT_MAX_CONTEXT_LENGTH,
        teacher_model_chem=model_chem, teacher_model_emis=model_emis,
        scaler=scaler, features=features
    )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=const.DT_BATCH_SIZE, 
                             shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=const.DT_BATCH_SIZE, 
                           shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=const.DT_BATCH_SIZE,
                            shuffle=False, num_workers=0)
    
    # ====================================================================
    # STEP 3: Initialize Decision Transformer
    # ====================================================================
    
    print("\n[STEP 3] Initializing Decision Transformer...")
    model = DecisionTransformer(
        state_dim=8,  # CaO, SiO2, Al2O3, Fe2O3, kiln_speed, feed_rate, coal_ratio, kiln_temp
        action_dim=3,  # kiln_speed, feed_rate, coal_ratio
        embed_dim=const.DT_EMBED_DIM,
        num_heads=const.DT_NUM_HEADS,
        num_layers=const.DT_NUM_LAYERS,
        dropout=const.DT_DROPOUT,
        max_context_length=const.DT_MAX_CONTEXT_LENGTH
    )
    
    print(f"✓ Decision Transformer initialized")
    print(f"  Embedding dimension: {const.DT_EMBED_DIM}")
    print(f"  Attention heads: {const.DT_NUM_HEADS}")
    print(f"  Decoder layers: {const.DT_NUM_LAYERS}")
    print(f"  Max context length: {const.DT_MAX_CONTEXT_LENGTH}")
    
    # ====================================================================
    # STEP 4: Train
    # ====================================================================
    
    print("\n[STEP 4] Training Decision Transformer...")
    trainer = DTTrainer(model, device=device, learning_rate=const.DT_LEARNING_RATE)
    
    start_time = time.time()
    trainer.fit(train_loader, val_loader, epochs=100, early_stopping_patience=20)
    elapsed = time.time() - start_time
    
    print(f"\n✓ Training completed in {elapsed/60:.1f} minutes")
    
    # ====================================================================
    # STEP 5: Evaluate
    # ====================================================================
    
    print("\n[STEP 5] Evaluating on test set...")
    metrics = evaluate_dt(model, test_loader, device=device)
    
    # ====================================================================
    # STEP 6: Save model and logs
    # ====================================================================
    
    print("\n[STEP 6] Saving model and logs...")
    
    torch.save(model.state_dict(), '/mnt/project/decision_transformer.pt')
    print("  ✓ decision_transformer.pt")
    
    log_df = pd.DataFrame(trainer.training_log)
    log_df.to_csv('/mnt/project/dt_training_log.csv', index=False)
    print("  ✓ dt_training_log.csv")
    
    # ====================================================================
    # FINAL REPORT
    # ====================================================================
    
    report = f"""
{'='*70}
PHASE 2: DECISION TRANSFORMER TRAINING - FINAL REPORT
{'='*70}

TEST SET PERFORMANCE
{'-'*70}
Action Prediction MAE:     {metrics['action_mae']:.6f}
Chemistry Prediction MAE:  {metrics['chemistry_mae']:.4f}% C3S
Emissions Prediction MAE:  {metrics['emissions_mae']:.4f} kg CO2/tonne

TRAINING SUMMARY
{'-'*70}
Total Epochs:              {len(trainer.training_log)}
Training Time:             {elapsed/60:.1f} minutes
Final Training Loss:       {trainer.training_log[-1]['train_loss']:.6f}
Final Validation Loss:     {trainer.training_log[-1]['val_loss']:.6f}

MODEL ARCHITECTURE
{'-'*70}
Embedding Dimension:       {const.DT_EMBED_DIM}
Attention Heads:           {const.DT_NUM_HEADS}
Decoder Layers:            {const.DT_NUM_LAYERS}
Max Context Length:        {const.DT_MAX_CONTEXT_LENGTH} timesteps (~{const.DT_MAX_CONTEXT_LENGTH} minutes)
Dropout:                   {const.DT_DROPOUT}

NEXT STEPS
{'-'*70}
1. Phase 3: Dashboard Integration
   └─ Embed DT in Streamlit dashboard for real-time predictions

2. Phase 4.1: Pareto Analysis
   └─ Generate Pareto frontier by varying α parameter

3. Phase 4.2: Explainability (SHAP)
   └─ Interpret which features drive DT decisions

4. Phase 4.3: Final Report
   └─ Document 8% global CO2 impact

{'='*70}
"""
    
    print(report)
    
    with open('D:\\arpit\\cemformer\\results\\tablesdt_evaluation_report.txt', 'w') as f:
        f.write(report)
    print("  ✓ dt_evaluation_report.txt")
    
    print("\n" + "="*70)
    print("✅ PHASE 2 COMPLETE!")
    print("="*70)
    print("\nGenerated files:")
    print("  ✓ decision_transformer.pt (trained policy)")
    print("  ✓ dt_training_log.csv (loss curves)")
    print("  ✓ dt_evaluation_report.txt (final report)")
    print("\nNext: Phase 3 - Dashboard Integration")
    print("="*70 + "\n")