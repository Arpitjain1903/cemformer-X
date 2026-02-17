import torch
import torch.nn as nn
import numpy as np
from scipy.signal import butter, filtfilt

class TruckStateCNNBiGRU(nn.Module):
    def __init__(self, input_channels=6, num_classes=3):
        """
        Final Spatiotemporal Model
        0: Idle, 1: Moving, 2: Overloaded
        """
        super().__init__()
        
        # 1. Spatial Feature Extraction (1D-CNN)
        # We keep the sequence dimension (L) intact
        self.cnn = nn.Sequential(
            nn.Conv1d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2), # Reduces sequence length but keeps order
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )
        
        # 2. Temporal Modeling (BiGRU)
        # Input size is 128 (CNN filters)
        self.bigru = nn.GRU(128, 64, num_layers=2, batch_first=True, bidirectional=True)
        
        # 3. State Classifier
        self.fc = nn.Linear(64 * 2, num_classes) 

    def forward(self, x):
        # x shape: [batch, 6, 100] (6 channels, 100 time steps)
        
        # CNN: [batch, 6, 100] -> [batch, 128, 50]
        x = self.cnn(x)
        
        # Prepare for GRU: [batch, features, seq] -> [batch, seq, features]
        x = x.transpose(1, 2)
        
        # BiGRU: Processes the 50-step sequence of spatial features
        _, h_n = self.bigru(x)
        
        # Concatenate final hidden states from forward and backward passes
        # h_n shape: [num_layers*num_directions, batch, hidden_size]
        out = torch.cat((h_n[-2,:,:], h_n[-1,:,:]), dim=1)
        
        # Use CrossEntropyLoss later, so we return raw logits here for stability
        return self.fc(out)

# --- Signal Preprocessing (Fulfills Section III-A) ---

def apply_low_pass_filter(data, cutoff=5.0, fs=50.0):
    """Removes high-frequency engine vibration noise."""
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(4, normal_cutoff, btype='low', analog=False)
    # Ensure data is a numpy array for filtfilt
    return filtfilt(b, a, np.array(data), axis=-1)

def preprocess_imu_window(accel_data, gyro_data):
    """
    Combines At and Gt into a 6-channel feature matrix.
    Expects inputs of shape [3, 100]
    """
    accel_f = apply_low_pass_filter(accel_data)
    gyro_f = apply_low_pass_filter(gyro_data)
    
    # Combined shape: [6, 100]
    combined = np.vstack([accel_f, gyro_f])
    return torch.FloatTensor(combined).unsqueeze(0) # Add batch dimension