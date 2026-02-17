import torch
import torch.nn as nn

class OPC_DecisionTransformer(nn.Module):
    def __init__(self, state_dim, act_dim, n_heads=4, n_layers=2):
        super().__init__()
        self.hidden_dim = 128
        
        # 1. Embeddings
        self.state_emb = nn.Linear(state_dim, self.hidden_dim)
        self.act_emb = nn.Linear(act_dim, self.hidden_dim)
        self.ret_emb = nn.Linear(1, self.hidden_dim) 

        # 2. Transformer Core
        # batch_first=True makes data handling much cleaner
        layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim, 
            nhead=n_heads, 
            dim_feedforward=2048, 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)

        # 3. Policy Head
        self.predict_action = nn.Sequential(
            nn.Linear(self.hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, act_dim)
        )

    def forward(self, states, actions, returns_to_go):
        batch_size, seq_len, _ = states.shape

        # 1. Project to Hidden Dimension
        s_emb = self.state_emb(states)      # [B, T, 128]
        a_emb = self.act_emb(actions)      # [B, T, 128]
        r_emb = self.ret_emb(returns_to_go) # [B, T, 128]

        # 2. Interleave: [R1, S1, A1, R2, S2, A2...]
        # This keeps the temporal structure intact
        token_embeddings = torch.stack([r_emb, s_emb, a_emb], dim=2) # [B, T, 3, 128]
        token_embeddings = token_embeddings.reshape(batch_size, 3 * seq_len, self.hidden_dim)

        # 3. Generate Causal Mask (CRITICAL for valid Digital Twin physics)
        # Prevents the model from looking at step 10 to predict step 5
        mask = torch.triu(torch.ones((3 * seq_len, 3 * seq_len), device=states.device) * float('-inf'), diagonal=1)

        # 4. Process Sequence
        x = self.transformer(token_embeddings, mask=mask)

        # 5. Extract 'State' tokens to predict Actions
        # We take every 3rd token starting from index 1 (the 'S' in R, S, A)
        x = x.reshape(batch_size, seq_len, 3, self.hidden_dim)
        state_output = x[:, :, 1, :] 
        
        return self.predict_action(state_output)