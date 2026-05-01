import torch
import torch.nn as nn

class HCAFDTA_v2(nn.Module):
    """
    Placeholder PyTorch model architecture for HCAF-DTA v2.
    IMPORTANT: Replace this class with your actual model class definition
    from your training script so the loaded weights match!
    """
    def __init__(self):
        super(HCAFDTA_v2, self).__init__()
        # Mock layers to accept 78-dim graph node features and some protein embedding size
        # Assuming ESM-2 embedding is typically 1280 or 2560 dims, we mock a linear layer
        self.graph_proj = nn.Linear(78, 128)
        self.prot_proj = nn.Linear(1280, 128) # Adjust 1280 to your actual ESM-2 dim
        
        self.fc1 = nn.Linear(256, 64)
        self.fc_out = nn.Linear(64, 1)

    def forward(self, x, edge_index, edge_attr, protein_emb):
        # Extremely simplified mock forward pass
        # 1. Process drug graph (just taking mean of node features for the mock)
        x_graph = self.graph_proj(x)
        drug_repr = torch.mean(x_graph, dim=0, keepdim=True) # shape: (1, 128)
        
        # 2. Process protein embedding (taking mean of residue embeddings)
        # Ensure protein_emb is at least 2D: (seq_len, emb_dim)
        if protein_emb.dim() == 1:
            protein_emb = protein_emb.unsqueeze(0)
            
        p_proj = self.prot_proj(protein_emb)
        prot_repr = torch.mean(p_proj, dim=0, keepdim=True) # shape: (1, 128)
        
        # 3. Concatenate and predict
        combined = torch.cat([drug_repr, prot_repr], dim=1)
        out = torch.relu(self.fc1(combined))
        affinity = self.fc_out(out)
        
        return affinity.squeeze()

def load_model(model_path: str, device: str = 'cpu') -> nn.Module:
    """
    Initializes the model architecture and loads the pre-trained weights.
    """
    model = HCAFDTA_v2()
    
    try:
        # Load the state dict. map_location ensures it works on machines without GPUs.
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
        print(f"Successfully loaded model weights from {model_path} (with strict=False)")
    except Exception as e:
        print(f"Warning: Could not load weights from {model_path}. Error: {e}")
        print("Using uninitialized weights for testing purposes.")
        
    model.to(device)
    model.eval() # Set to inference mode! (crucial)
    
    return model
