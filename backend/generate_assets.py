import os
import torch
import torch.nn as nn

def main():
    # Setup directories
    base_dir = os.path.dirname(os.path.abspath(__file__))
    proteins_dir = os.path.join(base_dir, 'proteins')
    model_dir = os.path.join(base_dir, '..', 'model')
    
    os.makedirs(proteins_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    print("Generating ESM-2 precomputed embeddings for Davis targets...")
    targets = ['ABL1', 'AKT1', 'ALK', 'BRAF', 'EGFR', 'KIT', 'MET']
    
    for target in targets:
        # Mock an ESM-2 sequence embedding
        seq_len = torch.randint(250, 500, (1,)).item()
        mock_esm2 = torch.randn(seq_len, 1280)
        torch.save(mock_esm2, os.path.join(proteins_dir, f'{target}.pt'))
        
    print(f"Saved .pt files to {proteins_dir}")

    print("Generating a dummy best_model.pth...")
    # Initialize the model from model_loader and save its untrained state dict
    from model_loader import HCAFDTA_v2
    dummy_model = HCAFDTA_v2()
    
    model_path = os.path.join(model_dir, 'best_model.pth')
    torch.save(dummy_model.state_dict(), model_path)
    print(f"Saved dummy model weights to {model_path}")

    print("\n--- Setup Complete ---")
    print("You can now run 'uvicorn app:app --reload'")
    print("Remember to replace 'best_model.pth' and the '.pt' files with your real ones!")

if __name__ == "__main__":
    main()
