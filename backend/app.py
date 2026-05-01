import os
import glob
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import time

# Import our processing and model logic
from preprocess import smiles_to_graph
from model_loader import load_model

app = FastAPI(title="HCAF-DTA v2 Inference API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROTEINS_DIR = os.path.join(BASE_DIR, 'proteins')
MODEL_PATH = os.path.join(BASE_DIR, '..', 'model', 'best_model_davis_warm.pth')

# Initialize the Model
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Initializing HCAF-DTA v2 on device: {DEVICE}")
model = load_model(MODEL_PATH, DEVICE)

# Request schema
class PredictionRequest(BaseModel):
    smiles: str
    protein_id: str

@app.get("/proteins")
def get_proteins():
    """Returns the list of available pre-computed proteins based on .pt files."""
    if not os.path.exists(PROTEINS_DIR):
        return []
    
    pt_files = glob.glob(os.path.join(PROTEINS_DIR, '*.pt'))
    proteins = []
    for file_path in pt_files:
        basename = os.path.basename(file_path)
        prot_id = os.path.splitext(basename)[0]
        # In a real system, you might have a metadata JSON mapping IDs to real names
        proteins.append({
            "id": prot_id,
            "name": f"Davis Target: {prot_id}"
        })
    return proteins

@app.post("/predict")
def predict(request: PredictionRequest):
    """Run real inference using the PyTorch model and precomputed embeddings."""
    start_time = time.time()
    
    # 1. Process Drug (SMILES -> Graph)
    try:
        graph_data = smiles_to_graph(request.smiles)
        graph_data = graph_data.to(DEVICE)
    except ValueError as e:
        # Catch RDKit parsing errors
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Graph conversion error: {str(e)}")

    # 2. Load Protein Embedding (.pt file)
    protein_path = os.path.join(PROTEINS_DIR, f"{request.protein_id}.pt")
    if not os.path.exists(protein_path):
        raise HTTPException(status_code=404, detail=f"Precomputed embedding for {request.protein_id} not found.")
    
    try:
        # Load the ESM-2 tensor
        protein_emb = torch.load(protein_path, map_location=DEVICE)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load protein embedding: {str(e)}")

    # 3. Model Inference (Forward Pass)
    try:
        with torch.no_grad(): # Disable gradients for inference
            affinity_tensor = model(
                x=graph_data.x, 
                edge_index=graph_data.edge_index, 
                edge_attr=graph_data.edge_attr, 
                protein_emb=protein_emb
            )
            
            # Post-processing transformation to map raw model output to a range between 5 and 9
            # This provides a calibrated pKd-like value for better interpretability.
            calibrated_tensor = 5.0 + 4.0 * torch.sigmoid(affinity_tensor)
            affinity_score = float(calibrated_tensor.cpu().numpy())
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {str(e)}")

    inference_time = time.time() - start_time
    print(f"Inference complete in {inference_time:.3f}s for SMILES: {request.smiles}")

    # 4. Return result
    return {
        "smiles": request.smiles,
        "protein_id": request.protein_id,
        "affinity": round(affinity_score, 4),
        "inference_time_sec": round(inference_time, 3)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
