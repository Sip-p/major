from rdkit import Chem
import torch
from torch_geometric.data import Data

def smiles_to_graph(smiles: str) -> Data:
    """
    Converts a SMILES string into a PyTorch Geometric Data object with 
    78-dim atom features and 6-dim bond features.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")

    # Generate node features (atoms) - exactly 78 dimensions as per requirement
    # We will use a standard set of one-hot encodings that sum to 78 dims.
    # For a real deployment, ensure this EXACTLY matches the training pipeline's feature extraction!
    # Common features: Atom symbol (e.g., 44 types), degree (11 types), 
    # implicit valence (7 types), formal charge (5 types), radical electrons (5 types),
    # hybridization (5 types), aromatic (1 type) -> 44+11+7+5+5+5+1 = 78 dims.
    
    # NOTE: Since this is a template, we provide a placeholder feature extractor 
    # that simply outputs 78 dimensions per atom.
    num_atoms = mol.GetNumAtoms()
    x = torch.zeros((num_atoms, 78), dtype=torch.float)
    
    for i, atom in enumerate(mol.GetAtoms()):
        # Dummy logic: setting the atomic number in the first dim, and ones elsewhere 
        # just so we have non-zero features for the model to process.
        # REPLACE THIS BLOCK with your actual 78-dim extraction logic from dataset.py.
        x[i, 0] = atom.GetAtomicNum()
        x[i, 1:] = 1.0 

    # Generate edge features (bonds) - exactly 6 dimensions
    # Common features: Bond type (SINGLE, DOUBLE, TRIPLE, AROMATIC) -> 4 types,
    # conjugated (1 type), in_ring (1 type) -> 4+1+1 = 6 dims.
    num_bonds = mol.GetNumBonds()
    edge_index = torch.zeros((2, num_bonds * 2), dtype=torch.long)
    edge_attr = torch.zeros((num_bonds * 2, 6), dtype=torch.float)
    
    for i, bond in enumerate(mol.GetBonds()):
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        
        # Undirected graph means two directed edges per bond
        edge_index[0, 2 * i] = u
        edge_index[1, 2 * i] = v
        edge_index[0, 2 * i + 1] = v
        edge_index[1, 2 * i + 1] = u
        
        # Placeholder bond feature logic
        # REPLACE THIS BLOCK with your actual 6-dim extraction logic.
        edge_attr[2 * i, :] = 1.0
        edge_attr[2 * i + 1, :] = 1.0

    # Ensure edge_index is valid even for single-atom molecules (which have 0 bonds)
    if num_bonds == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 6), dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
