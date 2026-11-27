# ==========================================================
# PREPARE GNN INPUT DATA
# ==========================================================

import pandas as pd
import torch

print("=" * 60)
print("PREPARE GNN DATA")
print("=" * 60)

# ==========================================================
# LOAD GRAPH FILES
# ==========================================================

nodes = pd.read_csv("graph_nodes.csv")
edges = pd.read_csv("graph_edges.csv")

print("\nNodes Shape :", nodes.shape)
print("Edges Shape :", edges.shape)

# ==========================================================
# TARGET
# ==========================================================

y = torch.tensor(
    nodes["risk_category"].values,
    dtype=torch.long
)

# ==========================================================
# REMOVE TARGET
# ==========================================================

X = nodes.drop(columns=["risk_category"])

# ==========================================================
# KEEP ONLY NUMERIC FEATURES
# ==========================================================

X = X.select_dtypes(include=["int64", "float64"])

print("\nFeature Shape :", X.shape)

# ==========================================================
# NODE FEATURES
# ==========================================================

x = torch.tensor(
    X.values,
    dtype=torch.float
)

# ==========================================================
# EDGE INDEX
# ==========================================================

edge_index = torch.tensor(
    edges.values.T,
    dtype=torch.long
)

print("\nNode Feature Tensor :", x.shape)
print("Edge Index Shape    :", edge_index.shape)
print("Label Shape         :", y.shape)

# ==========================================================
# SAVE
# ==========================================================

torch.save(x, "node_features.pt")
torch.save(edge_index, "edge_index.pt")
torch.save(y, "labels.pt")

print("\nSaved Successfully")

print("node_features.pt")
print("edge_index.pt")
print("labels.pt")

print("=" * 60)