# ==========================================================
# GRAPH CONSTRUCTION FOR GNN
# ==========================================================

import pandas as pd
import networkx as nx

from sklearn.neighbors import NearestNeighbors

print("=" * 60)
print("GRAPH CONSTRUCTION")
print("=" * 60)

# ==========================================================
# LOAD BALANCED DATASET
# ==========================================================

X = pd.read_csv("X_train_balanced.csv")
y = pd.read_csv("y_train_balanced.csv")

print("\nDataset Loaded")
print("Features :", X.shape)
print("Labels   :", y.shape)

# ==========================================================
# CHECK REQUIRED COLUMNS
# ==========================================================

required = ["latitude", "longitude"]

for col in required:
    if col not in X.columns:
        raise ValueError(f"Missing column: {col}")

# ==========================================================
# BUILD GRAPH USING KNN
# ==========================================================

coordinates = X[["latitude", "longitude"]].values

knn = NearestNeighbors(
    n_neighbors=6,
    metric="euclidean"
)

knn.fit(coordinates)

distances, indices = knn.kneighbors(coordinates)

G = nx.Graph()

# ==========================================================
# ADD NODES
# ==========================================================

for i in range(len(X)):

    G.add_node(
        i,
        risk=int(y.iloc[i, 0])
    )

# ==========================================================
# ADD EDGES
# ==========================================================

for i in range(len(indices)):

    for j in indices[i][1:]:

        G.add_edge(i, j)

print("\nGraph Created Successfully")

print("Nodes :", G.number_of_nodes())
print("Edges :", G.number_of_edges())

# ==========================================================
# SAVE NODES
# ==========================================================

nodes = X.copy()

nodes["risk_category"] = y.iloc[:, 0]

nodes.to_csv(
    "graph_nodes.csv",
    index=False
)

# ==========================================================
# SAVE EDGES
# ==========================================================

edge_list = pd.DataFrame(
    list(G.edges()),
    columns=[
        "source",
        "target"
    ]
)

edge_list.to_csv(
    "graph_edges.csv",
    index=False
)

print("\nFiles Saved")

print("graph_nodes.csv")
print("graph_edges.csv")

print("=" * 60)