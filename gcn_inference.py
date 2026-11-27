# ==========================================================
# GCN REAL-TIME INFERENCE
# ==========================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data

print("="*60)
print("GCN REAL-TIME INFERENCE")
print("="*60)

# ==========================================================
# LOAD TRAINING GRAPH (FOR EDGE STRUCTURE)
# ==========================================================

x_train = torch.load("node_features.pt")
edge_index = torch.load("edge_index.pt")
labels = torch.load("labels.pt")

INPUT_DIM = x_train.shape[1]
OUTPUT_DIM = len(torch.unique(labels))

# ==========================================================
# GCN MODEL
# ==========================================================

class GCN(nn.Module):

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()

        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)

    def forward(self, data):

        x = self.conv1(data.x, data.edge_index)
        x = F.relu(x)

        embedding = x

        x = self.conv2(x, data.edge_index)

        return x, embedding


# ==========================================================
# LOAD TRAINED MODEL
# ==========================================================

model = GCN(
    input_dim=INPUT_DIM,
    hidden_dim=64,
    output_dim=OUTPUT_DIM
)

model.load_state_dict(
    torch.load("gcn_model.pth", map_location="cpu")
)

model.eval()

print("GCN Model Loaded Successfully")

# ==========================================================
# LOAD REALTIME INPUT
# ==========================================================

weather = pd.read_csv("realtime_weather.csv")
traffic = pd.read_csv("realtime_traffic.csv")

# ==========================================================
# CREATE FEATURE VECTOR
# ==========================================================

sample = torch.zeros((1, INPUT_DIM), dtype=torch.float32)

sample[0,0] = weather["Temperature"].iloc[0]
sample[0,1] = weather["Visibility"].iloc[0]
sample[0,2] = weather["Humidity"].iloc[0]
sample[0,3] = traffic["CurrentSpeed"].iloc[0]
sample[0,4] = traffic["FreeFlowSpeed"].iloc[0]

# ==========================================================
# SELF GRAPH
# ==========================================================

edge = torch.tensor([[0],[0]], dtype=torch.long)

graph = Data(
    x=sample,
    edge_index=edge
)

# ==========================================================
# INFERENCE
# ==========================================================

with torch.no_grad():

    _, embedding = model(graph)

embedding = embedding.numpy()

pd.DataFrame(
    embedding
).to_csv(
    "realtime_gcn_embedding.csv",
    index=False
)

print("\nEmbedding Shape :", embedding.shape)

print("\nSaved Successfully")

print("realtime_gcn_embedding.csv")

print("="*60)