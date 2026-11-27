# ============================================================
# FINAL REAL TIME ROAD ACCIDENT RISK PREDICTION
# GCN + TRANSFORMER + XGBOOST
# ============================================================

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import joblib

from torch_geometric.nn import GCNConv


print("="*60)
print("REAL TIME HYBRID RISK PREDICTION")
print("="*60)


# ============================================================
# 1. LOAD XGBOOST MODEL
# ============================================================

xgb_model = joblib.load(
    "xgboost_model.pkl"
)

print("\nXGBoost Loaded")



# ============================================================
# 2. TRANSFORMER MODEL
# ============================================================

class TransformerEncoder(nn.Module):

    def __init__(self):

        super().__init__()


        self.embedding = nn.Linear(
            33,
            64
        )


        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=8,
            dim_feedforward=256,
            batch_first=True
        )


        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )


    def forward(self,x):

        x = self.embedding(x)

        x = x.unsqueeze(1)

        x = self.transformer(x)

        x = torch.mean(
            x,
            dim=1
        )

        return x



transformer_model = TransformerEncoder()



transformer_model.load_state_dict(
    torch.load(
        "transformer_model.pth",
        map_location="cpu"
    )
)


transformer_model.eval()


print("Transformer Loaded")



# ============================================================
# 3. GCN MODEL
# ============================================================


class GCN(nn.Module):

    def __init__(self):

        super().__init__()


        self.conv1 = GCNConv(
            33,
            64
        )


        self.conv2 = GCNConv(
            64,
            64
        )


    def forward(
        self,
        x,
        edge_index
    ):

        x = self.conv1(
            x,
            edge_index
        )

        x = F.relu(x)


        x = self.conv2(
            x,
            edge_index
        )


        return x



gcn_model = GCN()



gcn_model.load_state_dict(
    torch.load(
        "gcn_model.pth",
        map_location="cpu"
    )
)



gcn_model.eval()


print("GCN Loaded")



# ============================================================
# 4. REAL TIME INPUT
# ============================================================


print("\nEnter Accident Details")

print("Enter 33 numerical features")


features = []


for i in range(33):

    value = float(
        input(
            f"Feature {i+1}: "
        )
    )

    features.append(value)



input_tensor = torch.tensor(
    [features],
    dtype=torch.float
)



# ============================================================
# 5. TRANSFORMER EMBEDDING
# ============================================================


with torch.no_grad():

    transformer_embedding = transformer_model(
        input_tensor
    )



transformer_embedding = (
    transformer_embedding
    .numpy()
)



print(
    "\nTransformer Embedding:",
    transformer_embedding.shape
)



# ============================================================
# 6. GCN EMBEDDING
# ============================================================


# Single node graph

edge_index = torch.tensor(
    [
        [0],
        [0]
    ],
    dtype=torch.long
)



with torch.no_grad():

    gcn_embedding = gcn_model(
        input_tensor,
        edge_index
    )



gcn_embedding = (
    gcn_embedding
    .numpy()
)



print(
    "GCN Embedding:",
    gcn_embedding.shape
)



# ============================================================
# 7. FEATURE FUSION
# ============================================================


fusion_features = np.concatenate(
    [
        gcn_embedding,
        transformer_embedding
    ],
    axis=1
)



print(
    "Fusion Features:",
    fusion_features.shape
)



# ============================================================
# 8. XGBOOST PREDICTION
# ============================================================


prediction = xgb_model.predict(
    fusion_features
)



risk = int(
    prediction[0]
)



print("\n"+"="*40)


if risk == 0:

    print("ACCIDENT RISK : LOW")


elif risk == 1:

    print("ACCIDENT RISK : MEDIUM")


elif risk == 2:

    print("ACCIDENT RISK : HIGH")


print("="*40)