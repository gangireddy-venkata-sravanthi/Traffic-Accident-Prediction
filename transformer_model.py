# ==========================================================
# TRANSFORMER EMBEDDING MODEL (BALANCED DATASET)
# ==========================================================

import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

print("=" * 60)
print("TRANSFORMER EMBEDDING MODEL (BALANCED DATASET)")
print("=" * 60)

# ==========================================================
# LOAD BALANCED DATA
# ==========================================================

X = pd.read_csv("X_train_balanced.csv")
y = pd.read_csv("y_train_balanced.csv")

print("\nBalanced Dataset Loaded")
print("X Shape :", X.shape)
print("y Shape :", y.shape)

# ==========================================================
# KEEP ONLY NUMERIC FEATURES
# ==========================================================

X = X.select_dtypes(include=["int64", "float64"])

print("\nNumeric Feature Shape :", X.shape)

# ==========================================================
# NORMALIZE FEATURES
# ==========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_tensor = torch.tensor(
    X_scaled,
    dtype=torch.float32
)

# ==========================================================
# TRANSFORMER MODEL
# ==========================================================

class TransformerEmbedding(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.embedding = nn.Linear(input_dim, 64)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=256,
            dropout=0.2,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

    def forward(self, x):

        x = self.embedding(x)

        # Sequence length = 1
        x = x.unsqueeze(1)

        x = self.transformer(x)

        x = x.squeeze(1)

        return x

# ==========================================================
# CREATE MODEL
# ==========================================================

model = TransformerEmbedding(
    input_dim=X_tensor.shape[1]
)

model.eval()

print("\nGenerating Transformer Embeddings...")

# ==========================================================
# GENERATE EMBEDDINGS
# ==========================================================

with torch.no_grad():

    embeddings = model(X_tensor)

embeddings = embeddings.numpy()

print("Embedding Shape :", embeddings.shape)

# ==========================================================
# SAVE EMBEDDINGS
# ==========================================================

embedding_df = pd.DataFrame(embeddings)

embedding_df.to_csv(
    "transformer_embeddings.csv",
    index=False
)

# ==========================================================
# SAVE MODEL
# ==========================================================

torch.save(
    model.state_dict(),
    "transformer_model.pth"
)

print("\nSaved Successfully")

print("transformer_embeddings.csv")
print("transformer_model.pth")

print("=" * 60)