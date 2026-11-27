# ==========================================================
# GCN MODEL FOR ROAD ACCIDENT RISK PREDICTION
# ==========================================================

import pandas as pd
import torch
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

print("="*60)
print("GCN MODEL")
print("="*60)

# ==========================================================
# LOAD DATA
# ==========================================================

x = torch.load("node_features.pt")
edge_index = torch.load("edge_index.pt")
y = torch.load("labels.pt")

print("Node Features :", x.shape)
print("Edge Index    :", edge_index.shape)
print("Labels        :", y.shape)

# ==========================================================
# GRAPH DATA
# ==========================================================

graph = Data(
    x=x,
    edge_index=edge_index,
    y=y
)

# ==========================================================
# DEVICE
# ==========================================================

device = torch.device("cpu")

graph = graph.to(device)

# ==========================================================
# GCN MODEL
# ==========================================================

class GCN(torch.nn.Module):

    def __init__(self,
                 input_dim,
                 hidden_dim,
                 output_dim):

        super().__init__()

        self.conv1 = GCNConv(
            input_dim,
            hidden_dim
        )

        self.conv2 = GCNConv(
            hidden_dim,
            output_dim
        )

    def forward(self,data):

        x = data.x
        edge_index = data.edge_index

        x = self.conv1(
            x,
            edge_index
        )

        x = F.relu(x)

        x = F.dropout(
            x,
            p=0.3,
            training=self.training
        )

        x = self.conv2(
            x,
            edge_index
        )

        return x

# ==========================================================
# MODEL
# ==========================================================

model = GCN(
    input_dim=x.shape[1],
    hidden_dim=64,
    output_dim=len(torch.unique(y))
)

model = model.to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

criterion = torch.nn.CrossEntropyLoss()

# ==========================================================
# TRAIN
# ==========================================================

print("\nTraining Started...\n")

epochs = 100

for epoch in range(epochs):

    model.train()

    optimizer.zero_grad()

    output = model(graph)

    loss = criterion(
        output,
        graph.y
    )

    loss.backward()

    optimizer.step()

    if (epoch+1)%10==0:

        pred = output.argmax(dim=1)

        acc = (
            pred==graph.y
        ).sum().item()/len(graph.y)

        print(
            f"Epoch {epoch+1:03d}",
            "Loss:",
            round(loss.item(),4),
            "Accuracy:",
            round(acc*100,2)
        )

print("\nTraining Completed")

# ==========================================================
# EVALUATION
# ==========================================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

model.eval()

with torch.no_grad():

    logits = model(graph)

    predictions = logits.argmax(dim=1).cpu().numpy()

    actual = graph.y.cpu().numpy()

# ==========================================================
# METRICS
# ==========================================================

accuracy = accuracy_score(actual, predictions)

precision = precision_score(
    actual,
    predictions,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    actual,
    predictions,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    actual,
    predictions,
    average="weighted",
    zero_division=0
)

print("\n" + "="*60)
print("GCN RESULTS")
print("="*60)

print(f"Accuracy : {accuracy*100:.2f}%")
print(f"Precision: {precision*100:.2f}%")
print(f"Recall   : {recall*100:.2f}%")
print(f"F1 Score : {f1*100:.2f}%")

print("\nClassification Report\n")
print(classification_report(actual, predictions))

# ==========================================================
# CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(actual, predictions)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("GCN Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.tight_layout()

plt.savefig("gcn_confusion_matrix.png")

plt.show()

# ==========================================================
# SAVE MODEL
# ==========================================================

torch.save(
    model.state_dict(),
    "gcn_model.pth"
)

print("\nModel Saved")

# ==========================================================
# EXTRACT EMBEDDINGS
# ==========================================================

class GCNEmbedding(torch.nn.Module):

    def __init__(self, model):

        super().__init__()

        self.conv1 = model.conv1

    def forward(self, data):

        x = self.conv1(
            data.x,
            data.edge_index
        )

        x = F.relu(x)

        return x

embedding_model = GCNEmbedding(model)

embedding_model.eval()

with torch.no_grad():

    embeddings = embedding_model(graph)

embedding_df = pd.DataFrame(
    embeddings.cpu().numpy()
)

embedding_df.to_csv(
    "gnn_embeddings.csv",
    index=False
)

print("Embeddings Saved")

print("gnn_embeddings.csv")

print("gcn_model.pth")

print("="*60)

torch.save(
    model.state_dict(),
    "gcn_model.pth"
)

print("\nModel Saved")

embedding_model = GCNEmbedding(model)

embedding_model.eval()

with torch.no_grad():
    embeddings = embedding_model(graph)

embedding_df = pd.DataFrame(
    embeddings.cpu().numpy()
)

embedding_df.to_csv(
    "gnn_embeddings.csv",
    index=False
)

print("Embeddings Saved")
print("gnn_embeddings.csv")
print("gcn_model.pth")

print("="*60)