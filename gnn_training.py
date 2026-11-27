# ============================================================
# STEP 7: GNN TRAINING - GRAPH ATTENTION NETWORK (GAT)
# INDIAN ROAD ACCIDENT RISK PREDICTION
# ============================================================

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.nn import GATConv

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


print("=" * 70)
print("GNN TRAINING - GRAPH ATTENTION NETWORK")
print("=" * 70)


# ============================================================
# 1. LOAD GRAPH NODES
# ============================================================

nodes = pd.read_csv(
    "graph_nodes.csv"
)

edges = pd.read_csv(
    "graph_edges.csv"
)

print("\nGraph Nodes Shape:")
print(nodes.shape)

print("\nGraph Edges Shape:")
print(edges.shape)


# ============================================================
# 2. CHECK REQUIRED COLUMNS
# ============================================================

required_node_columns = [

    "node_id",
    "latitude_region",
    "longitude_region",
    "accident_count",
    "average_risk_score",
    "average_severity"

]

for column in required_node_columns:

    if column not in nodes.columns:

        raise ValueError(
            f"Missing node column: {column}"
        )


# ============================================================
# 3. CREATE NODE FEATURES
# ============================================================

# These features represent spatial accident characteristics.

feature_columns = [

    "latitude_region",
    "longitude_region",
    "accident_count",
    "average_risk_score",
    "average_severity"

]


X = nodes[
    feature_columns
].copy()


# ============================================================
# 4. CREATE RISK LABELS
# ============================================================

# Risk categories:
#
# 0 = Low
# 1 = Medium
# 2 = High
#
# Risk is based on average risk score.

def create_risk_label(score):

    if score < 0.33:

        return 0

    elif score < 0.66:

        return 1

    else:

        return 2


nodes["risk_label"] = (

    nodes[
        "average_risk_score"
    ]
    .apply(
        create_risk_label
    )

)


y = nodes[
    "risk_label"
].values


print("\nNode Risk Distribution:")

print(

    pd.Series(y)
    .value_counts()
    .sort_index()

)


# ============================================================
# 5. SCALE NODE FEATURES
# ============================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(
    X
)


# Convert to PyTorch tensor

x = torch.tensor(

    X_scaled,

    dtype=torch.float

)


# Convert labels to tensor

y_tensor = torch.tensor(

    y,

    dtype=torch.long

)


# ============================================================
# 6. CREATE GRAPH EDGE INDEX
# ============================================================

# PyTorch Geometric expects:
#
# edge_index shape:
# [2, number_of_edges]

edge_index = torch.tensor(

    edges[
        [
            "source",
            "target"
        ]
    ]
    .values
    .T,

    dtype=torch.long

)


# ============================================================
# 7. CREATE TRAIN / TEST MASKS
# ============================================================

num_nodes = len(nodes)

torch.manual_seed(42)

indices = torch.randperm(
    num_nodes
)


train_size = int(
    0.80 * num_nodes
)


train_indices = indices[
    :train_size
]

test_indices = indices[
    train_size:
]


train_mask = torch.zeros(

    num_nodes,

    dtype=torch.bool

)

test_mask = torch.zeros(

    num_nodes,

    dtype=torch.bool

)


train_mask[
    train_indices
] = True


test_mask[
    test_indices
] = True


# ============================================================
# 8. CREATE PYTORCH GEOMETRIC DATA
# ============================================================

data = Data(

    x=x,

    edge_index=edge_index,

    y=y_tensor

)

data.train_mask = train_mask

data.test_mask = test_mask


print("\nGraph Data:")

print(data)


# ============================================================
# 9. DEFINE GAT MODEL
# ============================================================

class GATModel(
    nn.Module
):

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim
    ):

        super().__init__()


        self.gat1 = GATConv(

            input_dim,

            hidden_dim,

            heads=4,

            dropout=0.2

        )


        self.gat2 = GATConv(

            hidden_dim * 4,

            hidden_dim,

            heads=1,

            dropout=0.2

        )


        self.classifier = nn.Linear(

            hidden_dim,

            output_dim

        )


    def forward(
        self,
        data
    ):

        x = data.x

        edge_index = data.edge_index


        # First GAT layer

        x = self.gat1(

            x,

            edge_index

        )


        x = F.elu(
            x
        )


        x = F.dropout(

            x,

            p=0.2,

            training=self.training

        )


        # Second GAT layer

        x = self.gat2(

            x,

            edge_index

        )


        x = F.elu(
            x
        )


        # Save spatial embeddings

        embeddings = x


        # Classification

        output = self.classifier(

            x

        )


        return output, embeddings


# ============================================================
# 10. CREATE MODEL
# ============================================================

input_dim = X.shape[1]

hidden_dim = 64

output_dim = 3


model = GATModel(

    input_dim,

    hidden_dim,

    output_dim

)


print("\nGAT Model:")

print(model)


# ============================================================
# 11. CLASS WEIGHTS
# ============================================================

# Calculate class weights
# to reduce the effect of class imbalance.

class_counts = np.bincount(

    y[
        train_indices.numpy()
    ]

)


class_weights = (

    len(
        train_indices
    )

    /

    (
        len(class_counts)
        *
        class_counts
    )

)


class_weights = torch.tensor(

    class_weights,

    dtype=torch.float

)


print("\nClass Weights:")

print(
    class_weights
)


# ============================================================
# 12. LOSS AND OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss(

    weight=class_weights

)


optimizer = torch.optim.Adam(

    model.parameters(),

    lr=0.005,

    weight_decay=5e-4

)


# ============================================================
# 13. TRAIN GNN
# ============================================================

EPOCHS = 200


print(
    "\nStarting GNN Training..."
)


for epoch in range(

    1,

    EPOCHS + 1

):

    model.train()


    optimizer.zero_grad()


    output, embeddings = model(

        data

    )


    loss = criterion(

        output[
            data.train_mask
        ],

        data.y[
            data.train_mask
        ]

    )


    loss.backward()


    optimizer.step()


    if epoch % 20 == 0:

        model.eval()


        with torch.no_grad():

            predictions = (

                output
                .argmax(
                    dim=1
                )

            )


            train_accuracy = (

                (
                    predictions[
                        data.train_mask
                    ]

                    ==

                    data.y[
                        data.train_mask
                    ]

                )
                .float()
                .mean()
                .item()

            )


        print(

            f"Epoch {epoch:03d} | "

            f"Loss: {loss.item():.4f} | "

            f"Train Accuracy: "

            f"{train_accuracy:.4f}"

        )


# ============================================================
# 14. EVALUATE GNN
# ============================================================

model.eval()


with torch.no_grad():

    output, embeddings = model(

        data

    )


    predictions = (

        output
        .argmax(
            dim=1
        )

        .cpu()
        .numpy()

    )


    actual = (

        data.y
        .cpu()
        .numpy()

    )


# Test predictions

y_true = actual[
    test_mask.numpy()
]


y_pred = predictions[
    test_mask.numpy()
]


# ============================================================
# 15. CALCULATE METRICS
# ============================================================

accuracy = accuracy_score(

    y_true,

    y_pred

)


precision = precision_score(

    y_true,

    y_pred,

    average="weighted",

    zero_division=0

)


recall = recall_score(

    y_true,

    y_pred,

    average="weighted",

    zero_division=0

)


f1 = f1_score(

    y_true,

    y_pred,

    average="weighted",

    zero_division=0

)


print(
    "\n" + "=" * 70
)

print(
    "GNN PERFORMANCE"
)

print(
    "=" * 70
)


print(

    f"\nAccuracy  : "
    f"{accuracy:.4f}"

)


print(

    f"Precision : "
    f"{precision:.4f}"

)


print(

    f"Recall    : "
    f"{recall:.4f}"

)


print(

    f"F1-Score  : "
    f"{f1:.4f}"

)


# ============================================================
# 16. CLASSIFICATION REPORT
# ============================================================

print(
    "\nClassification Report:"
)


print(

    classification_report(

        y_true,

        y_pred,

        target_names=[

            "Low",

            "Medium",

            "High"

        ],

        zero_division=0

    )

)


# ============================================================
# 17. CONFUSION MATRIX
# ============================================================

print(
    "\nConfusion Matrix:"
)


print(

    confusion_matrix(

        y_true,

        y_pred

    )

)


# ============================================================
# 18. SAVE GNN EMBEDDINGS
# ============================================================

embeddings_np = (

    embeddings
    .detach()
    .cpu()
    .numpy()

)


embedding_columns = [

    f"gnn_embedding_{i}"

    for i in range(

        embeddings_np.shape[1]

    )

]


embeddings_df = pd.DataFrame(

    embeddings_np,

    columns=embedding_columns

)


embeddings_df[
    "node_id"
] = nodes[
    "node_id"
]


embeddings_df.to_csv(

    "gnn_embeddings.csv",

    index=False

)


# ============================================================
# 19. SAVE GNN PREDICTIONS
# ============================================================

predictions_df = nodes[

    [

        "node_id",

        "latitude_region",

        "longitude_region",

        "accident_count"

    ]

].copy()


predictions_df[
    "actual_risk"
] = actual


predictions_df[
    "predicted_risk"
] = predictions


predictions_df.to_csv(

    "gnn_predictions.csv",

    index=False

)


# ============================================================
# 20. SAVE MODEL
# ============================================================

torch.save(

    model.state_dict(),

    "gat_model.pth"

)


# ============================================================
# 21. COMPLETION
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "GNN TRAINING COMPLETED SUCCESSFULLY"
)

print(
    "=" * 70
)


print(
    "\nGenerated Files:"
)

print(
    "1. gnn_embeddings.csv"
)

print(
    "2. gnn_predictions.csv"
)

print(
    "3. gat_model.pth"
)