# ============================================================
# FEATURE FUSION - GCN + TRANSFORMER
# ============================================================

import pandas as pd

print("="*60)
print("FEATURE FUSION : GCN + TRANSFORMER")
print("="*60)


# ============================================================
# 1. LOAD EMBEDDINGS
# ============================================================

gnn = pd.read_csv(
    "gnn_embeddings.csv"
)

transformer = pd.read_csv(
    "transformer_embeddings.csv"
)


print("\nFiles Loaded")

print("GNN Shape :", gnn.shape)
print("Transformer Shape :", transformer.shape)



# ============================================================
# 2. CHECK SAMPLE ALIGNMENT
# ============================================================

if len(gnn) != len(transformer):

    raise Exception(
        "GNN and Transformer samples are not equal"
    )


print("\nSamples Matched :", len(gnn))



# ============================================================
# 3. FEATURE CONCATENATION
# ============================================================


fusion = pd.concat(
    [
        gnn,
        transformer
    ],
    axis=1
)


print("\nFusion Feature Shape :")
print(fusion.shape)



# ============================================================
# 4. SAVE FUSED FEATURES
# ============================================================


fusion.to_csv(
    "fusion_features.csv",
    index=False
)


print("\nSaved Successfully")

print("fusion_features.csv")


print("="*60)
print("FEATURE FUSION COMPLETED")
print("="*60)