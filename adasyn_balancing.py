# ==========================================================
# ADASYN BALANCING
# ==========================================================

import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from imblearn.over_sampling import ADASYN

print("=" * 60)
print("ADASYN BALANCING")
print("=" * 60)

# ==========================================================
# LOAD DATA
# ==========================================================

X_train = pd.read_csv("X_train.csv")
y_train = pd.read_csv("y_train.csv").iloc[:, 0]

print("\nOriginal Shape")
print(X_train.shape)

print("\nOriginal Class Distribution")
print(Counter(y_train))

# ==========================================================
# APPLY ADASYN
# ==========================================================

adasyn = ADASYN(
    sampling_strategy="auto",
    random_state=42,
    n_neighbors=5
)

X_resampled, y_resampled = adasyn.fit_resample(X_train, y_train)

print("\nBalanced Shape")
print(X_resampled.shape)

print("\nBalanced Class Distribution")
print(Counter(y_resampled))

# ==========================================================
# SAVE
# ==========================================================

pd.DataFrame(
    X_resampled,
    columns=X_train.columns
).to_csv(
    "X_train_balanced.csv",
    index=False
)

pd.DataFrame(
    {"risk_category": y_resampled}
).to_csv(
    "y_train_balanced.csv",
    index=False
)

print("\nBalanced Dataset Saved Successfully")

# ==========================================================
# GRAPH
# ==========================================================

before = Counter(y_train)
after = Counter(y_resampled)

plt.figure(figsize=(8,5))

plt.bar(
    before.keys(),
    before.values(),
    width=0.4,
    label="Before"
)

plt.bar(
    after.keys(),
    after.values(),
    width=0.2,
    label="After"
)

plt.xlabel("Risk Category")
plt.ylabel("Samples")
plt.title("ADASYN Balancing")
plt.legend()

plt.savefig("adasyn_distribution.png")

plt.show()

print("=" * 60)