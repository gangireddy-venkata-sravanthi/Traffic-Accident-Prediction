# ============================================================
# STEP 5: BALANCE TRAINING DATA USING ADASYN
# INDIAN ROAD ACCIDENT RISK PREDICTION
# ============================================================

import pandas as pd
import numpy as np

from imblearn.over_sampling import ADASYN

print("=" * 70)
print("ADASYN CLASS BALANCING")
print("=" * 70)


# ============================================================
# 1. LOAD TRAINING DATA
# ============================================================

X_train = pd.read_csv(
    "X_train.csv"
)

y_train_df = pd.read_csv(
    "y_train.csv"
)

# Convert target column to 1D array
y_train = y_train_df[
    "risk_category"
].values


print("\nOriginal Training Data Shape:")
print(
    X_train.shape
)


# ============================================================
# 2. DISPLAY ORIGINAL CLASS DISTRIBUTION
# ============================================================

print("\nOriginal Class Distribution:")

original_distribution = pd.Series(
    y_train
).value_counts().sort_index()

print(
    original_distribution
)


# ============================================================
# 3. DISPLAY CLASS PERCENTAGE
# ============================================================

print("\nOriginal Class Percentage:")

original_percentage = (

    pd.Series(y_train)
    .value_counts(
        normalize=True
    )
    .sort_index()
    * 100

).round(2)

print(
    original_percentage
)


# ============================================================
# 4. APPLY ADASYN
# ============================================================

print(
    "\nApplying ADASYN..."
)

adasyn = ADASYN(

    sampling_strategy="auto",

    random_state=42,

    n_neighbors=5

)


X_train_balanced, y_train_balanced = (

    adasyn.fit_resample(

        X_train,

        y_train

    )

)


# ============================================================
# 5. DISPLAY BALANCED DATA SHAPE
# ============================================================

print(
    "\nBalanced Training Data Shape:"
)

print(
    X_train_balanced.shape
)


# ============================================================
# 6. DISPLAY BALANCED CLASS DISTRIBUTION
# ============================================================

print(
    "\nBalanced Class Distribution:"
)

balanced_distribution = (

    pd.Series(
        y_train_balanced
    )
    .value_counts()
    .sort_index()

)

print(
    balanced_distribution
)


# ============================================================
# 7. DISPLAY BALANCED CLASS PERCENTAGE
# ============================================================

print(
    "\nBalanced Class Percentage:"
)

balanced_percentage = (

    pd.Series(
        y_train_balanced
    )
    .value_counts(
        normalize=True
    )
    .sort_index()
    * 100

).round(2)

print(
    balanced_percentage
)


# ============================================================
# 8. SAVE BALANCED TRAINING DATA
# ============================================================

X_train_balanced = pd.DataFrame(

    X_train_balanced,

    columns=X_train.columns

)


y_train_balanced = pd.DataFrame({

    "risk_category":
    y_train_balanced

})


X_train_balanced.to_csv(

    "X_train_balanced.csv",

    index=False

)


y_train_balanced.to_csv(

    "y_train_balanced.csv",

    index=False

)


# ============================================================
# 9. COMPLETION MESSAGE
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "ADASYN BALANCING COMPLETED SUCCESSFULLY"
)

print(
    "=" * 70
)


print(
    "\nGenerated Files:"
)

print(
    "1. X_train_balanced.csv"
)

print(
    "2. y_train_balanced.csv"
)


print(
    "\nTest Data Remains Unchanged:"
)

print(
    "X_test.csv"
)

print(
    "y_test.csv"
)