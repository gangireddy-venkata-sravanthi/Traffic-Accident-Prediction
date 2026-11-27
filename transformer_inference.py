# ==========================================================
# TRANSFORMER REAL-TIME INFERENCE
# TRAINING-FREE
# ==========================================================

import torch
import torch.nn as nn
import pandas as pd

print("=" * 60)
print("TRANSFORMER REAL-TIME INFERENCE")
print("=" * 60)

# ==========================================================
# SETTINGS - MUST MATCH TRAINING MODEL
# ==========================================================

INPUT_DIM = 33
EMBED_DIM = 64
NUM_HEADS = 4
NUM_LAYERS = 2
FF_DIM = 256

# ==========================================================
# TRANSFORMER MODEL
# ==========================================================

class TransformerModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.embedding = nn.Linear(
            INPUT_DIM,
            EMBED_DIM
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=EMBED_DIM,
            nhead=NUM_HEADS,
            dim_feedforward=FF_DIM,
            dropout=0.1,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=NUM_LAYERS
        )

    def forward(self, x):

        # [batch, 33]
        x = self.embedding(x)

        # [batch, 1, 64]
        x = x.unsqueeze(1)

        # Transformer
        x = self.transformer(x)

        # [batch, 64]
        x = x.squeeze(1)

        return x


# ==========================================================
# LOAD TRAINED MODEL
# ==========================================================

model = TransformerModel()

try:

    checkpoint = torch.load(
        "transformer_model.pth",
        map_location="cpu"
    )

    model.load_state_dict(checkpoint)

except Exception as e:

    print("\nERROR LOADING TRANSFORMER MODEL")
    print(e)
    print("\nCheck transformer_model.py architecture.")
    raise SystemExit


model.eval()

print("Transformer Model Loaded Successfully")


# ==========================================================
# LOAD REAL-TIME DATA
# ==========================================================

try:

    weather = pd.read_csv(
        "realtime_weather.csv"
    )

    traffic = pd.read_csv(
        "realtime_traffic.csv"
    )

except FileNotFoundError as e:

    print("\nRequired file not found:")
    print(e)

    raise SystemExit


print("Weather Data Loaded")
print("Traffic Data Loaded")


# ==========================================================
# DISPLAY LIVE DATA
# ==========================================================

temperature = float(
    weather["Temperature"].iloc[0]
)

humidity = float(
    weather["Humidity"].iloc[0]
)

visibility = float(
    weather["Visibility"].iloc[0]
)

wind_speed = float(
    weather["WindSpeed"].iloc[0]
)

current_speed = float(
    traffic["CurrentSpeed"].iloc[0]
)

free_flow_speed = float(
    traffic["FreeFlowSpeed"].iloc[0]
)


print("\nLive Weather")
print("Temperature :", temperature)
print("Humidity    :", humidity)
print("Visibility  :", visibility)
print("Wind Speed  :", wind_speed)

print("\nLive Traffic")
print("Current Speed :", current_speed)
print("Free Flow Speed :", free_flow_speed)


# ==========================================================
# CREATE 33-DIMENSION INPUT
# ==========================================================

sample = torch.zeros(
    (1, INPUT_DIM),
    dtype=torch.float32
)

# ----------------------------------------------------------
# IMPORTANT
# ----------------------------------------------------------
# These positions must correspond to the feature ordering
# used when transformer_model.py was trained.
#
# We populate the known real-time values and leave
# unavailable features as 0.
# ----------------------------------------------------------

sample[0, 0] = temperature
sample[0, 1] = humidity
sample[0, 2] = visibility
sample[0, 3] = wind_speed
sample[0, 4] = current_speed
sample[0, 5] = free_flow_speed


# ==========================================================
# GENERATE EMBEDDING
# ==========================================================

with torch.no_grad():

    embedding = model(sample)


# ==========================================================
# CONVERT TO NUMPY
# ==========================================================

embedding = embedding.cpu().numpy()


print("\nEmbedding Shape :", embedding.shape)


# ==========================================================
# SAVE EMBEDDING
# ==========================================================

embedding_df = pd.DataFrame(
    embedding
)

embedding_df.to_csv(
    "realtime_transformer_embedding.csv",
    index=False
)


print("\nSaved Successfully")

print(
    "realtime_transformer_embedding.csv"
)

print("=" * 60)