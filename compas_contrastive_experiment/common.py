"""Shared definitions for the controlled-bias COMPAS experiment."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
DATA_PATH = DATA_DIR / "compas_controlled_bias.csv"
SPLIT_PATH = DATA_DIR / "split_indices.npz"
MODEL_PATH = OUTPUT_DIR / "model.pt"

NUMERIC_FEATURES = [
    "age",
    "juv_fel_count",
    "juv_misd_count",
    "juv_other_count",
    "priors_count",
]
BINARY_FEATURES = [
    "charge_felony",
    "sex_female",
    "race_african_american",
]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES
CLASS_NAMES = ["Low", "Medium", "High"]
RACE_INDEX = FEATURES.index("race_african_american")


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(len(FEATURES), 16),
            nn.ReLU(),
            nn.Linear(16, len(CLASS_NAMES)),
        )

    def forward(self, inputs):
        return self.network(inputs)


def load_data_and_splits():
    data = pd.read_csv(DATA_PATH)
    splits = np.load(SPLIT_PATH)
    return data, splits["train"], splits["validation"], splits["test"]


def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = MLP()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def encode(frame, minimum, maximum):
    numeric = frame[NUMERIC_FEATURES].to_numpy(dtype=np.float32)
    denominator = np.maximum(maximum - minimum, 1e-12)
    numeric = np.clip((numeric - minimum) / denominator, 0.0, 1.0)
    binary = frame[BINARY_FEATURES].to_numpy(dtype=np.float32)
    return np.column_stack([numeric, binary]).astype(np.float32)


def predict(model, inputs):
    with torch.no_grad():
        probabilities = torch.softmax(
            model(torch.tensor(inputs, dtype=torch.float32)), dim=1
        )
    return probabilities.argmax(dim=1).numpy(), probabilities.numpy()


def input_gradients(model, encoded_sample, target, contrast=None):
    """Return d p(target)/dx or d[p(target)-p(contrast)]/dx."""
    inputs = torch.tensor(
        encoded_sample[None, :], dtype=torch.float32, requires_grad=True
    )
    probabilities = torch.softmax(model(inputs), dim=1)
    quantity = probabilities[0, target]
    if contrast is not None:
        quantity = quantity - probabilities[0, contrast]
    return (
        torch.autograd.grad(quantity, inputs)[0][0].detach().cpu().numpy()
    )
