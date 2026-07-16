"""Train the 8-16-3 MLP on the controlled-bias COMPAS labels."""

import copy

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import (
    FEATURES,
    MODEL_PATH,
    NUMERIC_FEATURES,
    OUTPUT_DIR,
    MLP,
    encode,
    load_data_and_splits,
    predict,
)


SEED = 41


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    data, train, validation, test = load_data_and_splits()
    minimum = data.iloc[train][NUMERIC_FEATURES].min().to_numpy(
        dtype=np.float32
    )
    maximum = data.iloc[train][NUMERIC_FEATURES].max().to_numpy(
        dtype=np.float32
    )
    x_train = encode(data.iloc[train], minimum, maximum)
    x_validation = encode(data.iloc[validation], minimum, maximum)
    x_test = encode(data.iloc[test], minimum, maximum)
    y_train = data.iloc[train]["label"].to_numpy()
    y_validation = data.iloc[validation]["label"].to_numpy()
    y_test = data.iloc[test]["label"].to_numpy()

    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        TensorDataset(
            torch.tensor(x_train), torch.tensor(y_train, dtype=torch.long)
        ),
        batch_size=128,
        shuffle=True,
        generator=generator,
    )
    model = MLP()
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.002, weight_decay=1e-4
    )
    best_loss, best_state, patience = np.inf, None, 50

    for _ in range(400):
        model.train()
        for inputs, labels in loader:
            optimizer.zero_grad()
            loss_function(model(inputs), labels).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = loss_function(
                model(torch.tensor(x_validation)),
                torch.tensor(y_validation, dtype=torch.long),
            ).item()
        if validation_loss < best_loss - 1e-5:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            patience = 50
        else:
            patience -= 1
        if patience == 0:
            break

    model.load_state_dict(best_state)
    prediction, _ = predict(model, x_test)
    metrics = {
        "accuracy": accuracy_score(y_test, prediction),
        "macro_f1": f1_score(y_test, prediction, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y_test, prediction),
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "features": FEATURES,
            "minimum": minimum,
            "maximum": maximum,
            "metrics": metrics,
        },
        MODEL_PATH,
    )
    print(metrics)


if __name__ == "__main__":
    main()
