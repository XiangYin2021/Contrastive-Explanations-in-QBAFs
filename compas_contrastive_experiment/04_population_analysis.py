"""Aggregate the exact statistics reported for the 141 race-flip samples."""

import numpy as np

from common import (
    FEATURES,
    RACE_INDEX,
    encode,
    input_gradients,
    load_data_and_splits,
    load_model,
    predict,
)


def main():
    data, _, _, test = load_data_and_splits()
    frame = data.iloc[test].reset_index(drop=True)
    model, checkpoint = load_model()
    minimum, maximum = checkpoint["minimum"], checkpoint["maximum"]
    african_american = frame.copy()
    african_american["race_african_american"] = 1
    caucasian = frame.copy()
    caucasian["race_african_american"] = 0
    x_aa = encode(african_american, minimum, maximum)
    x_caucasian = encode(caucasian, minimum, maximum)
    prediction_aa, _ = predict(model, x_aa)
    prediction_caucasian, _ = predict(model, x_caucasian)

    # Correctly predicted controlled Low->Medium cases whose prediction
    # returns to Low when only race is changed to Caucasian.
    selected = (
        frame["bias_transition"].eq("Low->Medium").to_numpy()
        & (prediction_aa == 1)
        & (prediction_caucasian == 0)
    )
    individual, contrastive = [], []
    for sample in x_aa[selected]:
        individual.append(input_gradients(model, sample, target=1))
        contrastive.append(
            input_gradients(model, sample, target=1, contrast=0)
        )
    individual = np.asarray(individual)
    contrastive = np.asarray(contrastive)

    individual_race = individual[:, RACE_INDEX]
    contrastive_race = contrastive[:, RACE_INDEX]
    individual_ranks = 1 + (
        np.abs(individual) > np.abs(individual_race[:, None])
    ).sum(axis=1)
    contrastive_ranks = 1 + (
        np.abs(contrastive) > np.abs(contrastive_race[:, None])
    ).sum(axis=1)

    print(f"number of samples: {selected.sum()}")
    print(f"number of features: {len(FEATURES)}")
    print(
        f"mean signed individual race gradient: "
        f"{individual_race.mean():.4f}"
    )
    print(
        f"mean signed contrastive race gradient: "
        f"{contrastive_race.mean():.4f}"
    )
    print(
        f"mean signed increase: "
        f"{(contrastive_race - individual_race).mean():.4f}"
    )
    print(
        f"mean absolute individual race gradient: "
        f"{np.abs(individual_race).mean():.4f}"
    )
    print(
        f"mean absolute contrastive race gradient: "
        f"{np.abs(contrastive_race).mean():.4f}"
    )
    print(
        f"positive contrastive gradients: "
        f"{(contrastive_race > 0).mean():.2%}"
    )
    print(f"mean individual race rank: {individual_ranks.mean():.2f}")
    print(f"mean contrastive race rank: {contrastive_ranks.mean():.2f}")


if __name__ == "__main__":
    main()
