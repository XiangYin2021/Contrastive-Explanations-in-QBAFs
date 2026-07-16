"""Select an illustrative sample, calculate gradients, and create Figure X."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    CLASS_NAMES,
    FEATURES,
    OUTPUT_DIR,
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
    prediction_aa, probability_aa = predict(model, x_aa)
    prediction_caucasian, probability_caucasian = predict(
        model, x_caucasian
    )

    candidates = np.flatnonzero(
        frame["race_african_american"].eq(1).to_numpy()
        & frame["original_label"].eq(1).to_numpy()
        & (prediction_aa == 1)
        & (prediction_caucasian == 0)
    )
    if len(candidates) == 0:
        raise RuntimeError("No Medium-to-Low race-flip sample found.")

    # Choose the case where race is least visible individually but most
    # visible contrastively. The population analysis avoids relying on this
    # illustrative selection for the general conclusion.
    cases = []
    for position in candidates:
        individual = input_gradients(model, x_aa[position], target=1)
        contrastive = input_gradients(
            model, x_aa[position], target=1, contrast=0
        )
        individual_rank = 1 + np.sum(
            np.abs(individual) > abs(individual[RACE_INDEX])
        )
        contrastive_rank = 1 + np.sum(
            np.abs(contrastive) > abs(contrastive[RACE_INDEX])
        )
        contrastive_share = abs(contrastive[RACE_INDEX]) / np.abs(
            contrastive
        ).sum()
        two_sided_margin = min(
            probability_aa[position, 1] - probability_aa[position, 0],
            probability_caucasian[position, 0]
            - probability_caucasian[position, 1],
        )
        cases.append(
            (
                contrastive_rank,
                -individual_rank,
                -contrastive_share,
                -(individual_rank - contrastive_rank),
                -two_sided_margin,
                position,
                individual,
                contrastive,
            )
        )
    *_, position, individual, contrastive = min(cases)

    result = pd.DataFrame(
        {
            "feature": FEATURES,
            "individual_medium": individual,
            "contrastive_medium_over_low": contrastive,
        }
    )
    result.to_csv(OUTPUT_DIR / "selected_sample_gradients.csv", index=False)

    order = np.argsort(np.abs(individual))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for axis, values, title in [
        (axes[0], individual, "(a) Individual: Medium"),
        (axes[1], contrastive, "(b) Contrastive: Medium over Low"),
    ]:
        raw = values[order]
        relative = raw / max(np.abs(raw).max(), 1e-12)
        bars = axis.barh(
            np.asarray(FEATURES)[order],
            relative,
            color=np.where(relative >= 0, "#2E8B57", "#D1495B"),
        )
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_xticks([])
        axis.set_title(title)
        for bar, value, length in zip(bars, raw, relative):
            axis.text(
                length + (0.03 if length >= 0 else -0.03),
                bar.get_y() + bar.get_height() / 2,
                f"{value:+.4f}",
                va="center",
                ha="left" if length >= 0 else "right",
                fontsize=8,
            )
    fig.supxlabel(
        "Bar lengths are scaled within each panel; labels show raw gradients"
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "gradient_explanations.png", dpi=240)
    plt.close(fig)

    print(f"source_index: {frame.iloc[position]['source_index']}")
    print(
        "African-American probabilities:",
        dict(zip(CLASS_NAMES, probability_aa[position])),
    )
    print(
        "Caucasian probabilities:",
        dict(zip(CLASS_NAMES, probability_caucasian[position])),
    )
    print(f"individual race gradient: {individual[RACE_INDEX]:+.6f}")
    print(f"contrastive race gradient: {contrastive[RACE_INDEX]:+.6f}")


if __name__ == "__main__":
    main()
