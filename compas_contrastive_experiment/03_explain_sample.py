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

DISPLAY_NAMES = [
    "Age",
    "Juv. felony count",
    "Juv. misdemeanour count",
    "Other juv. offence count",
    "Prior offence count",
    "Charge degree",
    "Sex",
    "Race",
]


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
        & frame["label"].eq(1).to_numpy()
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

    fig, axes = plt.subplots(2, 1, figsize=(4.6, 5.9), sharey=False)
    for axis, values, title in [
        (axes[0], individual, "(a) Individual: Medium"),
        (axes[1], contrastive, "(b) Contrastive: Medium vs Low"),
    ]:
        order = np.argsort(np.abs(values))
        raw = values[order]
        relative = raw / max(np.abs(raw).max(), 1e-12)
        bars = axis.barh(
            np.asarray(DISPLAY_NAMES)[order],
            relative,
            color=np.where(relative >= 0, "#2E8B57", "#D1495B"),
            height=0.56,
        )
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_xlim(-1.55, 1.55)
        axis.set_xticks([])
        axis.set_title(title, fontsize=11, fontweight="bold", pad=6)
        axis.tick_params(axis="y", labelsize=12)
        for bar, value, length in zip(bars, raw, relative):
            inside = abs(length) >= 0.78
            direction = 1 if length >= 0 else -1
            text_position = length - 0.04 * direction
            if not inside:
                text_position = length + 0.04 * direction
            axis.text(
                text_position,
                bar.get_y() + bar.get_height() / 2,
                f"{value:+.4f}",
                va="center",
                ha=(
                    "right"
                    if inside and length >= 0
                    else "left"
                    if inside
                    else "left"
                    if length >= 0
                    else "right"
                ),
                fontsize=9.5,
                color="white" if inside else "black",
                fontweight="bold",
            )
    fig.subplots_adjust(
        left=0.42,
        right=0.96,
        top=0.96,
        bottom=0.04,
        hspace=0.18,
    )
    fig.savefig(
        OUTPUT_DIR / "gradient_explanations.png",
        dpi=300,
        bbox_inches="tight",
    )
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
