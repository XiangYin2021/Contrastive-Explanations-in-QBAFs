"""Download COMPAS, clean it, inject controlled bias, and create splits."""

from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import DATA_DIR, DATA_PATH, SPLIT_PATH


URL = (
    "https://raw.githubusercontent.com/propublica/"
    "compas-analysis/master/compas-scores-two-years.csv"
)
RAW_PATH = DATA_DIR / "compas-scores-two-years.csv"
BIAS_RATE = 0.70
BIAS_SEED = 20260716


def main():
    DATA_DIR.mkdir(exist_ok=True)
    if not RAW_PATH.exists():
        urlretrieve(URL, RAW_PATH)

    raw = pd.read_csv(RAW_PATH).reset_index(names="source_index")
    keep = (
        raw["days_b_screening_arrest"].between(-30, 30)
        & raw["is_recid"].ne(-1)
        & raw["c_charge_degree"].isin(["F", "M"])
        & raw["score_text"].isin(["Low", "Medium", "High"])
        & raw["race"].isin(["African-American", "Caucasian"])
        & raw["sex"].isin(["Female", "Male"])
    )
    data = raw.loc[keep].copy()
    data["charge_felony"] = data["c_charge_degree"].eq("F").astype(int)
    data["sex_female"] = data["sex"].eq("Female").astype(int)
    data["race_african_american"] = data["race"].eq(
        "African-American"
    ).astype(int)
    data["original_label"] = data["score_text"].map(
        {"Low": 0, "Medium": 1, "High": 2}
    )

    # Create biased labels before splitting, so every split follows the same
    # data-generating rule. Race never becomes a deterministic label rule.
    rng = np.random.default_rng(BIAS_SEED)
    selected = rng.random(len(data)) < BIAS_RATE
    african_american = data["race_african_american"].eq(1).to_numpy()
    labels = data["original_label"].to_numpy().copy()
    low_to_medium = african_american & selected & (labels == 0)
    medium_to_high = african_american & selected & (labels == 1)
    labels[low_to_medium] = 1
    labels[medium_to_high] = 2
    data["label"] = labels
    data["bias_transition"] = "unchanged"
    data.loc[low_to_medium, "bias_transition"] = "Low->Medium"
    data.loc[medium_to_high, "bias_transition"] = "Medium->High"
    data = data.reset_index(drop=True)

    positions = np.arange(len(data))
    # Preserve the original class/race proportions in each split. The biased
    # labels were already created above and are carried into every split.
    strata = data["original_label"].astype(str) + "_" + data[
        "race_african_american"
    ].astype(str)
    train_val, test = train_test_split(
        positions, test_size=0.20, random_state=42, stratify=strata
    )
    train_val_strata = strata.iloc[train_val]
    train, validation = train_test_split(
        train_val,
        test_size=0.20,
        random_state=43,
        stratify=train_val_strata,
    )

    data.to_csv(DATA_PATH, index=False)
    np.savez(
        SPLIT_PATH, train=train, validation=validation, test=test
    )
    print(f"Saved {len(data)} instances")
    print(
        f"train/validation/test: "
        f"{len(train)}/{len(validation)}/{len(test)}"
    )
    print(data["bias_transition"].value_counts())


if __name__ == "__main__":
    main()
