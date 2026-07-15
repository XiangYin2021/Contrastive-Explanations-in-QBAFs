from pathlib import Path

import numpy as np
import pandas as pd
from fairlearn.datasets import fetch_acs_income


OUTPUT_DIR = Path(__file__).with_name("acs_income_wy_three_class")
OUTPUT_DIR.mkdir(exist_ok=True)

DATA_PATH = OUTPUT_DIR / "acs_income_wy_three_class.csv"
SUMMARY_PATH = OUTPUT_DIR / "acs_income_wy_three_class_summary.txt"

LOW_THRESHOLD = 30_000
HIGH_THRESHOLD = 70_000

CLASS_NAMES = {
    0: "Low income",
    1: "Middle income",
    2: "High income",
}


def income_to_class_id(income):
    if income < LOW_THRESHOLD:
        return 0
    if income < HIGH_THRESHOLD:
        return 1
    return 2


def create_dataset():
    dataset = fetch_acs_income(as_frame=True, states=["WY"])
    features = dataset.data.copy()
    income = pd.Series(dataset.target, name="PINCP")

    class_ids = income.apply(income_to_class_id).astype(int)
    class_names = class_ids.map(CLASS_NAMES)

    result = features.copy()
    result["PINCP"] = income
    result["income_class_id"] = class_ids
    result["income_class"] = class_names
    return result


def write_summary(df):
    class_counts = df["income_class"].value_counts().reindex(CLASS_NAMES.values())
    class_ratios = class_counts / len(df)
    income = df["PINCP"].to_numpy()

    lines = [
        "ACSIncome Wyoming three-class dataset",
        "=======================================",
        f"Rows: {len(df)}",
        f"Feature columns: {len(df.columns) - 3}",
        f"Low-income threshold: ${LOW_THRESHOLD:,}",
        f"High-income threshold: ${HIGH_THRESHOLD:,}",
        "",
        "Class distribution:",
    ]

    for label in CLASS_NAMES.values():
        lines.append(
            f"  {label:14s} {int(class_counts[label]):5d} "
            f"({class_ratios[label] * 100:5.2f}%)"
        )

    lines.extend(
        [
            "",
            "Income summary:",
            f"  min:    ${income.min():,.0f}",
            f"  median: ${np.median(income):,.0f}",
            f"  mean:   ${income.mean():,.2f}",
            f"  max:    ${income.max():,.0f}",
            "",
            "Columns:",
            ", ".join(df.columns),
        ]
    )
    return "\n".join(lines)


def main():
    df = create_dataset()
    df.to_csv(DATA_PATH, index=False)
    summary = write_summary(df)
    SUMMARY_PATH.write_text(summary, encoding="utf-8")

    print(summary)
    print()
    print(f"Saved dataset to: {DATA_PATH}")
    print(f"Saved summary to: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
