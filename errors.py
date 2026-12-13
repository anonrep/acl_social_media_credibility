"""Gold error patterns, prediction distributions and optional platform breakdown."""

import pandas as pd

from common import FACTS, OUT, frame
from models import TIERS


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold = frame("gold", ["row_id"], "gold").set_index("row_id")
    predictions = frame("predictions", ["row_id", "model"], "prediction")
    wide = predictions.pivot(index="row_id", columns="model", values="prediction").loc[
        gold.index, list(TIERS)
    ]
    if wide.isna().any().any():
        raise ValueError("Incomplete predictions")
    correct = wide.eq(gold.gold, axis=0)
    upper = [m for m, t in TIERS.items() if t == "Frontier"]
    lower = [m for m, t in TIERS.items() if t != "Frontier"]
    groups = {
        "none": ~correct.any(axis=1),
        "frontier_only": correct[upper].any(axis=1) & ~correct[lower].any(axis=1),
    }
    for group, mask in groups.items():
        subset = wide.loc[mask].rename_axis("row_id").reset_index().melt("row_id")
        counts = pd.crosstab(subset.row_id.map(gold.gold), subset.value).reindex(
            index=FACTS, columns=FACTS, fill_value=0
        )
        counts.to_csv(OUT / f"{group}_counts.csv")
        counts.div(counts.sum(axis=1), axis=0).to_csv(OUT / f"{group}_shares.csv")
        print(group, mask.sum())
    if "platform" in gold:
        rates = correct.groupby(gold.platform).mean()
        rates.insert(0, "n", gold.platform.value_counts())
        rates.to_csv(OUT / "platform_accuracy.csv")


if __name__ == "__main__":
    main()
