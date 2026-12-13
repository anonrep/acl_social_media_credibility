"""Hold human discourse constant when comparing human and model verdicts."""

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from common import FACTS, FEATURES, OUT, frame
from models import DISPLAY, TIERS

COUNT = "Seven-feature count"
SEED = 20261209
B = 20000


def correlations(x, y, w):
    # Pearson for count, exactly phi for binary constructs. Shapes: draws x 8 x 16.
    px = w @ x
    py = w @ y
    vx = w @ (x * x) - px * px
    vy = w @ (y * y) - py * py
    xy = w @ (x[:, :, None] * y[:, None, :]).reshape(len(x), -1)
    xy = xy.reshape(-1, x.shape[1], y.shape[1])
    return (xy - px[:, :, None] * py[:, None, :]) / np.sqrt(vx[:, :, None] * vy[:, None, :])


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    human = frame("gold", ["row_id"], "gold", True).sort_values("row_id")
    models = [(key, DISPLAY[key], tier) for key, tier in TIERS.items()]
    p = (
        frame("predictions", ["row_id", "model"], "prediction")
        .pivot(index="row_id", columns="model", values="prediction")
        .loc[human.row_id, list(TIERS)]
    )
    if p.isna().any().any():
        raise ValueError("Incomplete paired predictions")
    x = human[FEATURES].to_numpy(float)
    x = np.column_stack([x, x.sum(1)])
    y = np.column_stack([human.gold.isin(FACTS[3:]), p.isin(FACTS[3:])]).astype(float)
    n = len(human)
    langs = human.language.to_numpy()
    rng = np.random.default_rng(SEED)
    W = np.zeros((B, n))
    for lang in ["en", "de"]:
        idx = np.flatnonzero(langs == lang)
        W[:, idx] = rng.multinomial(len(idx), np.ones(len(idx)) / len(idx), size=B)
    W /= n
    point = correlations(x, y, np.ones((1, n)) / n)[0]
    draws = correlations(x, y, W)
    assert np.isfinite(draws).all()
    for f in range(8):
        for m in range(16):
            assert np.isclose(point[f, m], np.corrcoef(x[:, f], y[:, m])[0, 1])
    rows = []
    human_results = []
    for f, feature in enumerate(FEATURES + [COUNT]):
        human_results.append(
            dict(
                feature=feature,
                estimate=float(point[f, 0]),
                ci=np.quantile(draws[:, f, 0], [0.025, 0.975]).tolist(),
            )
        )
        for j, (model, name, tier) in enumerate(models):
            d = point[f, j + 1] - point[f, 0]
            db = draws[:, f, j + 1] - draws[:, f, 0]
            se = db.std(ddof=1)
            rows.append(
                dict(
                    feature=feature,
                    model=model,
                    name=name,
                    tier=tier,
                    n=n,
                    human_association=float(point[f, 0]),
                    model_association=float(point[f, j + 1]),
                    difference=float(d),
                    ci_low=float(np.quantile(db, 0.025)),
                    ci_high=float(np.quantile(db, 0.975)),
                    bootstrap_se=float(se),
                    wald_p=float(2 * norm.sf(abs(d / se))),
                )
            )
    for is_count in [True, False]:
        group = [r for r in rows if (r["feature"] == COUNT) == is_count]
        for r, p in zip(group, multipletests([r["wald_p"] for r in group], method="holm")[1]):
            r["holm_family_size"] = len(group)
            r["holm_p"] = float(p)
            r["significant"] = bool(p < 0.05)
    for r, p in zip(rows, multipletests([r["wald_p"] for r in rows], method="holm")[1]):
        r["holm_p_joint120"] = float(p)

    pd.DataFrame(rows).to_csv(OUT / "human_model_contrasts.csv", index=False)
    pd.DataFrame(human_results).to_csv(OUT / "human_associations.csv", index=False)


if __name__ == "__main__":
    main()
