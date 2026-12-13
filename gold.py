"""Paired gold associations and post-clustered regressions for emerging claims."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import FACTS, OUT, SCALE, frame
from common import FEATURES as F
from inference import holm, interval, ph

MODELS = list(SCALE)
SHORT = [
    "Conspiracy",
    "Political bias",
    "Intent",
    "Antag. framing",
    "Narrative",
    "Low arg. quality",
    "Manipulation",
]
PLAT = ["X", "YouTube", "Reddit", "Threads", "Bluesky"]
diag = np.eye(3, dtype=bool)
COL = ["#0072B2", "#D55E00", "#009E73"]
SEED = 20261126


def table(name, data):
    data = pd.DataFrame(data)
    data.to_csv(TAB / (name + ".csv"), index=False)
    return data


def save(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / (name + "." + ext), dpi=350, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


TAB = OUT / "gold"
FIG = TAB / "figures"
FIG.mkdir(parents=True, exist_ok=True)
definitions = ["false_rest", "exclude_unproven", "false_true_only"]
gold = frame("gold", ["row_id"], "gold", True)
details = frame("predictions", ["row_id", "model"], "prediction", True, True)
gm = []
matched = []
for m, key in SCALE.items():
    paired = gold.merge(
        details[details.model.eq(key)],
        on="row_id",
        suffixes=("_human", "_model"),
        validate="one_to_one",
    )
    for f in F:
        q = paired.dropna(subset=[f + "_model"])
        matched.append(
            pd.DataFrame(
                dict(
                    model=m,
                    feature=f,
                    language=q.language,
                    human_x=q[f + "_human"],
                    model_x=q[f + "_model"],
                    human_y=q.gold.isin(FACTS[3:]),
                    model_y=q.prediction.isin(FACTS[3:]),
                )
            )
        )
matched = pd.concat(matched, ignore_index=True)
for (m, f), g in matched.groupby(["model", "feature"]):
    for lang in ["pooled", "en", "de"]:
        q = g if lang == "pooled" else g[g.language.eq(lang)]
        if q.empty:
            continue
        W = np.random.default_rng(SEED).multinomial(
            len(q), np.full(len(q), 1 / len(q)), size=4000
        ) / len(q)
        w = np.ones(len(q)) / len(q)
        for source in ["human", "model"]:
            xx = q[source + "_x"].to_numpy(float)
            yy = q[source + "_y"].to_numpy(float)
            gm.append(
                dict(
                    model=m,
                    feature=f,
                    language=lang,
                    source=source,
                    n=len(q),
                    **interval(ph(xx, yy, w), ph(xx, yy, W)),
                )
            )
gm = table("gold_matched_associations", gm)
hs = []
for lang in ["pooled", "en", "de"]:
    g = gold if lang == "pooled" else gold[gold.language.eq(lang)]
    for definition in definitions:
        q = (
            g
            if definition == "false_rest"
            else g[g.gold.ne("UNPROVEN")]
            if definition == "exclude_unproven"
            else g[g.gold.isin(["TRUE", "FALSE"])]
        )
        for f in F:
            hs.append(
                dict(
                    language=lang,
                    definition=definition,
                    feature=f,
                    n=len(q),
                    phi=ph(
                        q[f].to_numpy(float),
                        q.gold.isin(["FALSE", "MOSTLY_FALSE"]).to_numpy(float),
                        np.ones(len(q)),
                    ),
                )
            )
table("human_associations_definitions", hs)


obs = details[["row_id", "model", "prediction"]].merge(gold, on="row_id", validate="many_to_one")
obs = obs[obs.status.isin(["established", "emerging"])].copy()
obs["emerging"] = obs.status.eq("emerging").astype(float)
obs["count6"] = obs[F[:6]].sum(axis=1)
obs["count7"] = obs[F].sum(axis=1)
obs["predicted_false"] = obs.prediction.isin(["FALSE", "MOSTLY_FALSE"]).astype(float)
obs["binary_correct"] = obs.predicted_false.eq(obs.gold.isin(["FALSE", "MOSTLY_FALSE"])).astype(
    float
)
obs["exact_correct"] = obs.prediction.eq(obs.gold).astype(float)
controls = pd.get_dummies(obs[["gold", "language", "model"]], drop_first=True, dtype=float)
reg = []
for feature in ["count6", "count7"] + F:
    d = pd.concat(
        [
            pd.DataFrame(
                {
                    "intercept": 1.0,
                    "feature": obs[feature].astype(float),
                    "emerging": obs.emerging,
                    "interaction": obs[feature] * obs.emerging,
                },
                index=obs.index,
            ),
            controls,
        ],
        axis=1,
    )
    for outcome in ["predicted_false", "exact_correct", "binary_correct"]:
        fit = sm.OLS(obs[outcome], d).fit(
            cov_type="cluster", cov_kwds={"groups": obs.row_id}, use_t=False
        )
        for term in ["feature", "interaction"]:
            lo, hi = fit.conf_int().loc[term]
            reg.append(
                dict(
                    feature=feature,
                    outcome=outcome,
                    term=term,
                    n_posts=obs.row_id.nunique(),
                    n_predictions=len(obs),
                    estimate=fit.params[term],
                    ci_low=lo,
                    ci_high=hi,
                    p=fit.pvalues[term],
                )
            )
reg = table("regressions", reg)
inter = holm(reg[reg.feature.isin(F) & reg.term.eq("interaction")])
table("interaction_holm_21", inter)
cells = []
rng = np.random.default_rng(SEED)
for count in ["count6", "count7"]:
    for bins in ["two", "three"]:
        obs["bin"] = (
            np.where(obs[count] <= 3, "0-3", "4+")
            if bins == "two"
            else np.where(obs[count] <= 2, "0-2", np.where(obs[count] == 3, "3", "4+"))
        )
        for (status, gold_false, b), g in obs.groupby(
            ["status", obs.gold.isin(["FALSE", "MOSTLY_FALSE"]), "bin"]
        ):
            a = g.groupby("row_id").predicted_false.mean().to_numpy()
            draw = rng.choice(a, (4000, len(a))).mean(1)
            cells.append(
                dict(
                    count=count,
                    bins=bins,
                    status=status,
                    gold_false=gold_false,
                    bin=b,
                    n_posts=len(a),
                    **interval(a.mean(), draw),
                )
            )
cells = table("count_bins", cells)

fig, ax = plt.subplots(figsize=(5, 2.6), layout="constrained")
selections = [
    ("predicted_false", "feature"),
    ("predicted_false", "interaction"),
    ("binary_correct", "interaction"),
]
for j, c in enumerate(["count6", "count7"]):
    q = reg[reg.feature.eq(c)].set_index(["outcome", "term"]).loc[selections]
    ax.errorbar(
        q.estimate * 100,
        np.arange(3) + (j - 0.5) * 0.18,
        xerr=[(q.estimate - q.ci_low) * 100, (q.ci_high - q.estimate) * 100],
        fmt="o",
        capsize=3,
        label=["Six features", "Seven features"][j],
    )
ax.set_yticks(
    range(3),
    [
        "Falsehood prediction:\nestablished slope",
        "Falsehood prediction:\nemerging interaction",
        "Binary correctness:\nemerging interaction",
    ],
)
ax.invert_yaxis()
ax.axvline(0, color="grey", lw=0.8)
ax.set_xlabel("Percentage points per feature")
ax.legend(frameon=False, fontsize=8)
save(fig, "feature_count_sensitivity")
