"""Bootstrap model-tier robustness and build paper figures.

The bootstrap resamples posts within language.  The same draw is used for all
models in a task-language cell, making frontier-versus-mid-tier comparisons
paired.  Scores are averaged across English and German after resampling.
"""

import ast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DATA as EVAL
from common import OUT as RESULTS
from models import DISPLAY, PRICES, TIERS

OUT = RESULTS / "budget"
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(exist_ok=True)

REPS = 1000
RNG = np.random.default_rng(20261011)

TASKS = {
    "disinformation_detection": "Factuality",
    "conspiracy": "Conspiracy",
    "political_bias": "Political bias",
    "entity_framing": "Entity framing",
    "acl20": "Manipulation",
    "custom17_high5": "Intent",
    "argumentation_quality": "Argument quality",
    "narratives": "Narratives",
}
ORDER = list(TASKS.values())

detail = pd.read_csv(EVAL / "evaluation_detailed.csv", low_memory=False)
narr = pd.read_csv(EVAL / "narrative_llm_judge_detailed.csv")
detail = detail[detail.model.isin(TIERS)]
detail = detail[
    ~(
        detail.task.eq("disinformation_detection")
        & ~detail.gold.isin(["TRUE", "PARTLY_TRUE", "UNPROVEN", "MOSTLY_FALSE", "FALSE"])
    )
]
narr = narr[narr.model.isin(TIERS)]


def parse_list(v):
    try:
        x = ast.literal_eval(v) if isinstance(v, str) else v
        return x if isinstance(x, list) else []
    except Exception:
        return []


def vector_scores(q, task, weights):
    """Return one score per weight row without repeated sklearn overhead."""
    if task == "custom17_high5":
        use = q.dimension.eq("fine").to_numpy()
        return vector_scores(q.loc[use], "acl20", weights[:, use])
    if task in {"entity_framing", "acl20"}:
        gold, pred = q.gold.map(parse_list), q.prediction.map(parse_list)
        tp = np.array([len(set(a) & set(b)) for a, b in zip(gold, pred)], dtype=float)
        fp = np.array([len(set(b) - set(a)) for a, b in zip(gold, pred)], dtype=float)
        fn = np.array([len(set(a) - set(b)) for a, b in zip(gold, pred)], dtype=float)
        stp, sfp, sfn = weights @ tp, weights @ fp, weights @ fn
        den = 2 * stp + sfp + sfn
        return np.divide(2 * stp, den, out=np.zeros_like(den), where=den != 0)
    if task in {
        "disinformation_detection",
        "conspiracy",
        "political_bias",
        "argumentation_quality",
    }:
        gold = q.gold.fillna("__MISSING__").astype(str).to_numpy()
        pred = q.prediction.fillna("__MISSING__").astype(str).to_numpy()
        labels = sorted(set(gold) | set(pred))
        scores = []
        for label in labels:
            tp = weights @ ((gold == label) & (pred == label))
            fp = weights @ ((gold != label) & (pred == label))
            fn = weights @ ((gold == label) & (pred != label))
            den = 2 * tp + fp + fn
            scores.append(
                np.divide(2 * tp, den, out=np.zeros_like(den, dtype=float), where=den != 0)
            )
        return np.mean(scores, axis=0)
    raise KeyError(task)


models = list(TIERS)
rep_scores = {task: np.full((REPS, len(models)), np.nan) for task in ORDER}
point_rows = []

for raw_task, task in TASKS.items():
    for language in ["en", "de"]:
        if raw_task == "narratives":
            source = narr[narr.language.eq(language)]
            ids = sorted(source.row_id.unique())
        else:
            source = detail[(detail.task.eq(raw_task)) & (detail.language.eq(language))]
            ids = sorted(source.row_id.unique())
        draw_indices = RNG.integers(0, len(ids), size=(REPS, len(ids)))
        draw_weights = np.zeros((REPS, len(ids)), dtype=np.int16)
        for ri in range(REPS):
            draw_weights[ri] = np.bincount(draw_indices[ri], minlength=len(ids))
        id_position = {item: i for i, item in enumerate(ids)}
        for mi, model in enumerate(models):
            q = source[source.model.eq(model)].copy()
            if q.empty:
                continue
            row_positions = q.row_id.map(id_position).to_numpy()
            weights = draw_weights[:, row_positions]
            if raw_task == "narratives":
                point = q.lenient_score.mean()
                vals = (weights @ q.lenient_score.to_numpy()) / weights.sum(axis=1)
            else:
                point = vector_scores(q, raw_task, np.ones((1, len(q))))[0]
                vals = vector_scores(q, raw_task, weights)
            point_rows.append([model, DISPLAY[model], TIERS[model], task, language, point])
            existing = rep_scores[task][:, mi]
            if np.isnan(existing).all():
                rep_scores[task][:, mi] = np.asarray(vals) / 2
            else:
                rep_scores[task][:, mi] += np.asarray(vals) / 2

points = pd.DataFrame(point_rows, columns=["model", "display", "tier", "task", "language", "score"])
pooled = points.groupby(["model", "display", "tier", "task"], as_index=False).score.mean()
pooled.to_csv(OUT / "budget_task_point_scores.csv", index=False)

points.to_csv(OUT / "task_scores_by_language.csv", index=False)
summary_rows = []
adequacy_rows = []
for task in ORDER:
    a = rep_scores[task]
    point = pooled[pooled.task.eq(task)].set_index("model").score
    tier_best = {}
    for tier in ["Low", "Mid", "Frontier"]:
        inds = [i for i, m in enumerate(models) if TIERS[m] == tier]
        best_model = point.reindex([models[i] for i in inds]).idxmax()
        tier_best[tier] = best_model
    mid_i = [i for i, m in enumerate(models) if TIERS[m] == "Mid"]
    high_i = [i for i, m in enumerate(models) if TIERS[m] == "Frontier"]
    gaps = np.nanmax(a[:, high_i], axis=1) - np.nanmax(a[:, mid_i], axis=1)
    point_gap = point[[models[i] for i in high_i]].max() - point[[models[i] for i in mid_i]].max()
    summary_rows.append(
        [
            task,
            DISPLAY[tier_best["Low"]],
            DISPLAY[tier_best["Mid"]],
            DISPLAY[tier_best["Frontier"]],
            point_gap,
            *np.quantile(gaps, [0.025, 0.975]),
            np.mean(gaps <= 0.05),
        ]
    )
    best_each = np.nanmax(a, axis=1)
    for mi, model in enumerate(models):
        above = a[:, mi] >= 0.60
        within = a[:, mi] >= 0.90 * best_each
        adequacy_rows.append(
            [
                model,
                DISPLAY[model],
                TIERS[model],
                task,
                above.mean(),
                within.mean(),
                (above & within).mean(),
            ]
        )

summary = pd.DataFrame(
    summary_rows,
    columns=[
        "task",
        "best_low",
        "best_mid",
        "best_frontier",
        "frontier_minus_mid",
        "ci_low",
        "ci_high",
        "p_mid_within_005",
    ],
)
adequacy = pd.DataFrame(
    adequacy_rows,
    columns=["model", "display", "tier", "task", "p_score_ge_060", "p_within_90pct_best", "p_both"],
)
summary.to_csv(OUT / "budget_task_bootstrap_summary.csv", index=False)
adequacy.to_csv(OUT / "model_task_adequacy_probabilities.csv", index=False)

coverage = adequacy.groupby(["model", "display", "tier"], as_index=False).p_both.sum()
coverage["blended_price"] = coverage.model.map(PRICES)
coverage.to_csv(OUT / "model_expected_adequate_task_coverage.csv", index=False)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
colors = {"Low": "#4C78A8", "Mid": "#E17C3A", "Frontier": "#6F5AA8"}

# Paired gap between best frontier and best mid-tier model.
s = summary.set_index("task").loc[ORDER].reset_index()
y = np.arange(len(s))
fig, ax = plt.subplots(figsize=(4.8, 3.15))
ax.axvspan(-0.02, 0.05, color="#DCEFD8", alpha=0.75, zorder=0)
ax.axvline(0.05, color="#557A4E", lw=1, ls="--")
ax.errorbar(
    s.frontier_minus_mid,
    y,
    xerr=[s.frontier_minus_mid - s.ci_low, s.ci_high - s.frontier_minus_mid],
    fmt="o",
    color="#303030",
    ecolor="#777777",
    capsize=2.5,
    markersize=4.5,
)
for i, r in s.iterrows():
    ax.text(0.139, i, f"{r.p_mid_within_005:.2f}", va="center", ha="right", fontsize=8)
ax.set_yticks(y, ORDER)
ax.invert_yaxis()
ax.set_xlabel("Best frontier score - best mid-tier score")
ax.text(
    0.99,
    1.02,
    r"$P(\mathrm{gap}\leq .05)$",
    transform=ax.transAxes,
    ha="right",
    va="bottom",
    fontsize=8,
)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", alpha=0.18)
ax.set_xlim(-0.02, 0.145)
fig.tight_layout()
fig.savefig(FIG / "budget-tier-frontier-gap.pdf", bbox_inches="tight")
fig.savefig(FIG / "budget-tier-frontier-gap.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Appendix panels: task-by-tier performance and uncertainty-aware task coverage.
fig, axes = plt.subplots(2, 1, figsize=(4.8, 6.0), gridspec_kw={"height_ratios": [1, 1]})
ax = axes[0]
offset = {"Low": -0.20, "Mid": 0, "Frontier": 0.20}
for ti, task in enumerate(ORDER):
    for tier in ["Low", "Mid", "Frontier"]:
        vals = pooled[(pooled.task.eq(task)) & (pooled.tier.eq(tier))].score
        x = ti + offset[tier]
        ax.scatter(
            np.full(len(vals), x), vals, s=11, color=colors[tier], alpha=0.55, edgecolor="none"
        )
        ax.plot([x - 0.07, x + 0.07], [vals.max(), vals.max()], color=colors[tier], lw=2)
ax.set_xticks(
    range(len(ORDER)),
    ["Fact.", "Consp.", "Pol. bias", "Entity", "Manip.", "Intent", "Arg. qual.", "Narr."],
)
ax.tick_params(axis="x", rotation=38, labelsize=8)
ax.set_ylabel("Gold-set score")
ax.set_ylim(0, 1)
ax.grid(axis="y", alpha=0.18)
ax.spines[["top", "right"]].set_visible(False)
for tier in ["Low", "Mid", "Frontier"]:
    ax.scatter([], [], s=22, color=colors[tier], label=tier)
ax.legend(
    frameon=False, ncol=3, loc="upper center", fontsize=8, handletextpad=0.3, columnspacing=0.8
)
ax.text(-0.12, 1.02, "a", transform=ax.transAxes, fontweight="bold", fontsize=10)

ax = axes[1]
for tier in ["Low", "Mid", "Frontier"]:
    q = coverage[coverage.tier.eq(tier)]
    ax.scatter(
        q.blended_price,
        q.p_both,
        s=28,
        color=colors[tier],
        label=tier,
        edgecolor="white",
        linewidth=0.4,
        zorder=3,
    )
label_offsets = {
    "llama_3_1_8b_or": (4, 7),
    "gemini_nano_2": (-5, -15),
    "llama_3_3_70b_or": (-50, 9),
    "qwen_3_8b_or": (-20, -12),
    "openai_gpt_4_1_nano": (5, 7),
    "openai_gpt_4o_mini": (6, 15),
    "qwen_3_6_35b_or": (6, 18),
    "gemini_3_flash": (-52, 8),
    "llama_3_3_405b_or": (5, -12),
    "qwen_3_6_max_preview_or": (-48, 8),
    "claude_haiku_4_5": (5, 5),
    "gemini_3_1_pro": (-62, -14),
    "openai_gpt_5_2": (5, 5),
    "claude_sonnet_4_6": (5, 5),
    "claude_opus_4_7": (-58, 8),
}
for _, r in coverage.iterrows():
    ax.annotate(
        r.display,
        (r.blended_price, r.p_both),
        xytext=label_offsets[r.model],
        textcoords="offset points",
        fontsize=6.1,
        arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.45},
        annotation_clip=False,
    )
ax.set_xscale("log")
ax.set_xlabel("Blended API price ($/1M tokens)")
ax.set_ylabel("Expected adequate tasks (of 8)")
ax.grid(alpha=0.18)
ax.spines[["top", "right"]].set_visible(False)
ax.text(-0.12, 1.02, "b", transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.tight_layout(h_pad=1.6)
fig.savefig(FIG / "budget-task-tradeoffs-appendix.pdf", bbox_inches="tight")
fig.savefig(FIG / "budget-task-tradeoffs-appendix.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print(summary.to_string(index=False))
print(
    "\nExpected adequate-task coverage:\n",
    coverage.sort_values("p_both", ascending=False).to_string(index=False),
)
