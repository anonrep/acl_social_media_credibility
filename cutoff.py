"""Balanced accuracy by claim status and substitution of unproven verdicts."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from common import FACTS, frame
from common import OUT as ROOT
from models import DISPLAY, TIERS

OUT = ROOT / "cutoff"
META = pd.DataFrame(
    [
        ["claude_haiku_4_5", "Anthropic", "2025-07", "documented"],
        ["claude_sonnet_4_6", "Anthropic", "2025-08", "documented"],
        ["claude_opus_4_7", "Anthropic", "2026-01", "documented"],
        ["openai_gpt_4_1_nano", "OpenAI", "2024-06", "documented"],
        ["openai_gpt_4o_mini", "OpenAI", "2023-10", "documented"],
        ["openai_gpt_5_2", "OpenAI", "2025-08", "documented"],
        ["gemini_nano_2", "Google", "2025-01", "documented"],
        ["gemini_3_flash", "Google", "2025-01", "documented"],
        ["gemini_3_1_pro", "Google", "2025-01", "documented"],
        ["llama_3_1_8b_or", "Llama", "2023-12", "documented"],
        ["llama_3_3_70b_or", "Llama", "2023-12", "documented"],
        ["llama_3_3_405b_or", "Llama", "2023-12", "base_only"],
        ["qwen_3_8b_or", "Qwen", None, "undisclosed"],
        ["qwen_3_6_35b_or", "Qwen", None, "undisclosed"],
        ["qwen_3_6_max_preview_or", "Qwen", None, "undisclosed"],
    ],
    columns=["model", "family", "cutoff_month", "cutoff_status"],
).set_index("model")
META["name"] = META.index.map(DISPLAY)
META["tier"] = META.index.map(TIERS)
META["cutoff_years"] = META.cutoff_month.map(
    lambda d: ((int(d[:4]) - 2025) * 12 + int(d[5:]) - 10) / 12 if isinstance(d, str) else np.nan
)


def score(posts, C, bootstrap=False):
    rng = np.random.default_rng(20261118)
    point = {}
    draw = {}
    for status in ["established", "emerging"]:
        mask = posts.status.eq(status).to_numpy()
        byclass = []
        bsclass = []
        for label in FACTS:
            ix = np.flatnonzero(mask & posts.gold.eq(label).to_numpy())
            assert len(ix) > 0
            byclass.append(C[ix].mean(0))
            if bootstrap:
                total = np.zeros((4000, C.shape[1]))
                for language in ["en", "de"]:
                    j = ix[posts.iloc[ix].language.eq(language).to_numpy()]
                    if len(j):
                        W = rng.multinomial(len(j), np.ones(len(j)) / len(j), size=4000)
                        total += W @ C[j]
                bsclass.append(total / len(ix))
        point[status] = np.mean(byclass, axis=0)
        point[status + "_exact"] = C[mask].mean(0)
        if bootstrap:
            draw[status] = np.mean(bsclass, axis=0)
    point["gap"] = point["emerging"] - point["established"]
    if bootstrap:
        draw["gap"] = draw["emerging"] - draw["established"]
    return point, draw


def design(meta, family=False):
    X = pd.DataFrame(
        {
            "const": 1.0,
            "cutoff_per_year": meta.cutoff_years,
            "Mid_vs_Low": meta.tier.eq("Mid").astype(float),
            "Frontier_vs_Low": meta.tier.eq("Frontier").astype(float),
        },
        index=meta.index,
    )
    if family:
        X = pd.concat(
            [X, pd.get_dummies(meta.family, prefix="family", drop_first=True, dtype=float)], axis=1
        )
    assert np.linalg.matrix_rank(X) == X.shape[1]
    return X


def regress(points, draws):
    records = []
    influence = []
    conditional = []
    fitstats = []
    specs = {
        "documented": META.cutoff_status.eq("documented"),
        "including_base_cutoff": META.cutoff_status.ne("undisclosed"),
        "without_opus": META.cutoff_status.eq("documented") & ~META.index.isin(["claude_opus_4_7"]),
        "proprietary_only": META.cutoff_status.eq("documented") & META.family.ne("Llama"),
    }
    for spec, mask in specs.items():
        meta = META[mask]
        ix = np.flatnonzero(mask)
        for family in [False, True]:
            if spec == "proprietary_only" and family:
                continue
            X = design(meta, family)
            for status in ["established", "emerging", "gap"]:
                y = points[status][ix]
                fit = sm.OLS(y, X).fit(cov_type="HC3", use_t=True)
                lohi = np.asarray(fit.conf_int())
                for j, term in enumerate(X.columns):
                    if term == "const" or term.startswith("family"):
                        continue
                    records.append(
                        dict(
                            spec=spec,
                            family_adjusted=family,
                            status=status,
                            term=term,
                            n_models=len(meta),
                            estimate=fit.params.iloc[j],
                            ci_low=lohi[j, 0],
                            ci_high=lohi[j, 1],
                            p=fit.pvalues.iloc[j],
                            residual_df=fit.df_resid,
                        )
                    )
                full = sm.OLS(y, X).fit()
                base = sm.OLS(y, X.drop(columns="cutoff_per_year")).fit()
                notier = sm.OLS(y, X.drop(columns=["Mid_vs_Low", "Frontier_vs_Low"])).fit()
                fitstats.append(
                    dict(
                        spec=spec,
                        family_adjusted=family,
                        status=status,
                        r_squared=full.rsquared,
                        cutoff_incremental_r2=full.rsquared - base.rsquared,
                        tier_incremental_r2=full.rsquared - notier.rsquared,
                    )
                )
                if spec == "documented" and not family:
                    coeff = draws[status][:, ix] @ np.linalg.pinv(X).T
                    for j, term in enumerate(X.columns[1:], 1):
                        lo, hi = np.quantile(coeff[:, j], [0.025, 0.975])
                        conditional.append(
                            dict(
                                status=status,
                                term=term,
                                estimate=fit.params.iloc[j],
                                ci_low=lo,
                                ci_high=hi,
                                uncertainty="paired_post_bootstrap_fixed_models",
                            )
                        )
                    for omitted in meta.index:
                        xx = X.drop(index=omitted)
                        yy = np.delete(y, list(meta.index).index(omitted))
                        f = sm.OLS(yy, xx).fit()
                        influence.append(
                            dict(
                                status=status,
                                omitted=omitted,
                                cutoff_per_year=f.params["cutoff_per_year"],
                                frontier_vs_low=f.params["Frontier_vs_Low"],
                            )
                        )
    reg = pd.DataFrame(records)
    for _, ix in reg.groupby(["spec", "family_adjusted"]).groups.items():
        reg.loc[ix, "p_holm_9"] = multipletests(reg.loc[ix, "p"], method="holm")[1]
    reg.to_csv(OUT / "model_level_regressions.csv", index=False)
    pd.DataFrame(influence).to_csv(OUT / "leave_one_model_out.csv", index=False)
    pd.DataFrame(conditional).to_csv(
        OUT / "conditional_post_bootstrap_coefficients.csv", index=False
    )
    pd.DataFrame(fitstats).to_csv(OUT / "incremental_r_squared.csv", index=False)
    return reg


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    posts = frame("gold", ["row_id"], "gold").set_index("row_id").sort_index()
    pred = frame("predictions", ["row_id", "model"], "prediction")
    p = pred.pivot(index="row_id", columns="model", values="prediction").loc[
        posts.index, META.index
    ]
    if p.isna().any().any() or not posts.status.isin(["established", "emerging", "unclear"]).all():
        raise ValueError("Need complete model predictions and claim status")
    points, draws = score(posts, p.eq(posts.gold, axis=0).to_numpy(float), bootstrap=True)
    META.assign(**points).to_csv(OUT / "accuracy_by_model.csv")
    regress(points, draws)
    m = META
    models = list(m.index)
    d = posts.rename(columns={"status": "temporal_status"})
    resolved = d.gold.ne("UNPROVEN").to_numpy()
    U = p.eq("UNPROVEN").to_numpy()
    rates = []
    for group, mask in [
        ("All gold", np.ones(len(d), bool)),
        ("Resolved gold", resolved),
        ("Emerging, resolved", resolved & d.temporal_status.eq("emerging")),
        ("Gold unproven", ~resolved),
    ]:
        for j, model in enumerate(models):
            rates.append(
                dict(model=model, group=group, n_posts=int(mask.sum()), rate=U[mask, j].mean())
            )
    rates = pd.DataFrame(rates)
    rates.to_csv(OUT / "model_unproven_rates.csv", index=False)
    reg = []
    mm = m[m.cutoff_status.eq("documented")]
    X = pd.DataFrame(
        {
            "const": 1.0,
            "cutoff_per_year": mm.cutoff_years,
            "Mid_vs_Low": mm.tier.eq("Mid").astype(float),
            "Frontier_vs_Low": mm.tier.eq("Frontier").astype(float),
        },
        index=mm.index,
    )
    for group in ["All gold", "Resolved gold", "Emerging, resolved"]:
        y = rates[rates.group.eq(group)].set_index("model").loc[mm.index, "rate"]
        fit = sm.OLS(y, X).fit(cov_type="HC3", use_t=True)
        for term in X.columns[1:]:
            ci = fit.conf_int().loc[term]
            reg.append(
                dict(
                    group=group,
                    term=term,
                    estimate=fit.params[term],
                    low=ci.iloc[0],
                    high=ci.iloc[1],
                    p=fit.pvalues[term],
                    n_models=len(mm),
                )
            )
    reg = pd.DataFrame(reg)
    reg["p_holm_9"] = multipletests(reg.p, method="holm")[1]
    reg.to_csv(OUT / "unproven_regressions.csv", index=False)
    rates["tier"] = rates.model.map(TIERS)
    rates.groupby(["group", "tier"]).rate.mean().to_csv(OUT / "tier_unproven.csv")


if __name__ == "__main__":
    main()
