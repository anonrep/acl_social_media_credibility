"""Weighted and unweighted cross-model associations by sample, language and platform."""

import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from scipy.stats import chi2

from common import FACTS, OUT, SCALE, frame
from common import FEATURES as F
from inference import bootstrap_weights, holm, interval, values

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


TAB = OUT / "corpus"
FIG = TAB / "figures"
CACHE = TAB / "draws"


def agreement(meta, Y):
    w = meta.weight_to_dense_non_tiktok.to_numpy(dtype=float, copy=True)
    w /= w.sum()
    output = []
    confusions = []

    def categorical(a, b, K, quadratic=False):
        C = np.bincount(a * K + b, weights=w, minlength=K * K).reshape(K, K)
        E = np.outer(C.sum(1), C.sum(0))
        distance = (
            (np.arange(K)[:, None] - np.arange(K)[None, :]) ** 2 / (K - 1) ** 2
            if quadratic
            else 1 - np.eye(K)
        )
        expected = (distance * E).sum()
        kappa = 1 - (distance * C).sum() / expected if expected else np.nan
        cov = np.trace(C) - C.sum(0) @ C.sum(1)
        den = np.sqrt((1 - np.sum(C.sum(0) ** 2)) * (1 - np.sum(C.sum(1) ** 2)))
        return C, float(np.trace(C)), float(kappa), float(cov / den) if den else np.nan

    for a, b in itertools.combinations(range(3), 2):
        C, acc, kappa, mcc = categorical(Y[:, a], Y[:, b], 5)
        output.append(
            dict(
                task="Factuality",
                model_a=MODELS[a],
                model_b=MODELS[b],
                agreement=acc,
                kappa=kappa,
                mcc=mcc,
            )
        )
        for i, j in itertools.product(range(5), repeat=2):
            confusions.append(
                dict(
                    model_a=MODELS[a],
                    model_b=MODELS[b],
                    label_a=FACTS[i],
                    label_b=FACTS[j],
                    weighted_mass=C[i, j],
                    row_normalized=C[i, j] / C[i].sum(),
                )
            )
    table("agreement", output)
    table("confusions", confusions)
    table(
        "factuality_prevalence",
        [
            dict(model=m, label=label, share=w @ (Y[:, j] == k))
            for j, m in enumerate(MODELS)
            for k, label in enumerate(FACTS)
        ],
    )


def aligned():
    df = frame("corpus", ["row_id", "model"], "prediction", True)
    fields = [
        "language",
        "platform_family",
        "month",
        "weight_to_dense_non_tiktok",
        "stratum_population_n",
        "is_replacement",
    ]
    if set(df.model) != set(SCALE.values()) or df[fields].isna().any().any():
        raise ValueError("Check model keys and sampling fields")
    if not df.groupby("row_id")[fields].nunique().eq(1).all().all():
        raise ValueError("Inconsistent metadata across models")
    meta = df.drop_duplicates("row_id")[["row_id"] + fields].reset_index(drop=True)
    if (
        not meta.is_replacement.isin([0, 1]).all()
        or not (meta.weight_to_dense_non_tiktok > 0).all()
    ):
        raise ValueError("Invalid replacement flags or weights")
    meta["is_replacement"] = meta.is_replacement.astype(bool)
    meta["weight_to_dense_non_tiktok"] = meta.weight_to_dense_non_tiktok.astype(float)
    frames = [df[df.model.eq(m)].set_index("row_id").loc[meta.row_id] for m in SCALE.values()]
    return (
        meta,
        np.stack([f[F].to_numpy(float) for f in frames], axis=1),
        np.stack([f.prediction.map(FACTS.index).to_numpy(int) for f in frames], axis=1),
    )


def scope(name, idx, seed=SEED, B=2000, standardize=False, defs=None, unweighted=False):
    sub = meta.iloc[idx].copy().reset_index(drop=True)
    if unweighted:
        sub["weight_to_dense_non_tiktok"] = 1.0
    if name == "exclude_replacements":
        sub["weight_to_dense_non_tiktok"] = sub.stratum_population_n / sub.groupby(
            ["language", "platform_family", "month"]
        ).row_id.transform("size")
    if standardize:
        for _, ii in sub.groupby("language").indices.items():
            sub.loc[ii, "weight_to_dense_non_tiktok"] /= sub.loc[
                ii, "weight_to_dense_non_tiktok"
            ].sum()
    w = sub.weight_to_dense_non_tiktok.to_numpy(float, copy=True)
    w /= w.sum()
    W = bootstrap_weights(sub, B, seed)
    a = []
    c = []
    roles = []
    for definition in defs or ["false_rest"]:
        p = values(X[idx], Y[idx], w, definition)[0]
        b = values(X[idx], Y[idx], W, definition)
        np.savez_compressed(CACHE / f"{name}_{definition}.npz", point=p, draws=b)
        for f in range(7):
            for j, k in itertools.product(range(3), repeat=2):
                a.append(
                    dict(
                        scope=name,
                        definition=definition,
                        feature=F[f],
                        feature_model=MODELS[j],
                        factuality_model=MODELS[k],
                        n=len(idx),
                        **interval(p[f, j, k], b[:, f, j, k]),
                    )
                )
            c.append(
                dict(
                    scope=name,
                    definition=definition,
                    feature=F[f],
                    same_model_phi=p[f, diag].mean(),
                    cross_model_phi=p[f, ~diag].mean(),
                    **interval(
                        p[f, diag].mean() - p[f, ~diag].mean(),
                        b[:, f, diag].mean(1) - b[:, f, ~diag].mean(1),
                    ),
                )
            )
        if definition == "false_rest":
            for role, axis in [("factuality", 1), ("discourse", 2)]:
                pp = p.mean(axis=axis)
                bb = b.mean(axis=axis + 1)
                for f in range(7):
                    for j, k in itertools.combinations(range(3), 2):
                        roles.append(
                            dict(
                                role=role,
                                feature=F[f],
                                model_a=MODELS[j],
                                model_b=MODELS[k],
                                **interval(pp[f, j] - pp[f, k], bb[:, f, j] - bb[:, f, k]),
                            )
                        )
    table(
        name + "_associations",
        pd.concat([holm(g) for _, g in pd.DataFrame(a).groupby("definition")]),
    )
    table(
        name + "_same_cross", pd.concat([holm(g) for _, g in pd.DataFrame(c).groupby("definition")])
    )
    table(
        name + "_role_contrasts",
        pd.concat([holm(g) for _, g in pd.DataFrame(roles).groupby("role")]),
    )
    binary = np.concatenate([X[idx], np.isin(Y[idx], [3, 4])[:, :, None]], axis=2)
    p = (w @ binary.reshape(len(idx), -1)).reshape(3, 8)
    b = (W @ binary.reshape(len(idx), -1)).reshape(B, 3, 8)
    table(
        name + "_prevalence",
        [
            dict(
                model=MODELS[j],
                feature=(F + ["Predicted falsehood"])[f],
                **interval(p[j, f], b[:, j, f]),
            )
            for j in range(3)
            for f in range(8)
        ],
    )
    print("Finished", name, flush=True)


if __name__ == "__main__":
    meta, X, Y = aligned()
    for path in (CACHE, FIG):
        path.mkdir(parents=True, exist_ok=True)
    agreement(meta, Y)
    definitions = ["false_rest", "exclude_unproven", "false_true_only"]
    scope("pooled", np.arange(len(meta)), defs=definitions)
    scope("unweighted", np.arange(len(meta)), seed=SEED + 1, defs=definitions, unweighted=True)
    scope("exclude_replacements", np.flatnonzero(~meta.is_replacement), seed=SEED + 2)
    for j, l in enumerate(["en", "de"]):
        scope(l, np.flatnonzero(meta.language.eq(l)), seed=SEED + 10 + j, defs=definitions)
    for j, p in enumerate(PLAT):
        scope(
            "platform_" + p,
            np.flatnonzero(meta.platform_family.eq(p)),
            seed=SEED + 20 + j,
            standardize=True,
        )
        for k, l in enumerate(["en", "de"]):
            scope(
                p + "_" + l,
                np.flatnonzero(meta.platform_family.eq(p) & meta.language.eq(l)),
                seed=SEED + 40 + j * 2 + k,
                B=1000,
            )
    hetero = []
    for s in ["standardized", "en", "de"]:
        zs = [
            np.load(
                CACHE
                / ((("platform_" + p) if s == "standardized" else p + "_" + s) + "_false_rest.npz")
            )
            for p in PLAT
        ]
        p = np.array([z["point"][:, ~diag].mean(1) for z in zs])
        bs = [z["draws"][:, :, ~diag].mean(2) for z in zs]
        D = np.column_stack([-np.ones(4), np.eye(4)])
        for f in range(7):
            v = np.array([b[:, f].var(ddof=1) for b in bs])
            cov = D @ np.diag(v) @ D.T
            delta = D @ p[:, f]
            stat = delta @ np.linalg.pinv(cov) @ delta
            hetero.append(dict(scope=s, feature=F[f], statistic=stat, p=chi2.sf(stat, 4)))
    table(
        "platform_heterogeneity",
        pd.concat([holm(g) for _, g in pd.DataFrame(hetero).groupby("scope")]),
    )

    pooled = np.load(CACHE / "pooled_false_rest.npz")
    p = pooled["point"]
    b = pooled["draws"]

    fig, axes = plt.subplots(3, 3, figsize=(7.1, 6.6), layout="constrained")
    norm = TwoSlopeNorm(vmin=-0.10, vcenter=0, vmax=0.50)
    for f, ax in enumerate(axes.flat):
        if f >= 7:
            ax.set_visible(False)
            continue
        im = ax.imshow(p[f], cmap="RdBu_r", norm=norm)
        for j, k in itertools.product(range(3), repeat=2):
            ax.text(
                k,
                j,
                f"{p[f, j, k]:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if p[f, j, k] > 0.3 else "black",
            )
            if j == k:
                ax.add_patch(
                    Rectangle((k - 0.5, j - 0.5), 1, 1, fill=False, edgecolor="black", lw=1)
                )
        ax.set_xticks(range(3), MODELS)
        ax.set_yticks(range(3), MODELS)
        ax.tick_params(length=0)
        ax.set_title(f"({chr(97 + f)}) " + SHORT[f], fontsize=10)
    fig.supxlabel("Factuality annotator")
    fig.supylabel("Discourse annotator")
    fig.colorbar(im, ax=list(axes.flat[:7]), shrink=0.65, label=r"Association ($\phi$)")
    save(fig, "cross_model_associations")
    prev = pd.read_csv(TAB / "pooled_prevalence.csv")
    labels = F + ["Predicted falsehood"]
    fig, ax = plt.subplots(figsize=(4.5, 4), layout="constrained")
    for j, m in enumerate(MODELS):
        q = prev[prev.model.eq(m)].set_index("feature").loc[labels]
        ax.errorbar(
            q.estimate * 100,
            np.arange(8) + (j - 1) * 0.20,
            xerr=[(q.estimate - q.ci_low) * 100, (q.ci_high - q.estimate) * 100],
            fmt="o",
            color=COL[j],
            capsize=2,
            ms=4,
            label=m,
        )
    ax.set_yticks(range(8), SHORT + ["Predicted falsehood"])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Weighted posts (%)")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=3, frameon=False)
    save(fig, "discourse_prevalence")
