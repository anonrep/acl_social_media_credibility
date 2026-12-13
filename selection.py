"""Sensitivity to alternative discourse indicators selected on training posts."""

import itertools
import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from common import OUT as ROOT
from common import frame

OUT = ROOT / "selection"
SEED = 20261209
FAMILIES = [
    "Conspiracy",
    "Political bias",
    "Propaganda intent",
    "Entity framing",
    "Narrative presence",
    "Argument quality",
    "Manipulation",
]
OLD = [
    "Conspiracy",
    "Political bias",
    "Propaganda intent",
    "Antagonistic framing",
    "Narrative presence",
    "Low argument quality",
    "Manipulation",
]
MODELS = ["Qwen", "Opus", "Flash"]
TASKS = [
    "conspiracy",
    "political_bias",
    "custom17_high5",
    "entity_framing",
    "narrative_claims",
    "argumentation_quality",
    "acl20",
    "disinformation_detection",
]
FACTS = ["TRUE", "PARTLY_TRUE", "UNPROVEN", "MOSTLY_FALSE", "FALSE"]
INTENTS = [
    "Distort Reality and Rewrite the Past",
    "Shift Blame and Justify Aggression",
    "Delegitimize the Opponent",
    "Manufacture Consent and Identity",
    "Confuse and Distract",
]
TECH = [
    "Name calling/Labeling",
    "Repetition",
    "Doubt",
    "Reductio ad hitlerum",
    "Appeal to fear/prejudice",
    "Straw man",
    "Loaded language",
    "Bandwagon",
    "Smears",
    "Obfuscation, Intentional vagueness, Confusion",
    "Glittering generalities (Virtue)",
    "Causal oversimplification",
    "Appeal to authority",
    "Red herring",
    "Thought-terminating cliché",
    "Black-and-white fallacy",
    "Slogans",
    "Whataboutism",
    "Exaggeration/Minimisation",
    "Flag-waving",
]
NEGATIVE = {
    "Deceiver",
    "Tyrant",
    "Bigot",
    "Instigator",
    "Corrupt",
    "Foreign Adversary",
    "Terrorist",
    "Conspirator",
    "Scapegoat",
    "Incompetent",
}
HERO = {"Guardian", "Martyr", "Peacemaker", "Rebel", "Underdog", "Virtuous"}
VICTIM = {"Forgotten", "Exploited", "Victim", "Scapegoat"}
spec = []


def add(family, key, label):
    spec.append(dict(family=family, key=key, definition=label))


add(0, "conspiracy", "Conspiracy present")
for k, l in [("bias", "Left or right"), ("left", "Left"), ("right", "Right")]:
    add(1, k, l)
add(2, "intent", "Any propaganda intent")
for i, name in enumerate(INTENTS, 1):
    add(2, f"intent_{i}", name)
for k, l in [
    ("antagonist", "Antagonistic framing"),
    ("hero", "Heroic framing"),
    ("victim", "Victim framing"),
    ("any_role", "Any non-neutral framing"),
]:
    add(3, k, l)
add(4, "narrative", "Narrative present")
for k, l in [
    ("mean15", "Mean quality <1.5"),
    ("mean2", "Mean quality <2"),
    ("mean25", "Mean quality <2.5"),
    ("mean1", "Mean quality <=1"),
    ("cogency", "Cogency <2"),
    ("effectiveness", "Effectiveness <2"),
    ("reasonableness", "Reasonableness <2"),
]:
    add(5, k, l)
add(6, "manipulation", "Any manipulation technique")
for i, name in enumerate(TECH):
    add(6, f"tech_{i}", name)
assert len(spec) == 43
KEYS = [s["key"] for s in spec]
GROUPS = [np.array([j for j, s in enumerate(spec) if s["family"] == f]) for f in range(7)]
CANON = np.array(
    [
        KEYS.index(k)
        for k in [
            "conspiracy",
            "bias",
            "intent",
            "antagonist",
            "narrative",
            "mean2",
            "manipulation",
        ]
    ]
)
RULES = [
    (sub, k)
    for size in range(1, 8)
    for sub in itertools.combinations(range(7), size)
    for k in range(1, size + 1)
]
SUB = np.zeros((7, len(RULES)), np.int8)
for j, (sub, k) in enumerate(RULES):
    SUB[list(sub), j] = 1
THRESH = np.array([k for sub, k in RULES])
assert len(RULES) == 448


def save(name, rows):
    d = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    d.to_csv(OUT / (name + ".csv"), index=False)
    return d


def present(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return any(present(x) for x in v)
    return v is not None and str(v).strip().lower() not in {"", "none", "null", "nan", "[]"}


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return np.nan


def norm(v):
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", str(v).lower()))


ALIASES = {norm(t): i for i, t in enumerate(TECH)}
for i, aliases in {
    0: ["name calling/labeling"],
    3: ["reductium ad hitlerum"],
    4: ["appeal to fear prejudice"],
    8: ["smear"],
    9: ["obsfucation intentional vagueness confusion"],
    10: ["glitering generalities", "glittering generalities"],
    11: ["causal oversimplificarion"],
    14: ["thought terminating clich", "though terminating clich"],
    15: ["black white fallacy", "black and white fallacy"],
    16: ["slogan"],
    18: ["exaggeration/minimization"],
    19: ["flag waving patriotic appeal"],
}.items():
    for a in aliases:
        ALIASES[norm(a)] = i
unmapped = Counter()


def technique_set(labels):
    out = set()
    for v in labels:
        if not present(v):
            continue
        if norm(v) == "doubtnamecallinglabeling":
            out.update([0, 2])
        elif norm(v) in ALIASES:
            out.add(ALIASES[norm(v)])
        else:
            unmapped[str(v)] += 1
    return out


def vector(conspiracy, bias, intent, roles, narrative, arg, tech, human=False):
    intent = set(str(x) for x in intent if present(x))
    roles = set(roles)
    techset = technique_set(tech)
    mean = np.nanmean(arg)
    d = {
        "conspiracy": conspiracy,
        "bias": bias in ["left", "right"],
        "left": bias == "left",
        "right": bias == "right",
        "intent": bool(intent),
        "narrative": narrative,
        "mean15": mean < 1.5,
        "mean2": mean < 2,
        "mean25": mean < 2.5,
        "mean1": mean <= 1,
        **{k: arg[i] < 2 for i, k in enumerate(["cogency", "effectiveness", "reasonableness"])},
        "manipulation": present(tech),
    }
    d.update(
        {
            f"intent_{i}": str(i) in intent if human else name in intent
            for i, name in enumerate(INTENTS, 1)
        }
    )
    if human:
        d.update(
            antagonist="villain/antagonist" in roles,
            hero="hero/protagonist" in roles,
            victim="victim/scapegoat/forgotten" in roles,
            any_role=bool(
                roles & {"villain/antagonist", "hero/protagonist", "victim/scapegoat/forgotten"}
            ),
        )
    else:
        d.update(
            antagonist=bool(roles & NEGATIVE),
            hero=bool(roles & HERO),
            victim=bool(roles & VICTIM),
            any_role=any(present(r) for r in roles),
        )
    d.update({f"tech_{i}": i in techset for i in range(len(TECH))})
    return [d[k] for k in KEYS]


def phi(X, y, w=None):
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    y = np.asarray(y, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    px = w @ X
    py = w @ y
    pxy = (w * y) @ X
    den = np.sqrt(np.maximum(px * (1 - px) * py * (1 - py), 0))
    valid = (px > 1e-10) & (px < 1 - 1e-10) & (py > 1e-10) & (py < 1 - 1e-10)
    return np.divide(pxy - px * py, den, out=np.full_like(px, np.nan), where=valid)


def metrics(y, p):
    p = np.asarray(p, bool)
    p = p[:, None] if p.ndim == 1 else p
    y = np.asarray(y, bool)
    tp = (p & y[:, None]).sum(0)
    fp = (p & ~y[:, None]).sum(0)
    fn = (~p & y[:, None]).sum(0)
    tn = (~p & ~y[:, None]).sum(0)

    def div(a, b):
        return np.divide(
            a, b, out=np.zeros(np.broadcast_shapes(np.shape(a), np.shape(b))), where=b != 0
        )

    return dict(
        precision=div(tp, tp + fp),
        recall=div(tp, tp + fn),
        macro_f1=0.5 * (div(2 * tp, 2 * tp + fp + fn) + div(2 * tn, 2 * tn + fp + fn)),
        flagged=p.mean(0),
    )


def choose_defs(X, y):
    vals = phi(X, y)
    counts = X.sum(0)
    allowed = (counts >= 10) & ((len(y) - counts) >= 10) & np.isfinite(vals)
    picked = []
    for f, grp in enumerate(GROUPS):
        eligible = grp[allowed[grp]]
        if not len(eligible):
            picked.append(CANON[f])
        else:
            picked.append(eligible[np.argmax(vals[eligible])])
    return np.array(picked)


def choose_rules(y, p):
    sc = metrics(y, p)
    eligible = np.flatnonzero((sc["recall"] >= 0.25) & (sc["flagged"] >= 0.05))
    first = np.lexsort((sc["precision"], sc["macro_f1"]))[-1]
    second = (
        eligible[np.lexsort((sc["recall"][eligible], sc["precision"][eligible]))[-1]]
        if len(eligible)
        else first
    )
    return [first, second]


def folds(y, lang, ids, rng):
    f = np.empty(len(y), int)
    # Copies of a bootstrap-sampled source post always share a fold.
    for l, v in itertools.product(["en", "de"], [False, True]):
        rows = np.flatnonzero((lang == l) & (y == v))
        unique = np.unique(ids[rows])
        rng.shuffle(unique)
        mapping = {x: j % 10 for j, x in enumerate(unique)}
        f[rows] = [mapping[x] for x in ids[rows]]
    assert all(len(set(f[ids == i])) == 1 for i in np.unique(ids))
    return f


def evaluate(X, y, lang, ids, rng, all_pipelines=True, keep=False):
    fold = folds(y, lang, ids, rng)
    globaldefs = choose_defs(X, y)
    kinds = (
        ["fixed", "global_definitions", "train_definitions"]
        if all_pipelines
        else ["train_definitions"]
    )
    p_oof = {k: np.zeros((len(y), 2), bool) for k in kinds}
    x_oof = np.zeros((len(y), 7), bool)
    training = []
    selections = []
    for f in range(10):
        tr = fold != f
        te = ~tr
        chosen = choose_defs(X[tr], y[tr])
        x_oof[te] = X[te][:, chosen]
        training.append(phi(X[tr][:, chosen], y[tr]))
        for kind in kinds:
            defs = (
                CANON if kind == "fixed" else globaldefs if kind == "global_definitions" else chosen
            )
            P = (X[:, defs].astype(np.int8) @ SUB) >= THRESH
            rules = choose_rules(y[tr], P[tr])
            p_oof[kind][te] = P[te][:, rules]
            if keep:
                for obj, r in enumerate(rules):
                    selections.append(
                        dict(
                            fold=f,
                            pipeline=kind,
                            objective=obj,
                            rule=r,
                            definitions="|".join(KEYS[i] for i in defs),
                        )
                    )
    result = {k: {m: float(v[0]) for m, v in metrics(y, p_oof[k]).items()} for k in kinds}
    secondary = {k: {m: float(v[1]) for m, v in metrics(y, p_oof[k]).items()} for k in kinds}
    return result, secondary, phi(x_oof, y), np.mean(training, axis=0), selections, p_oof, x_oof


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold = frame("gold_candidate_values", ["row_id"], "gold")
    if not gold[KEYS].isin([0, 1]).all().all():
        raise ValueError("Provide complete binary candidate indicators")
    X = gold[KEYS].to_numpy(bool)
    y = gold.gold.isin(["FALSE", "MOSTLY_FALSE"]).to_numpy()
    lang = gold.language.to_numpy()
    ids = np.arange(len(y))
    save(
        "candidate_definitions",
        [
            dict(
                candidate=j,
                family=FAMILIES[s["family"]],
                **{k: v for k, v in s.items() if k != "family"},
                canonical=j in CANON,
                gold_positive=int(X[:, j].sum()),
            )
            for j, s in enumerate(spec)
        ],
    )
    gp = phi(X, y)
    chosen = choose_defs(X, y)
    save(
        "frozen_gold_selection",
        [
            dict(
                family=FAMILIES[f],
                candidate=int(j),
                definition=spec[j]["definition"],
                canonical_definition=spec[CANON[f]]["definition"],
                selected_phi=gp[j],
                canonical_phi=gp[CANON[f]],
            )
            for f, j in enumerate(chosen)
        ],
    )
    # Gold candidate intervals, conditional on definitions (not selection-adjusted).
    rng = np.random.default_rng(SEED)
    bootphi = []
    for b in range(2000):
        ix = np.concatenate(
            [
                rng.choice(np.flatnonzero(lang == l), sum(lang == l), replace=True)
                for l in ["en", "de"]
            ]
        )
        bootphi.append(phi(X[ix], y[ix]))
    bp = np.array(bootphi)
    rows = []
    for j, s in enumerate(spec):
        rows.append(
            dict(
                family=FAMILIES[s["family"]],
                definition=s["definition"],
                canonical=j in CANON,
                phi=gp[j],
                ci_low=np.nanquantile(bp[:, j], 0.025),
                ci_high=np.nanquantile(bp[:, j], 0.975),
                n=len(y),
                positive=int(X[:, j].sum()),
            )
        )
    save("gold_definition_associations", rows)
    repeated = []
    sec = []
    asrows = []
    sel = []
    oof = []
    rng = np.random.default_rng(SEED + 1)
    for repeat in range(100):
        res, secondary, ap, tr, ss, po, xo = evaluate(X, y, lang, ids, rng, keep=True)
        repeated.extend(dict(repeat=repeat, pipeline=k, **v) for k, v in res.items())
        sec.extend(dict(repeat=repeat, pipeline=k, **v) for k, v in secondary.items())
        asrows.extend(
            dict(repeat=repeat, family=FAMILIES[f], training_phi=tr[f], heldout_phi=ap[f])
            for f in range(7)
        )
        sel.extend(dict(repeat=repeat, **r) for r in ss)
        oof.append(np.stack([po[k] for k in res], axis=1))
        if repeat % 25 == 0:
            print("CV repeat", repeat, flush=True)
    rep = save("screening_cv", repeated)
    save("screening_precision_cv", sec)
    ar = save("association_cv", asrows)
    save("fold_selection", sel)
    np.savez_compressed(
        OUT / "oof_predictions.npz",
        predictions=np.stack(oof),
        row_id=gold.row_id.to_numpy(str),
        y=y,
    )
    # Entire procedure bootstrap, with source-grouped folds to avoid leakage.
    br = []
    bar = []
    rng = np.random.default_rng(SEED + 2)
    for b in range(400):
        ix = np.concatenate(
            [
                rng.choice(np.flatnonzero(lang == l), sum(lang == l), replace=True)
                for l in ["en", "de"]
            ]
        )
        res, _, ap, tr, _, _, _ = evaluate(X[ix], y[ix], lang[ix], ids[ix], rng)
        br.extend(dict(bootstrap=b, pipeline=k, **v) for k, v in res.items())
        bar.extend(
            dict(bootstrap=b, family=FAMILIES[f], heldout_phi=ap[f], optimism=tr[f] - ap[f])
            for f in range(7)
        )
        if b % 100 == 0:
            print("Bootstrap", b, flush=True)
    br = save("screening_bootstrap", br)
    bar = save("association_bootstrap", bar)
    summary = []
    for kind, g in rep.groupby("pipeline", sort=False):
        for met in ["macro_f1", "precision", "recall", "flagged"]:
            vals = br.loc[br.pipeline.eq(kind), met]
            summary.append(
                dict(
                    pipeline=kind,
                    metric=met,
                    estimate=g[met].mean(),
                    ci_low=vals.quantile(0.025),
                    ci_high=vals.quantile(0.975),
                )
            )
    save("screening_summary", summary)
    differences = []
    for a, b in [("global_definitions", "train_definitions"), ("fixed", "train_definitions")]:
        for met in ["macro_f1", "precision", "recall", "flagged"]:
            p = rep.pivot(index="repeat", columns="pipeline", values=met)
            q = br.pivot(index="bootstrap", columns="pipeline", values=met)
            delta = q[a] - q[b]
            differences.append(
                dict(
                    contrast=a + " minus " + b,
                    metric=met,
                    estimate=(p[a] - p[b]).mean(),
                    ci_low=delta.quantile(0.025),
                    ci_high=delta.quantile(0.975),
                )
            )
    save("paired_pipeline_differences", differences)
    # Null permutations preserve language composition and re-run selection.
    perms = []
    rng = np.random.default_rng(SEED + 3)
    for p in range(999):
        yp = y.copy()
        for l in ["en", "de"]:
            ii = np.flatnonzero(lang == l)
            yp[ii] = rng.permutation(yp[ii])
        res, _, ap, _, _, _, _ = evaluate(X, yp, lang, ids, rng, all_pipelines=False)
        perms.append([*ap, res["train_definitions"]["macro_f1"]])
        if p % 250 == 0:
            print("Permutation", p, flush=True)
    perms = np.array(perms)
    np.save(OUT / "selection_null.npy", perms)
    observed = np.array(
        [ar.loc[ar.family.eq(f), "heldout_phi"].mean() for f in FAMILIES]
        + [rep.loc[rep.pipeline.eq("train_definitions"), "macro_f1"].mean()]
    )
    # Repeat-averaged observed statistic versus single-repeat null is not matched.
    # Use one independently seeded CV repetition for BOTH observed and null tests.
    rng = np.random.default_rng(SEED + 30)
    obres, _, obphi, _, _, _, _ = evaluate(X, y, lang, ids, rng, all_pipelines=False)
    obtest = np.r_[obphi, obres["train_definitions"]["macro_f1"]]
    pv = (1 + (perms >= obtest).sum(0)) / 1000
    adj = multipletests(pv, method="holm")[1]
    save(
        "selection_aware_permutation_tests",
        [
            dict(
                statistic=f,
                test_observed=obtest[j],
                repeat_average=observed[j],
                null_mean=np.nanmean(perms[:, j]),
                p_one_sided=pv[j],
                p_holm=adj[j],
            )
            for j, f in enumerate(FAMILIES + ["Screening macro-F1"])
        ],
    )
    summary = []
    for f in FAMILIES:
        a = ar[ar.family.eq(f)]
        b = bar[bar.family.eq(f)]
        summary.append(
            dict(
                family=f,
                training_phi=a.training_phi.mean(),
                heldout_phi=a.heldout_phi.mean(),
                heldout_ci_low=b.heldout_phi.quantile(0.025),
                heldout_ci_high=b.heldout_phi.quantile(0.975),
                optimism=(a.training_phi - a.heldout_phi).mean(),
                optimism_ci_low=b.optimism.quantile(0.025),
                optimism_ci_high=b.optimism.quantile(0.975),
            )
        )
    save("association_selection_summary", summary)


if __name__ == "__main__":
    main()
