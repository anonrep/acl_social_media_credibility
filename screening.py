"""Cross-validated discourse and factuality screening at equal review volumes."""

import argparse
import itertools
import json
import time

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from common import FACTS, FEATURES, frame
from common import OUT as ROOT
from models import DISPLAY, TIERS

OUT = ROOT / "screening"
TASKS = [
    "conspiracy",
    "political_bias",
    "custom17_high5",
    "entity_framing",
    "narrative_claims",
    "argumentation_quality",
    "acl20",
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
SEED = 20261211


def present(v):
    if isinstance(v, list):
        return any(present(z) for z in v)
    return v is not None and str(v).strip().lower() not in ("", "none", "null", "nan", "[]")


def flag(task, a):
    if task == "conspiracy":
        return a["label"] == "conspiracy"
    if task == "political_bias":
        return a["label"] in ("left", "right")
    if task == "custom17_high5":
        return present(a["high_level_categories"])
    if task == "entity_framing":
        value = a["label"]
        if not present(value):
            return False
        if isinstance(value, str):
            value = [value]
        assert isinstance(value, list)
        return bool(NEGATIVE.intersection(value))
    if task == "narrative_claims":
        return present(a["superclaim"])
    if task == "acl20":
        return present(a["labels"])
    a = np.array([a[k]["label"] for k in ("cogency", "effectiveness", "reasonableness")], float)
    assert np.isfinite(a).all() and np.isin(a, [1, 2, 3]).all()
    return a.mean() < 2


def load():
    g = frame("gold", ["row_id"], "gold", True).set_index("row_id")
    pred = frame("predictions", ["model", "row_id"], "prediction", True, True)
    y = g.gold.isin(FACTS[3:]).to_numpy()
    models = list(TIERS)
    cheap = [m for m in models if TIERS[m] == "Low"]
    x, labels = {}, {}
    for m in models:
        paired = pred[pred.model.eq(m)].set_index("row_id").loc[g.index]
        x[m] = paired[FEATURES].to_numpy(float)
        labels[m] = paired.prediction.map(FACTS.index).to_numpy(int)
    return g, y, x, labels, models, cheap, DISPLAY, TIERS


def folds(y, lang, rng):
    f = np.empty(len(y), int)
    for l, v in itertools.product(["en", "de"], [False, True]):
        ii = np.flatnonzero((lang == l) & (y == v))
        rng.shuffle(ii)
        f[ii] = np.arange(len(ii)) % 10
    return f


def make_weights(y, lang, B, seed):
    # Condition on language/target composition, as in stratified CV.
    rng = np.random.default_rng(seed)
    w = np.zeros((B + 1, len(y)), float)
    w[0] = 1
    for l, v in itertools.product(["en", "de"], [False, True]):
        ix = np.flatnonzero((lang == l) & (y == v))
        w[1:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=B)
    assert np.all(w.sum(1) == len(y)) and np.all(w[:, y].sum(1) == y.sum())
    return w


def rules(x):
    defs = [
        (s, k)
        for length in range(1, 8)
        for s in itertools.combinations(range(7), length)
        for k in range(1, length + 1)
    ]
    P = np.column_stack([x[:, s].sum(1) >= k for s, k in defs]).astype(float)
    assert P.shape[1] == 448
    # Duplicate predictions are interchangeable at all weights. Keep the final
    # canonical rule to preserve the earlier deterministic tie convention.
    _, reverse_index = np.unique(P[:, ::-1], axis=1, return_index=True)
    take = np.sort(447 - reverse_index)
    return P[:, take], take


def select(tp, fp, npos, nneg):
    fn = npos[:, None] - tp
    tn = nneg[:, None] - fp
    score = 0.5 * (
        np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) > 0)
        + np.divide(2 * tn, 2 * tn + fp + fn, out=np.zeros_like(tp), where=(2 * tn + fp + fn) > 0)
    )
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    eligible = score == score.max(1, keepdims=True)
    secondary = np.where(eligible, precision, -1)
    eligible &= secondary == secondary.max(1, keepdims=True)
    return eligible.shape[1] - 1 - np.argmax(eligible[:, ::-1], axis=1)


def calibrated_tp(total_counts, total_positive, test_counts, test_positive, quota):
    risk = (total_positive - test_positive + 1) / (total_counts - test_counts + 2)
    greater = risk[:, :, None] > risk[:, None, :]  # source category i outranks j
    equal = risk[:, :, None] == risk[:, None, :]
    above = np.einsum("bi,bij->bj", test_counts, greater)
    tied = np.einsum("bi,bij->bj", test_counts, equal)
    fraction = np.clip(
        np.divide(quota[:, None] - above, tied, out=np.zeros_like(tied), where=tied > 0), 0, 1
    )
    assert np.allclose((fraction * test_counts).sum(1), quota, atol=1e-8)
    return (fraction * test_positive).sum(1)


def evaluate(x, y, lang, factuality, w, repeats=100, seed=20261210, progress=""):
    """Batched full refit; return CV-average review/recall/precision, B+1 rows.

    Positive/negative counts are bootstrap multiplicities. Fold assignment is
    by ORIGINAL post identity and reused for all methods and bootstrap draws.
    """
    P, ruleids = rules(x)
    B = len(w)
    n = len(y)
    ix = np.arange(B)
    totals_pos = w[:, y].sum(1)
    totals_neg = w[:, ~y].sum(1)
    total_tp = w[:, y] @ P[y]
    total_fp = w[:, ~y] @ P[~y]
    catm = [np.eye(5)[c] for c in factuality]
    cat_total = [w @ c for c in catm]
    cat_pos = [w[:, y] @ c[y] for c in catm]
    values = np.zeros((B, 3 + len(factuality) * 2))
    saved_oof = []
    selected = np.zeros(448, int)
    rng = np.random.default_rng(seed)
    start = time.monotonic()
    for rep in range(repeats):
        fold = folds(y, lang, rng)
        tp = np.zeros(B)
        flagged = np.zeros(B)
        ftp = np.zeros((B, len(factuality)))
        oof = np.zeros(n, bool)
        for f in range(10):
            test = fold == f
            pos = test & y
            neg = test & ~y
            etp = w[:, pos] @ P[pos]
            efp = w[:, neg] @ P[neg]
            rule = select(
                total_tp - etp,
                total_fp - efp,
                totals_pos - w[:, pos].sum(1),
                totals_neg - w[:, neg].sum(1),
            )
            quota = etp[ix, rule] + efp[ix, rule]
            tp += etp[ix, rule]
            flagged += quota
            oof[test] = P[test, rule[0]].astype(bool)
            selected[ruleids[rule[0]]] += 1
            for j, c in enumerate(catm):
                ftp[:, j] += calibrated_tp(
                    cat_total[j], cat_pos[j], w[:, test] @ c[test], w[:, pos] @ c[pos], quota
                )
        values[:, 0] += flagged / n
        values[:, 1] += tp / totals_pos
        values[:, 2] += np.divide(tp, flagged, out=np.zeros(B), where=flagged > 0)
        for j in range(len(factuality)):
            values[:, 3 + 2 * j] += ftp[:, j] / totals_pos
            values[:, 4 + 2 * j] += np.divide(
                ftp[:, j], flagged, out=np.zeros(B), where=flagged > 0
            )
        saved_oof.append(oof)
        if progress and (rep + 1) % 10 == 0:
            print(
                progress,
                "repeat",
                rep + 1,
                "/",
                repeats,
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    return values / repeats, np.array(saved_oof), selected


def interval(point, draw):
    lo, hi = np.quantile(draw, [0.025, 0.975])
    # Keep the originally specified absolute-tail centered-bootstrap test as
    # primary. Export equal-tail inversion as a sensitivity check, since rule
    # selection can yield skewed errors. Intervals are pointwise, not Holm CIs.
    error = draw - point
    lower = (1 + np.sum(error <= point)) / (len(draw) + 1)
    upper = (1 + np.sum(error >= point)) / (len(draw) + 1)
    return dict(
        estimate=float(point),
        ci_low=float(2 * point - hi),
        ci_high=float(2 * point - lo),
        percentile_low=float(lo),
        percentile_high=float(hi),
        bootstrap_mean=float(draw.mean()),
        p=float((1 + np.sum(np.abs(error) >= abs(point))) / (len(draw) + 1)),
        p_equal_tail_sensitivity=float(min(1, 2 * min(lower, upper))),
    )


def summarize(v, models, names, kind, n):
    rows = []
    for j, m in enumerate(models):
        delta = v[:, 1] - v[:, 3 + 2 * j]
        rows.append(
            dict(
                model=m,
                name=names[m],
                n=n,
                review=v[0, 0],
                discourse_recall=v[0, 1],
                factuality_recall=v[0, 3 + 2 * j],
                discourse_precision=v[0, 2],
                factuality_precision=v[0, 4 + 2 * j],
                comparison=kind,
                **interval(delta[0], delta[1:]),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--part", choices=["human", "llm", "all"], default="all")

    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    g, y, x, labels, models, cheap, names, tiers = load()
    lang = g.language.to_numpy()
    R = args.repeats
    B = args.bootstrap
    if args.part in ["human", "all"]:
        w = make_weights(y, lang, B, SEED)
        v, oof, selection = evaluate(
            g[FEATURES].to_numpy(bool), y, lang, [labels[m] for m in cheap], w, R, progress="Human"
        )
        rows = summarize(v, cheap, names, "human_discourse_vs_low_tier", len(y))
        adj = multipletests([r["p"] for r in rows], method="holm")[1]
        for r, p in zip(rows, adj):
            r["p_holm"] = p
        adj_equal = multipletests([r["p_equal_tail_sensitivity"] for r in rows], method="holm")[1]
        for r, p in zip(rows, adj_equal):
            r["p_holm_equal_tail_sensitivity"] = p
        pd.DataFrame(rows).to_csv(OUT / "human_paired_tests.csv", index=False)
        lift = v[:, 1] / v[:, 0]
        excess = v[:, 1] - v[:, 0]
        random = dict(
            recall_excess=interval(excess[0], excess[1:]),
            lift={
                k: vv
                for k, vv in interval(lift[0], lift[1:]).items()
                if k != "p" and not k.startswith("p_")
            },
        )
        (OUT / "human_random_test.json").write_text(json.dumps(random, indent=2))
        np.savez_compressed(
            OUT / "human_bootstrap.npz", values=v, models=np.array(cheap), selected_rules=selection
        )
        print("HUMAN TESTS", pd.DataFrame(rows).to_string(index=False), flush=True)
        print("RANDOM", random, flush=True)
    if args.part in ["llm", "all"]:
        rows = []
        for m in models:
            good = np.isfinite(x[m]).all(1)
            yy = y[good]
            ll = lang[good]
            xx = x[m][good].astype(bool)
            cc = labels[m][good]
            w = make_weights(yy, ll, B, SEED)
            v, oof, selected = evaluate(xx, yy, ll, [cc], w, R, progress=names[m])
            row = summarize(v, [m], names, "same_model_discourse_vs_factuality", len(yy))[0]
            row.update(
                tier=tiers[m],
                n_positive=int(yy.sum()),
                n_en=int(sum(ll == "en")),
                n_de=int(sum(ll == "de")),
                coverage=float(good.mean()),
                raw_false_review=float(np.isin(cc, [3, 4]).mean()),
                raw_false_recall=float(np.isin(cc[yy], [3, 4]).mean()),
                raw_not_true_review=float((cc != 0).mean()),
                raw_not_true_recall=float((cc[yy] != 0).mean()),
            )

            rows.append(row)
        adjusted = multipletests([r["p"] for r in rows], method="holm")[1]
        for r, p in zip(rows, adjusted):
            r["p_holm"] = float(p)
        pd.DataFrame(rows).to_csv(OUT / "llm_paired_tests.csv", index=False)


if __name__ == "__main__":
    main()
