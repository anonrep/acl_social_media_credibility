"""Binary comparison on shared, interpretable verdicts."""

import json
from collections import Counter

import pandas as pd

from common import DATA, FACTS, OUT


def parse_verdict(raw):
    text = raw.strip()
    if ":" in text:
        try:
            text = max(
                (part.rsplit(":", 1) for part in text.split(";")), key=lambda pair: int(pair[1])
            )[0]
        except (ValueError, IndexError):
            return None
    return text.strip().upper().replace(" ", "_").replace("-", "_")


def binary(label):
    return "true" if label in {"TRUE", "MOSTLY_TRUE"} else "not_true"


def score(keys, gold, predictions):
    y = [binary(gold[k]) for k in keys]
    p = [binary(predictions[k]) for k in keys]
    out = {
        "n": len(keys),
        "accuracy": sum(a == b for a, b in zip(y, p)) / len(keys),
        "gold_counts": dict(Counter(y)),
        "prediction_counts": dict(Counter(p)),
        "confusion": {
            a: {b: sum(u == a and v == b for u, v in zip(y, p)) for b in ["not_true", "true"]}
            for a in ["not_true", "true"]
        },
        "classes": {},
    }
    for label in ["not_true", "true"]:
        tp = sum(a == label and b == label for a, b in zip(y, p))
        actual = y.count(label)
        predicted = p.count(label)
        out["classes"][label] = {
            "precision": tp / predicted if predicted else 0,
            "recall": tp / actual if actual else 0,
            "f1": 2 * tp / (actual + predicted) if actual + predicted else 0,
        }
    out["macro_f1"] = sum(c["f1"] for c in out["classes"].values()) / 2
    return out


def compare(df):
    if df.row_id.isna().any() or df.row_id.duplicated().any():
        raise ValueError("Expected one row per post")
    df = df.set_index("row_id")
    parsed = df.apply(lambda col: col.map(parse_verdict))
    valid = parsed.gold.isin(FACTS)
    for col in parsed.columns.drop("gold"):
        allowed = FACTS + (
            ["MOSTLY_TRUE", "UNSUBSTANTIATED"]
            if col in ("majority_verdict", "summary_verdict")
            else []
        )
        valid &= parsed[col].isin(allowed)
    keys = parsed.index[valid].tolist()
    if not keys:
        raise ValueError("No complete rows with recognized verdicts")
    return {col: score(keys, parsed.gold, parsed[col]) for col in parsed.columns.drop("gold")}


if __name__ == "__main__":
    df = pd.read_csv(DATA / "baselines.csv", dtype=str, keep_default_na=False)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "binary_scores.json").write_text(json.dumps(compare(df), indent=2))
