"""Shared file conventions and label order."""

import os
from pathlib import Path

import pandas as pd

DATA = Path(os.environ.get("STUDY_DATA", "data"))
OUT = Path(os.environ.get("STUDY_RESULTS", "results"))
FEATURES = [
    "Conspiracy",
    "Political bias",
    "Propaganda intent",
    "Antagonistic framing",
    "Narrative presence",
    "Low argument quality",
    "Manipulation",
]

FACTS = ["TRUE", "PARTLY_TRUE", "UNPROVEN", "MOSTLY_FALSE", "FALSE"]
SCALE = {"Qwen": "qwen_3_6_35b_or", "Opus": "claude_opus_4_7", "Flash": "gemini_3_flash"}


def frame(name, keys, verdict, features=False, partial=False):
    df = pd.read_csv(DATA / (name + ".csv"), dtype={"row_id": str})
    if df[keys].isna().any().any() or df.duplicated(keys).any():
        raise ValueError(f"{name}: expected unique, nonmissing keys {keys}")
    if not df[verdict].isin(FACTS).all():
        raise ValueError(f"{name}: unknown or missing {verdict}")
    if features:
        values = df[FEATURES]
        valid = values.isin([0, 1]) | (partial & values.isna())
        if not valid.all().all():
            raise ValueError(f"{name}: expected binary indicators")
    return df
