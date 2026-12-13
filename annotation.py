"""Format a zero-shot annotation request; no provider credentials required."""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
SYSTEM_MESSAGE = "You are a social media data analyst and have to annotate raw social media posts according to these instructions"
ACL20_LABELS = [
    {
        "name": "Name calling/Labeling",
        "definition": "Labels a target with insulting, demeaning, fear-inducing, or strongly positive/negative expression instead of evidence.",
    },
    {
        "name": "Repetition",
        "definition": "Repeats the same message, phrase, claim, or idea to make it memorable or accepted.",
    },
    {
        "name": "Doubt",
        "definition": "Raises uncertainty about credibility without direct refutation.",
    },
    {
        "name": "Reductio ad hitlerum",
        "definition": "Discredits by association with Hitler, Nazis, fascism, or WWII analogies.",
    },
    {
        "name": "Appeal to fear/prejudice",
        "definition": "Uses fear, threat, anxiety, or existing prejudice to persuade.",
    },
    {
        "name": "Straw man",
        "definition": "Misrepresents or exaggerates an opponent’s position so it is easier to attack.",
    },
    {
        "name": "Loaded language",
        "definition": "Uses emotionally charged words or phrases to influence the audience.",
    },
    {
        "name": "Bandwagon",
        "definition": "Suggests a claim is correct/desirable because many support it.",
    },
    {
        "name": "Smears",
        "definition": "Damages a target’s reputation with accusations, insults, or negative characterization.",
    },
    {
        "name": "Obfuscation, Intentional vagueness, Confusion",
        "definition": "Uses unclear/vague/confusing wording to obscure meaning or avoid accountability.",
    },
    {
        "name": "Glittering generalities (Virtue)",
        "definition": "Uses vague positive values such as freedom, truth, justice, or patriotism to win approval.",
    },
    {
        "name": "Causal oversimplification",
        "definition": "Presents a complex event as having one simple cause or explanation.",
    },
    {
        "name": "Appeal to authority",
        "definition": "Uses a person/institution/status as support for a claim.",
    },
    {
        "name": "Red herring",
        "definition": "Introduces an irrelevant issue to distract from the main topic.",
    },
    {
        "name": "Thought-terminating cliché",
        "definition": "Uses a stock phrase to shut down debate or critical thought.",
    },
    {
        "name": "Black-and-white fallacy",
        "definition": "Frames only two extreme choices when more options exist.",
    },
    {
        "name": "Slogans",
        "definition": "Uses a brief memorable phrase to mobilize support/opposition.",
    },
    {
        "name": "Whataboutism",
        "definition": "Deflects criticism by pointing to another alleged wrongdoing.",
    },
    {
        "name": "Exaggeration/Minimisation",
        "definition": "Overstates or understates facts, scale, consequences, or importance.",
    },
    {
        "name": "Flag-waving",
        "definition": "Appeals to national/group/patriotic identity to justify/promote a claim.",
    },
]
ENTITY_FRAMING_LABELS = [
    {
        "name": "Guardian",
        "definition": "Heroes or guardians who protect values or communities, ensuring safety and upholding justice.",
    },
    {
        "name": "Martyr",
        "definition": "Individuals who sacrifice their well-being, or even their lives, for a greater good or cause.",
    },
    {
        "name": "Peacemaker",
        "definition": "Individuals who advocate for harmony, resolving conflicts and bringing about peace.",
    },
    {
        "name": "Rebel",
        "definition": "Revolutionaries who challenge the status quo and fight for significant change or liberation.",
    },
    {
        "name": "Underdog",
        "definition": "Entities who, despite a disadvantaged position, strive against greater forces and obstacles.",
    },
    {
        "name": "Virtuous",
        "definition": "Individuals portrayed as righteous, fair, and upholding high moral standards.",
    },
    {
        "name": "Instigator",
        "definition": "Those who initiate conflict and provoke violence or unrest.",
    },
    {
        "name": "Conspirator",
        "definition": "Individuals involved in plots and covert activities to undermine or deceive others.",
    },
    {
        "name": "Tyrant",
        "definition": "Leaders who abuse their power, ruling unjustly and oppressing others.",
    },
    {
        "name": "Foreign Adversary",
        "definition": "Entities from other nations creating geopolitical tension and acting against national interests.",
    },
    {
        "name": "Traitor",
        "definition": "Individuals who betray a cause or country, seen as disloyal and treacherous.",
    },
    {
        "name": "Spy",
        "definition": "Individuals engaged in espionage, gathering and transmitting sensitive information.",
    },
    {
        "name": "Saboteur",
        "definition": "Those who deliberately damage or obstruct systems to cause disruption.",
    },
    {
        "name": "Corrupt",
        "definition": "Individuals or entities engaging in unethical or illegal activities for personal gain.",
    },
    {
        "name": "Incompetent",
        "definition": "Entities causing harm through ignorance, lack of skill, or poor judgment.",
    },
    {
        "name": "Terrorist",
        "definition": "Individuals who engage in violence and terror to further ideological ends.",
    },
    {
        "name": "Deceiver",
        "definition": "Manipulators who twist the truth, spread misinformation, and undermine trust.",
    },
    {
        "name": "Bigot",
        "definition": "Individuals accused of hostility or discrimination against specific groups.",
    },
    {
        "name": "Forgotten",
        "definition": "Marginalized groups who are overlooked and ignored by society.",
    },
    {
        "name": "Exploited",
        "definition": "Individuals or groups used for others' gain, often without consent.",
    },
    {
        "name": "Victim",
        "definition": "People suffering harm due to circumstances beyond their control.",
    },
    {
        "name": "Scapegoat",
        "definition": "Entities unjustly blamed for problems or failures to divert attention.",
    },
]
CUSTOM17_LABELS = [
    {
        "name": "Guilt-by-association fallacy",
        "definition": "Nazi/WWII/Hitler/SS analogies or other reductio ad Hitlerum style association.",
    },
    {
        "name": "Historical Distortion / Revisionism",
        "definition": "Cherry-picking history, WWII nostalgia, Soviet glorification, fake quotes, rewritten history.",
    },
    {
        "name": "Dehumanization / Demonization",
        "definition": "Calling opponents subhuman, monsters, animals, evil, or using atrocity narratives.",
    },
    {
        "name": "Deflect and Justify I: Victimhood / Gaslighting",
        "definition": "Aggressor framed as victim; blame-shifting, moral inversion, denial.",
    },
    {
        "name": "Deflect and Justify II: Whataboutism",
        "definition": "False moral equivalence or hypocrisy framing to deflect.",
    },
    {
        "name": "Accusation of Propaganda / Media Distrust",
        "definition": "Claims the other side lies, mocks mainstream narratives, attacks trust.",
    },
    {
        "name": "Conspiracy Narratives",
        "definition": "CIA/Nuland/puppet government/coup/deep-state plots; assertion as proof.",
    },
    {
        "name": "Guilt by Association",
        "definition": "Attributes guilt to a group through affiliation or past ties.",
    },
    {
        "name": "Sarcasm / Ridicule / Strawman",
        "definition": "Mocking tone, caricature, exaggeration, emojis, simplified opponent position.",
    },
    {
        "name": "Emotional Manipulation / Shock Appeal",
        "definition": "Fearmongering, rape/torture narratives, nuclear threats, mass graves, shock claims.",
    },
    {
        "name": "False Authority / Fabrication",
        "definition": "Fake quotes, fabricated stats, unverified claims framed as facts.",
    },
    {
        "name": "Us vs. Them Framing / Identity Dichotomy",
        "definition": "Nationalist binaries, tribal solidarity, with-us-or-against-us rhetoric.",
    },
    {
        "name": "Realpolitik Framing / Moral Detachment",
        "definition": "Analytical justification of aggression through geopolitical realism.",
    },
    {
        "name": "Triumphalism / Victory Framing",
        "definition": "Claims of inevitable victory or ‘truth/history will prevail’.",
    },
    {
        "name": "Information Laundering / Rumor Seeding",
        "definition": "Unconfirmed reports, plausible deniability, rumor framing, sowing doubt.",
    },
    {
        "name": "Anti-Establishment / Anti-Globalist Framing",
        "definition": "Anti-NATO/EU/UN/WEF/West or anti-elite/globalist framing.",
    },
    {
        "name": "Logical Fallacies",
        "definition": "False dichotomy, causal oversimplification, circular reasoning, false balance, appeal to ignorance/probability.",
    },
]
CUSTOM_HIGH_LEVEL = [
    "Distort Reality and Rewrite the Past",
    "Shift Blame and Justify Aggression",
    "Delegitimize the Opponent",
    "Manufacture Consent and Identity",
    "Confuse and Distract",
]
DISINFO_LABELS = ["TRUE", "FALSE", "PARTLY_TRUE", "MOSTLY_FALSE", "UNPROVEN"]
CONSPIRACY_LABELS = ["conspiracy", "not_conspiracy"]
ARG_QUALITY_DIMENSIONS = [
    "cogency",
    "local_acceptability",
    "local_relevance",
    "local_sufficiency",
    "effectiveness",
    "appropriateness",
    "arrangement",
    "clarity",
    "credibility",
    "emotional_appeal",
    "reasonableness",
    "global_acceptability",
    "global_relevance",
    "global_sufficiency",
]

TASKS = {
    "acl20": (
        "zero_shot_acl20.txt",
        {"labels": ["..."], "confidence": 0, "rationale": "1-2 sentences"},
    ),
    "custom17_high5": (
        "zero_shot_custom17.txt",
        {
            "low_level_labels": ["..."],
            "high_level_categories": ["..."],
            "confidence": 0,
            "rationale": "1-2 sentences",
        },
    ),
    "narrative_claims": (
        "zero_shot_narrative_claims.txt",
        {"claim": "...", "superclaim": "...", "confidence": 0, "rationale": "..."},
    ),
    "conspiracy": (
        "zero_shot_conspiracy.txt",
        {"label": "...", "confidence": 0, "rationale": "..."},
    ),
    "entity_framing": (
        "zero_shot_entity_framing.txt",
        {"label": ["Role1", "Role2"], "confidence": 0, "rationale": "1-2 sentences"},
    ),
    "disinformation_detection": (
        "zero_shot_disinformation_detection.txt",
        {
            "label": "TRUE | PARTLY_TRUE | MOSTLY_FALSE | FALSE | UNPROVEN",
            "confidence": 0,
            "rationale": "1-2 sentences",
        },
    ),
    "political_bias": (
        "zero_shot_political_bias.txt",
        {"label": "left | right | unknown", "confidence": 0, "rationale": "1-2 sentences"},
    ),
    "argumentation_quality": (
        "zero_shot_argumentation_quality.txt",
        {
            d: {"label": 1, "confidence": 0, "rationale": "1-2 sentences"}
            for d in ARG_QUALITY_DIMENSIONS
        },
    ),
}


def label_set_text(scheme: str) -> str:
    return json.dumps(
        ACL20_LABELS if scheme == "acl20" else CUSTOM17_LABELS, ensure_ascii=False, indent=2
    )


def build_user_prompt(post: str, scheme: str) -> str:
    prompt_file, schema_hint = TASKS[scheme]
    template = (PROMPT_DIR / prompt_file).read_text(encoding="utf-8")
    label_text = label_set_text(scheme) if scheme in ["acl20", "custom17_high5"] else ""
    template = template.replace("{label_set}", label_text)
    schema = json.dumps(schema_hint, ensure_ascii=False, indent=2)
    return (
        "Prompt:\n"
        + template
        + "\n\nPost: "
        + str(post)
        + "\n\nAnswer JSON only according to such schema:\n"
        + schema
        + "\n"
    )


def extract_json(text: str) -> dict[str, Any]:
    text = re.sub(r"\s*```$", "", re.sub(r"^```(?:json)?\s*", "", text.strip()))
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise
        obj = json.loads(m.group(0))
    if isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict):
        obj = obj[0]
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object, got {type(obj)}")
    return obj


def validate_basic(obj: dict[str, Any], scheme: str) -> dict[str, Any]:
    obj = dict(obj)
    obj["confidence"] = max(0, min(100, int(float(obj.get("confidence", 0)))))
    obj["rationale"] = str(obj.get("rationale", ""))[:1000]
    if scheme == "acl20":
        x = obj.get("labels", obj.get("label", []))
        obj["labels"] = [x] if isinstance(x, str) else x
    elif scheme == "custom17_high5":
        for k in ["low_level_labels", "high_level_categories"]:
            x = obj.get(k, [])
            obj[k] = [x] if isinstance(x, str) else x
    elif scheme == "narrative_claims":
        for k in ["claim", "superclaim"]:
            obj[k] = str(obj.get(k, "")).strip()
            if not obj[k]:
                raise ValueError(f"Empty {k}")
    elif scheme == "conspiracy":
        if obj.get("label") not in CONSPIRACY_LABELS:
            raise ValueError(f"Invalid conspiracy label: {obj.get('label')}")
    elif scheme == "political_bias":
        label = str(obj.get("label", "")).strip().lower()
        if label not in {"left", "right", "unknown"}:
            raise ValueError(f"Invalid political bias label: {label}")
        obj["label"] = label
    elif scheme == "entity_framing":
        x = obj.get("label", [])
        if x in ("None", ["None"], None):
            obj["label"] = "None"
        else:
            x = [x] if isinstance(x, str) else x
            valid = {a["name"] for a in ENTITY_FRAMING_LABELS}
            if any(v not in valid for v in x):
                raise ValueError(f"Invalid entity framing label(s): {x}")
            obj["label"] = x
    elif scheme == "disinformation_detection":
        if obj.get("label") not in DISINFO_LABELS:
            raise ValueError(f"Invalid disinformation label: {obj.get('label')}")
    elif scheme == "argumentation_quality":
        for d in ARG_QUALITY_DIMENSIONS:
            if d not in obj or not isinstance(obj[d], dict):
                raise ValueError(f"Missing/invalid dimension: {d}")
            v = obj[d]
            label = int(float(v.get("label", 0)))
            if label not in {1, 2, 3}:
                raise ValueError(f"Invalid label for {d}: {label}")
            obj[d] = {
                "label": label,
                "confidence": max(0, min(100, int(float(v.get("confidence", 0))))),
                "rationale": str(v.get("rationale", ""))[:1000],
            }
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scheme", choices=TASKS)
    args = parser.parse_args()
    post = sys.stdin.read().strip()
    if not post:
        parser.error("Provide one post on standard input")
    print(
        json.dumps(
            [
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": build_user_prompt(post, args.scheme)},
            ],
            ensure_ascii=False,
        )
    )
