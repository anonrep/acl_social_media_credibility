# Factuality and discourse on social media

Analysis code and annotation prompts for a bilingual study of social media factuality. The scripts start from saved, aligned annotations. They do not retrieve posts, call model APIs, or train models.

## Quick start

Use Python 3.11 or 3.12. Run commands from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
echo 'An example post.' | python annotation.py conspiracy
```

The tests use synthetic examples. The last command prints the chat messages for one post. See `annotation.TASKS` for the eight task keys and `prompts/` for the templates, narrative evaluation instructions and temporal classification criteria.

## Analysis guide

Put the required input files in `data/`. Each command is independent. Output tables and selected figures are written to `results/`. Set `STUDY_DATA` or `STUDY_RESULTS` to change those directories. For the bootstrap runs, setting `OPENBLAS_NUM_THREADS=1` can reduce overhead.

| Command | Input | Analysis |
| --- | --- | --- |
| `python baselines.py` | baselines.csv | Binary comparison of retrieval, retrieval-augmented and direct verdicts on common posts |
| `python budget.py` | evaluation_detailed.csv, narrative_llm_judge_detailed.csv | Language-specific scores, tier gaps and expected task coverage using paired post resampling |
| `python cutoff.py` | gold.csv, predictions.csv | Emerging and established claim accuracy, cutoff regressions, and unproven rates |
| `python errors.py` | gold.csv, predictions.csv | Error distributions for posts missed by every model or resolved only by frontier models; optional platform accuracy |
| `python gold.py` | gold.csv, predictions.csv | Human and model associations on matched posts, feature counts, and post-clustered interaction tests |
| `python human_comparison.py` | gold.csv, predictions.csv | Paired differences in associations holding the human discourse indicators fixed |
| `python screening.py` | gold.csv, predictions.csv | Cross-validated discourse screening versus random review and calibrated factuality screening |
| `python selection.py` | gold_candidate_values.csv | Indicator selection sensitivity, grouped bootstrap and within-language permutation tests |
| `python corpus.py` | corpus.csv | Weighted prevalence, agreement, same- and cross-model associations, alternative verdict definitions and platform heterogeneity |

The original post texts, human labels and model outputs are not bundled. Reproducing the numerical results requires the corresponding study inputs. This is an analysis release, not a collection or inference pipeline. The binary comparison takes aligned verdicts as input; it does not rebuild the fact-check index or fit the separate linked-source classifier.

## Data contract

Use UTF-8 CSV with a header. Use a unique string `row_id` per post across languages and the same ID across files. Keep a consistent row order for seeded resampling. Use `en` and `de` for language and the saved model keys in [models.py](models.py) for `model`. These keys are analysis identifiers, not API endpoints or exact checkpoint names. The frontier Llama label identifies the base model family. Tier and price values describe the experiment, not current prices.

Five-way labels: `TRUE`, `PARTLY_TRUE`, `UNPROVEN`, `MOSTLY_FALSE`, `FALSE`. The falsehood outcome for discourse analyses combines the last two. The binary retrieval comparison asks a different question: true versus everything else.

**Seven indicator columns**, in analysis order:

```text
Conspiracy,Political bias,Propaganda intent,Antagonistic framing,Narrative presence,Low argument quality,Manipulation
```

Use 0 for absent and 1 for present. See `screening.flag` for the model annotation mapping, including empty label sets and the mean of cogency, effectiveness and reasonableness. Missing observations are not negative labels.

- **gold.csv**: one row per eligible gold post, with `row_id,language,gold,status` plus the seven human indicators. Use `established`, `emerging` or `unclear` for status. Unclear timing is excluded from the two-group temporal contrast. Optional `platform` enables platform accuracy.
- **predictions.csv**: one row per gold post and model, with `row_id,model,prediction` plus the seven model indicators. Supply complete factuality predictions. A missing discourse indicator can be blank: matched associations use available pairs for each feature, and a model's screening analysis uses complete feature vectors.
- **baselines.csv**: `row_id,gold,majority_verdict,summary_verdict` and one column per direct model. No other columns. Retrieval columns accept a verdict or semicolon-separated counts such as `TRUE:3;FALSE:2`. Ties take the first maximum. Retrieval `MOSTLY_TRUE` maps to true and `UNSUBSTANTIATED` to not true. Unrecognized or missing verdicts remove that row from all comparisons.
- **evaluation_detailed.csv**: `row_id,language,model,task,dimension,gold,prediction`. See `budget.TASKS`. Encode multi-label fields as lists of strings, use the `fine` dimension for intent and one row per scored dimension for argument quality. **narrative_llm_judge_detailed.csv**: `row_id,language,model,lenient_score` with numerical judge scores (yes = 1, unsure = 0.5, no = 0).
- **gold_candidate_values.csv**: `row_id,language,gold` plus one binary column per candidate in `selection.KEYS`. Run `python -c "from selection import KEYS; print(','.join(KEYS))"` for the header. See `selection.vector` for the alternative definitions.
- **corpus.csv**: one row per post for each of the three keys in `common.SCALE`. Supply `row_id,model,prediction,language,platform_family,month,weight_to_dense_non_tiktok,stratum_population_n,is_replacement` and the seven complete indicators. Repeat the same sampling metadata for each model. Platform values are X, YouTube, Reddit, Threads and Bluesky. Use the sampling stratum's population and inverse inclusion weight, and 0/1 for replacement status.

## Interpretation

The screening procedure searches 500 subset/threshold rules within training folds. The factuality comparator ranks verdict categories by smoothed training-fold risk and reviews the same number of held-out posts, averaging across ties. Random review has expected recall equal to the review fraction. For a quick execution check only, use `python screening.py --part human --bootstrap 20 --repeats 2`. Use the defaults for inference.

The selection analysis contrasts fixed indicators, selection on the entire sample and selection within training folds. The whole-sample selection is a diagnostic, not an out-of-sample estimate. The larger corpus has model labels only; its associations describe labeling patterns, not independently verified accuracy.
