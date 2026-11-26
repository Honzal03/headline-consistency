# headline-consistency

Estimates how well a news headline matches the text of its article. For a pair
(headline, article) the system returns a consistency score and one of three categories:
**matches**, **exaggerates or withholds**, **does not match**.

Clickbait is related but not the same thing: a clickbait headline can agree with the article
and only withhold a fact, and a calm headline can still mislead. Truthfulness of the news is
**not** judged, only whether the headline follows from the text.

> Status: prefinal. Repository link, results and the failure journal are in the PDF package
> handed in for peer review (state tagged `prefinal`).

## Results

<!-- Fill in after scripts/03_run_comparison.py. Copy the table from reports/tables/metrics.csv. -->

| Approach | Macro-F1 (95 % CI) | QWK (95 % CI) | PR-AUC "mismatch" (95 % CI) |
| --- | --- | --- | --- |
| headline_only (control) | | | |
| overlap_baseline | | | |
| feature_model | | | |

Analysed failure cases: [reports/failure_cases.md](reports/failure_cases.md).

## Repository layout

| Path | What is there |
| --- | --- |
| `consistency/` | the code (data, features, models, evaluation, predict) |
| `scripts/` | one script per step, run in numeric order |
| `config.yaml` | all settings, including the random seed |
| `data/` | see [data/README.md](data/README.md); only `data/sample/` is committed |
| `reports/` | metric tables, figures and the analysed failure cases |
| `docs/` | task definition and annotation guidelines |
| `submission/` | sources of the prefinal package (report, failure journal, contributions) |
| `tests/` | unit tests on tiny synthetic data |

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows;  macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"           # add ,nlp for NLI / embedding features
pytest
```

Run the steps in order (details in each script's docstring):

```bash
python scripts/01_make_annotation_sheets.py --instances data/raw/instances.jsonl --truth data/raw/truth.jsonl --annotators 12
python scripts/02_merge_annotations.py
python scripts/03_run_comparison.py
python scripts/04_export_errors.py
python scripts/05_build_submission.py
```

## Data

Webis Clickbait Corpus 2017 (Potthast et al., COLING 2018, CC BY 4.0), training part from
https://zenodo.org/record/5530410. Raw and annotation data are not committed; see
`data/README.md`.

## Prefinal state

```bash
git tag prefinal
git push origin prefinal
```

## Limits and risks

<!-- Short list, filled in for the report: subjectivity of labels, size of the annotated set,
     Webis is US media from 2016-2017, only the start of the article is used, truthfulness is
     out of scope. -->

## Team

See `submission/contributions.md`.
