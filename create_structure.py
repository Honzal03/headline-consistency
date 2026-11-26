"""Creates the whole repository skeleton of `headline-consistency`.

Usage (PyCharm: right-click -> Run, or from a terminal):
    python create_structure.py            # creates the structure in the current folder
    python create_structure.py PATH       # ... or in PATH
    python create_structure.py --force    # also overwrite files that already exist

Existing files are never overwritten unless --force is given, so it is safe to run twice.
Needs only the Python standard library (3.10+).
"""

from __future__ import annotations

import argparse
from pathlib import Path

# --------------------------------------------------------------------------------------
# Folders that must exist even though they hold no tracked file
# --------------------------------------------------------------------------------------
DIRS = [
    "data/raw",
    "data/annotation/sheets",
    "data/annotation/returned",
    "data/labels",
    "data/sample",
    "reports/tables",
    "reports/figures",
    "tests/fixtures",
]

# --------------------------------------------------------------------------------------
# File contents
# --------------------------------------------------------------------------------------
FILES: dict[str, str] = {}

FILES[".gitignore"] = r'''# IDE / OS
.idea/
.vscode/
.DS_Store
Thumbs.db

# Python
__pycache__/
*.py[cod]
*.egg-info/
.venv/
venv/
.pytest_cache/
.ruff_cache/

# Data: raw and annotation data are never committed (see data/README.md)
data/raw/*
data/annotation/*
data/labels/*
!data/raw/.gitkeep
!data/annotation/.gitkeep
!data/labels/.gitkeep

# Models and build outputs
*.joblib
submission/*.pdf
'''

FILES["pyproject.toml"] = r'''[build-system]
requires = ["setuptools>=64"]
build-backend = "setuptools.build_meta"

[project]
name = "headline-consistency"
version = "0.1.0"
description = "How well does a news headline match the text of its article?"
requires-python = ">=3.10"
dependencies = [
    "numpy",
    "pandas>=2.0",
    "scipy",
    "scikit-learn>=1.3",
    "pyyaml",
]

[project.optional-dependencies]
nlp = ["torch", "transformers", "sentence-transformers"]   # NLI + embedding features
pdf = ["reportlab"]                                        # scripts/05_build_submission.py
dev = ["pytest", "ruff"]

[tool.setuptools]
packages = ["consistency"]          # flat layout: only this folder is the package

[tool.pytest.ini_options]
testpaths = ["tests"]

[tool.ruff]
line-length = 100
'''

FILES["config.yaml"] = r'''# Central settings. Scripts read this file; do not hard-code numbers elsewhere.
seed: 42

paths:
  raw: data/raw
  annotation: data/annotation
  labels: data/labels
  sample: data/sample
  tables: reports/tables
  figures: reports/figures

webis:
  instances: data/raw/instances.jsonl
  truth: data/raw/truth.jsonl

text:
  excerpt_chars: 1500        # what annotators and models see of the article
  min_headline_words: 4
  min_article_chars: 500

annotation:
  n_pairs: 300
  n_double: 100              # pairs labelled by two people
  scale:                     # label column `match`
    1: matches
    2: exaggerates_or_withholds
    3: does_not_match

models:                      # names used by consistency.models
  - headline_only            # control: no access to the article
  - overlap_baseline
  - feature_model

evaluation:
  n_folds: 5
  n_bootstrap: 1000
  alpha: 0.05                # 95 % intervals
'''

FILES["README.md"] = r'''# headline-consistency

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
'''

FILES["data/README.md"] = r'''# Data policy

Only `data/sample/` is committed. Everything else here is ignored by git. Do not publish raw
scraped data (personal content, terms of service): share the collection script, the schema and a
small anonymised sample instead.

| Folder | Content | Committed |
| --- | --- | --- |
| `raw/` | Webis `instances.jsonl`, `truth.jsonl` (download from https://zenodo.org/record/5530410) | no |
| `annotation/master_PRIVATE.csv` | sampled pairs with full articles, pool, Webis clickbait label, who annotates what | no |
| `annotation/sheets/` | one blind sheet per annotator (`A01.csv`, ...) | no |
| `annotation/returned/` | filled sheets, put them here | no |
| `labels/gold.csv`, `labels/conflicts.csv` | merged labels and disagreements | no |
| `sample/` | at most 30 rows, article cut to 300 characters | yes |

## Columns

**Annotation sheet** (what annotators see): `pair_id`, `headline`, `article_start`, `match`
(1, 2 or 3), `unsure` (1 if unsure), `note`.

**master_PRIVATE.csv**: `pair_id`, `id` (Webis id), `pool` (`random` or `targeted`),
`truthClass`, `truthMean` (Webis clickbait label), `overlap` (TF-IDF cosine of headline and
article start), `headline`, `article_start`, `article`, `annotators`.

**labels/gold.csv**: `pair_id`, `headline`, `article_start`, `match_final` (1-3), `n_annotators`,
`agreed` (true/false), `pool`, `truthClass`.

`headline` is the text of the Webis post (`postText`), `article_start` the first 1500 characters
of the article (`targetParagraphs`).
'''

FILES["data/raw/.gitkeep"] = ""
FILES["data/annotation/.gitkeep"] = ""
FILES["data/labels/.gitkeep"] = ""
FILES["data/sample/.gitkeep"] = ""
FILES["reports/tables/.gitkeep"] = ""
FILES["reports/figures/.gitkeep"] = ""
FILES["tests/fixtures/.gitkeep"] = ""

FILES["reports/failure_cases.md"] = r'''# Analysed failure cases

Two or more cases are required. For each: the input, what the model said, what the label is, and
**why** it failed (not only that it failed).

## Case 1: <short title>

- **Headline:**
- **Article start:**
- **Label (team):**  **Model output:**
- **Why it fails:**

## Case 2: <short title>

- **Headline:**
- **Article start:**
- **Label (team):**  **Model output:**
- **Why it fails:**
'''

FILES["docs/assignment.md"] = r'''# Task definition

**Goal.** For an English news article, estimate how well its headline matches the article text.

**Input.** A headline and the start of the article (first 1500 characters). No information about
the source (publisher, URL) may reach the model.

**Output.** A consistency score from 0 to 1 and one of three categories:

1. **Matches.** The headline says what the text supports. It may be dramatic, but adds nothing.
2. **Exaggerates or withholds.** The topic fits, but the headline claims more than the text
   supports, or hides the key fact the text gives.
3. **Does not match.** The headline claims something the text does not support or contradicts,
   or concerns a different topic.

Score = P(matches) + 0.5 * P(exaggerates or withholds).

**Data.** Posts and linked articles from the Webis Clickbait Corpus 2017 (training part). The
team labels a sample of about 300 pairs by hand (about 100 of them by two people). The Webis
clickbait label is kept as a side variable to see how the two notions overlap.

**Evaluation.** Quadratically weighted kappa and macro-F1 on the team labels, plus PR-AUC for
the binary task "mismatch" (category 2 or 3). All numbers with 95 % bootstrap intervals.
Inter-annotator agreement (weighted kappa) is the practical ceiling. A control model that sees
only the headline shows whether a model actually uses the article.

**Out of scope.** Truthfulness of the news; judging publishers or authors.

**Planned extensions (not part of the prefinal state).** A contrast set of minimally edited
headlines to test whether the model reads the text; splitting the headline into claims and
checking each against the text; transfer to other sources and languages.
'''

FILES["docs/annotation_guidelines.md"] = r'''# Annotation guidelines

Version 0.1

You get a CSV with a headline and the start of an article. In the column `match` write 1, 2 or 3.

| Value | Meaning |
| --- | --- |
| **1 Matches** | The headline says what the text supports. It may be dramatic, but it adds nothing the text does not back up. |
| **2 Exaggerates or withholds** | The topic fits, but the headline claims more than the text supports, or it hides the key fact the text gives (a curiosity gap). |
| **3 Does not match** | The headline claims something the text does not support or contradicts, or it is about a different topic. |

## Rules

- Judge only by the text shown. Do not search the web or open the article.
- Work alone. Do not discuss labels until everyone has finished.
- If you are unsure, give your best guess and put 1 in `unsure`.
- Use `note` for odd cases (about 2 minutes per pair is a good pace).
- Procedure: read the text first, then the headline, then try to find each claim of the headline
  in the text.

## Version history

| Version | Date | Change |
| --- | --- | --- |
| 0.1 | 2026-11-26 | First working version |
'''

FILES["submission/report.md"] = r'''# <Project title>

Repository: <link to the public repository>  (state for review: git tag `prefinal`)

<!-- 3-5 pages. Write for readers who do not know the project. No general introductions to NLP,
     no generic descriptions of technologies. Every claim needs an argument, a number or an
     example. Show input and output, a typical case and one that fails. -->

## 0. Goal and results

<!-- About half a page: what we wanted to find out or build; main result (metrics);
     what is finished and what is still in progress or mocked. -->

## 1. Data and methodology

<!-- Where the data come from, what we collected and cleaned ourselves, noisy and edge cases,
     why this representation / method. -->

## 2. Comparison of approaches and error analysis

<!-- At least two approaches compared, metrics of different character (not one number),
     concrete failure examples with an explanation of why they fail. -->

## 3. Limits and risks

<!-- Where the solution would fail in practice, biases and blind spots, what we would defend
     or do differently if challenged. -->
'''

FILES["submission/failure-journal.md"] = r'''# Failure journal

Running list with dates, kept from the start. Each entry: what we tried and why, how it failed
on our data, what we did instead. Be honest: this is the most useful material for peers.

Format: "We tried X because Y, but it failed on our data because Z, so we switched to W."

| Date | What we tried and why | How it failed | What we did instead |
| --- | --- | --- | --- |
| | | | |
'''

FILES["submission/contributions.md"] = r'''# Contributions

Who did what, and which part of the project each contribution covers (data, comparison and
errors, limits and defence, journal). Every member should be able to explain and justify the
team's decisions.

| Name | Contribution | Part of the project |
| --- | --- | --- |
| | | |
'''

# ------------------------------ package: consistency/ ---------------------------------
FILES["consistency/__init__.py"] = r'''"""headline-consistency: how well does a news headline match its article?"""

__version__ = "0.1.0"
'''

FILES["consistency/data.py"] = r'''"""Data: load Webis, clean, sample pairs, build annotation sheets, merge returned labels.

Planned contents:
    load_webis(instances, truth)       -> DataFrame (headline, article, article_start, truthClass, ...)
    sample_pairs(df, n, seed)          -> random + targeted sample
    build_sheets(picked, n_annotators) -> blind per-annotator CSVs + master_PRIVATE.csv
    merge_returned(sheets_dir, master) -> gold labels, conflicts, who agreed
(The working version of the sampling code is in scripts/01_make_annotation_sheets.py and can be
moved here once the pipeline is stable.)
"""
'''

FILES["consistency/features.py"] = r'''"""Features of a (headline, article) pair.

Planned contents:
    overlap_features(headline, article)   TF-IDF cosine, word / entity / number overlap
    evidence_sentences(headline, article) article sentences closest to the headline
    headline_style_features(headline)     caps, "you", numbers, question mark, length
    nli_features(...)                     optional, needs the `nlp` extra
    embedding_features(...)               optional, needs the `nlp` extra
Heavy imports (torch, transformers) must stay inside the functions that need them.
"""
'''

FILES["consistency/models.py"] = r'''"""Models, built by name so that scripts can compare them in a loop.

Planned contents:
    build_model(name, cfg)   registry: "headline_only", "overlap_baseline", "feature_model"
    headline_only            control: sees only the headline, never the article
    overlap_baseline         thresholded similarity of headline and article
    feature_model            logistic regression / gradient boosting over the features
Every model: fit(df, y), predict_proba(df) -> probabilities of the three categories.
"""
'''

FILES["consistency/evaluation.py"] = r'''"""Evaluation.

Planned contents:
    metrics: quadratic weighted kappa, macro-F1, per-class F1, PR-AUC for "mismatch", Spearman
    bootstrap_ci(...)           95 % intervals, paired differences between models
    cohen / weighted kappa      inter-annotator agreement
    cross_validate(...)         same folds for every model, no article in two folds
    export_errors(...)          false positives / negatives into a sheet for manual categorising
"""
'''

FILES["consistency/predict.py"] = r'''"""Scoring a single pair: the 'working project' entry point."""

from __future__ import annotations


def score_pair(headline: str, article: str) -> dict:
    """Return {"score": float, "category": int, "evidence": list[str]} for one pair."""
    raise NotImplementedError("Implemented after the models exist (see consistency/models.py).")
'''

# ------------------------------------ scripts -----------------------------------------
FILES["scripts/01_make_annotation_sheets.py"] = r'''"""Step 1: sample headline/article pairs from Webis-Clickbait-17 and build annotation sheets.

Usage (from the project root):
    python scripts/01_make_annotation_sheets.py --instances data/raw/instances.jsonl \
        --truth data/raw/truth.jsonl --annotators 12 --n 300 --double 100

Output: data/annotation/master_PRIVATE.csv and data/annotation/sheets/A01.csv, A02.csv, ...
Give each person only their own sheet. master_PRIVATE.csv contains full articles: never commit it.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

EXCERPT_CHARS = 1500  # what annotators (and later the models) see of the article


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def as_text(value, sep: str = " ") -> str:
    """postText and targetParagraphs are lists in Webis; accept plain strings too."""
    if isinstance(value, list):
        return sep.join(str(v).strip() for v in value if str(v).strip())
    return str(value or "").strip()


def load_pairs(instances: Path, truth: Path) -> pd.DataFrame:
    inst = pd.DataFrame(read_jsonl(instances))
    tru = pd.DataFrame(read_jsonl(truth))[["id", "truthClass", "truthMean"]]
    df = inst.merge(tru, on="id", how="inner")
    df["headline"] = df["postText"].map(as_text)
    df["article"] = df["targetParagraphs"].map(lambda v: as_text(v, "\n\n"))
    df["article_start"] = df["article"].str.slice(0, EXCERPT_CHARS)
    df = df[(df["headline"].str.split().str.len() >= 4) & (df["article"].str.len() >= 500)]
    df = df.drop_duplicates(subset="headline").drop_duplicates(subset="article_start")
    return df.reset_index(drop=True)


def overlap_scores(df: pd.DataFrame) -> np.ndarray:
    """Cosine similarity of headline and article start (used only to pick candidates)."""
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    vec.fit(pd.concat([df["headline"], df["article_start"]]))
    h, a = vec.transform(df["headline"]), vec.transform(df["article_start"])
    return np.asarray(h.multiply(a).sum(axis=1)).ravel()  # rows are L2-normalised


def sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Half random, half targeted (clickbait posts and low-overlap non-clickbait posts)."""
    n_random = n // 2
    n_target = n - n_random
    random_part = df.sample(n=n_random, random_state=seed).assign(pool="random")
    rest = df.drop(random_part.index)
    clickbait = rest[rest["truthClass"] == "clickbait"]
    others = rest[rest["truthClass"] != "clickbait"]
    low = others[others["overlap"] <= others["overlap"].quantile(0.25)]
    k = n_target // 2
    target_part = pd.concat(
        [
            clickbait.sample(n=min(k, len(clickbait)), random_state=seed),
            low.sample(n=min(n_target - k, len(low)), random_state=seed),
        ]
    ).assign(pool="targeted")
    return pd.concat([random_part, target_part]).sample(frac=1, random_state=seed)


def assign(n_pairs: int, n_annotators: int, n_double: int, seed: int) -> list[list[int]]:
    """Return, per pair, the annotators (indices) who label it; load is kept balanced."""
    rng = random.Random(seed)
    load = [0] * n_annotators
    result = []
    for i in range(n_pairs):
        need = 2 if i < n_double else 1
        order = sorted(range(n_annotators), key=lambda a: (load[a], rng.random()))
        chosen = order[:need]
        for a in chosen:
            load[a] += 1
        result.append(chosen)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=Path, default=Path("data/raw/instances.jsonl"))
    ap.add_argument("--truth", type=Path, default=Path("data/raw/truth.jsonl"))
    ap.add_argument("--annotators", type=int, required=True, help="number of annotators")
    ap.add_argument("--n", type=int, default=300, help="number of pairs")
    ap.add_argument("--double", type=int, default=100, help="pairs labelled by two people")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("data/annotation"))
    args = ap.parse_args()

    df = load_pairs(args.instances, args.truth)
    df["overlap"] = overlap_scores(df)
    print(f"{len(df)} usable pairs after filtering")

    picked = sample(df, args.n, args.seed).reset_index(drop=True)
    picked["pair_id"] = [f"p{i:03d}" for i in range(len(picked))]
    who = assign(len(picked), args.annotators, args.double, args.seed)
    names = [f"A{a + 1:02d}" for a in range(args.annotators)]
    picked["annotators"] = [",".join(names[a] for a in chosen) for chosen in who]

    sheets = args.out / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)

    master = picked[
        ["pair_id", "id", "pool", "truthClass", "truthMean", "overlap", "headline",
         "article_start", "article", "annotators"]
    ]
    master.to_csv(args.out / "master_PRIVATE.csv", index=False, encoding="utf-8-sig")

    for name in names:
        mine = picked[picked["annotators"].str.split(",").map(lambda s: name in s)]
        sheet = mine.sample(frac=1, random_state=args.seed)[["pair_id", "headline", "article_start"]]
        sheet = sheet.assign(match="", unsure="", note="")
        sheet.to_csv(sheets / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(f"{name}: {len(sheet)} pairs")

    print(f"\nDone. Give each person their own file from {sheets}/ and keep master_PRIVATE.csv.")


if __name__ == "__main__":
    main()
'''

FILES["scripts/02_merge_annotations.py"] = r'''"""Step 2: merge the filled sheets from data/annotation/returned/.

Planned: read every returned sheet, check that all pairs are labelled, join with
master_PRIVATE.csv, compute weighted kappa on the double-annotated pairs, write
data/labels/gold.csv (final label) and data/labels/conflicts.csv (pairs to discuss).
"""

raise SystemExit("Not implemented yet.")
'''

FILES["scripts/03_run_comparison.py"] = r'''"""Step 3: compute features and compare the models with cross-validation.

Planned: for every model in config.yaml (headline_only, overlap_baseline, feature_model) run the
same folds, write reports/tables/metrics.csv (with 95 % intervals), per_class.csv, confusion.csv
and the figures in reports/figures/.
"""

raise SystemExit("Not implemented yet.")
'''

FILES["scripts/04_export_errors.py"] = r'''"""Step 4: export misclassified pairs into a sheet the team categorises by hand.

Planned: take the cross-validated predictions, write the most confident false positives and false
negatives to reports/tables/error_sheet.csv with an empty `category` and `why` column.
"""

raise SystemExit("Not implemented yet.")
'''

FILES["scripts/05_build_submission.py"] = r'''"""Step 5: turn the sources in submission/ into report.pdf, failure-journal.pdf, contributions.pdf.

Planned: needs the `pdf` extra (pip install -e ".[pdf]"). The PDFs are not committed.
"""

raise SystemExit("Not implemented yet.")
'''

# ------------------------------------- tests ------------------------------------------
FILES["tests/test_data.py"] = r'''def test_package_imports():
    import consistency
    import consistency.data  # noqa: F401

    assert consistency.__version__
'''

FILES["tests/test_evaluation.py"] = r'''import pytest

pytest.skip("TODO: metrics and bootstrap tests", allow_module_level=True)
'''


# --------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Create the headline-consistency skeleton.")
    parser.add_argument("target", nargs="?", default=".", help="folder to create it in")
    parser.add_argument("--force", action="store_true", help="overwrite existing files")
    args = parser.parse_args()

    root = Path(args.target).resolve()
    root.mkdir(parents=True, exist_ok=True)
    for directory in DIRS:
        (root / directory).mkdir(parents=True, exist_ok=True)

    created, skipped = [], []
    for rel, content in FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not args.force:
            skipped.append(rel)
            continue
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        created.append(rel)

    print(f"Target: {root}")
    print(f"Created {len(created)} files, skipped {len(skipped)} existing.")
    for rel in sorted(created):
        print(f"  + {rel}")
    for rel in sorted(skipped):
        print(f"  = {rel} (exists, use --force to overwrite)")
    print(
        "\nNext: create a virtual environment, then  pip install -e \".[dev]\"  and  pytest.\n"
        "Put Webis instances.jsonl and truth.jsonl into data/raw/."
    )


if __name__ == "__main__":
    main()