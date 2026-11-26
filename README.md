# Headline–article consistency

Does a news headline match the text of its article? We score the consistency of a headline with its article and
classify it as 1 = matches, 2 = exaggerates or withholds, 3 = does not match. Whether the headline is clickbait is only a
side variable. Because our hand-labelled data have only 3 pairs of category 3, the main task here is **binary:
mismatch = category 2 or 3**.

State handed in for peer review: git tag `prefinal`. Report, failure journal and contributions are in `submission/`.

## Result in one paragraph

On 387 hand-labelled pairs (51 mismatches, 13.2 %) none of our models reliably detects mismatches. The best PR-AUC is
0.24 with random cross-validation and at most 0.20 with unseen outlets, against 0.13 for always guessing "mismatch". Reading the
article adds nothing we can detect compared with a headline-only control, and the same holds within single outlets.
We report this as "no detectable signal with 51 positive pairs", not as "no signal". An earlier version reached 0.35;
it was inflated by a scraping error (video pages), see `submission/failure-journal.md`, entry 11.

| Model | PR-AUC, random folds | PR-AUC, unseen outlet | ROC-AUC within outlets |
| --- | --- | --- | --- |
| Always "mismatch" | 0.13 | 0.13 | 0.50 |
| Headline only, logistic regression | 0.19 [0.13, 0.27] | 0.14 [0.10, 0.20] | 0.48 [0.32, 0.59] |
| Headline only, random forest (fair control) | 0.20 [0.13, 0.30] | 0.20 [0.13, 0.31] | 0.59 [0.42, 0.69] |
| Word overlap (TF-IDF cosine) | 0.10 [0.08, 0.14] | 0.11 [0.08, 0.16] | 0.45 [0.33, 0.62] |
| Coverage features, logistic regression | 0.24 [0.16, 0.35] | 0.18 [0.11, 0.27] | 0.59 [0.45, 0.72] |
| Coverage + style, logistic regression | 0.19 [0.13, 0.28] | 0.15 [0.10, 0.23] | 0.53 [0.40, 0.66] |
| Coverage + style, random forest | 0.21 [0.15, 0.30] | 0.16 [0.11, 0.23] | 0.60 [0.46, 0.71] |
| NLI only (frozen DeBERTa-v3) | 0.15 [0.11, 0.22] | 0.13 [0.09, 0.19] | 0.50 [0.38, 0.63] |
| Sentence embeddings only (MiniLM) | 0.13 [0.09, 0.17] | 0.13 [0.09, 0.17] | 0.54 [0.41, 0.69] |
| NLI + embeddings + coverage, logistic regression | 0.24 [0.16, 0.36] | 0.16 [0.10, 0.24] | 0.56 [0.46, 0.69] |
| NLI + embeddings + coverage, random forest | 0.22 [0.14, 0.32] | 0.13 [0.10, 0.19] | 0.56 [0.40, 0.71] |

95 % bootstrap intervals in brackets. "Random folds": repeated stratified 5-fold cross-validation. "Unseen outlet": leave-outlet-out
validation (17 outlets). "Within outlets": ROC-AUC only between headlines of the same outlet, with unseen outlets.
Full tables: `reports/tables/`. Precision-recall curves: `reports/figures/`.

## Where to find what

| Path | Content |
| --- | --- |
| `submission/` | report, failure journal and contributions (Markdown sources and PDFs) |
| `reports/failure_cases.md` | analysed failure cases with explanations |
| `reports/tables/` | model comparison (random folds and unseen outlets), paired differences, annotation agreement, outlet breakdown |
| `reports/figures/` | precision-recall curves |
| `data/sample/sample_pairs.csv` | 30 labelled pairs (10 mismatches), article cut to 300 characters, with a model score |
| `scripts/00_scrape_articles.py`, `feeds.yaml` | scraper (RSS feeds and Guardian API), respects `robots.txt` |
| `scripts/01_make_annotation_sheets.py`, `02_merge_annotations.py` | annotation sheets and merge with agreement measures |
| `scripts/03b_extract_nlp_features.py`, `03_run_comparison.py` | frozen NLI and embedding features; model comparison with both validations |
| `scripts/04_export_errors.py`, `06_make_sample.py`, `05_build_submission.py` | error analysis, public sample, PDF build |
| `consistency/` | features, models, evaluation (bootstrap, within-outlet AUC), NLI helpers; `tests/` unit tests |

## Data

About 2,000 articles from 17 English-language outlets (BBC, NPR, Al Jazeera, Independent, NBC, Daily Mail, NY Post,
Mirror, Metro, Fox News, Mashable, Business Insider, The Verge, Wired, CNN, BuzzFeed, Guardian) collected in November 2026.
400 pairs were sampled (half random, half targeted by clickbait patterns and low word overlap, balanced by outlet) and labelled by
four annotators who saw the headline and the first 1,500 characters of the article, without the outlet. 40 pairs were labelled
twice; agreement is poor (Cohen's kappa -0.06, `reports/tables/annotation_agreement.csv`). Eight pairs were removed because the "article" was a
list of video titles. **Raw articles and the annotation sheets are not published** (terms of service, personal content);
`data/sample/` has a small sample instead.

## Reproduce

```
pip install -r requirements.txt            # plus: pip install torch transformers sentence-transformers  (NLI, embeddings)
python scripts/00_scrape_articles.py       # needs data/raw; Guardian: set GUARDIAN_API_KEY
python scripts/01_make_annotation_sheets.py --annotators 4 --n 100
python scripts/02_merge_annotations.py
python scripts/03b_extract_nlp_features.py
python scripts/03_run_comparison.py && python scripts/03_run_comparison.py --cv group
python scripts/04_export_errors.py
python scripts/06_make_sample.py
python -m pytest tests
```

The scrape is a snapshot of one month; running it again gives different articles and our labels do not transfer.

## Limits

Few positive pairs (51), one annotator per pair for most pairs, poor agreement on the double-labelled ones, tabloid-heavy
sample, only English, only the first 1,500 characters of each article. The score measures consistency, not truth, and must not be
used to label publishers or journalists. Details in section 3 of the report.
