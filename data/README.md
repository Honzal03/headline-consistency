# Data policy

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
