# Failure journal

Running list, newest at the bottom. Format: what we tried and why, how it failed on our data, what we did instead.

**1. Scraping news sites (2026-11-18)**
We collected articles from the RSS feeds of 37 news sites and downloaded each article page. About half of the
sources failed: The Guardian answered 403 to every RSS request, Sky News answered 403 for every article, The Sun forbids
scraping in its robots.txt (our script respects it), USA Today returned 402, Newsweek and BuzzFeed returned 406,
Daily Beast gave an SSL error, HuffPost returned an empty feed, and the CNN feed was stale (items from 2023).
We dropped those feeds and kept the rest. For The Guardian we switched to its official API with a free developer
key, which returns the headline and the full text, and this gave 1,135 articles in one run (1,959 in total after the
first full run).

**2. Video pages (2026-11-18)**
Items from BBC, Al Jazeera, CNN and NY Post that are videos have no article text (24 to about 500 characters, or
nothing extracted). We drop every page with less than 500 characters of text. This removes headlines of the type
"Watch: ..." from our data, which is a bias we have to mention in the limits.

**3. Sampling pairs for annotation (2026-11-18)**
We first balanced the sample by feed. The Guardian is split into 12 section feeds, so it would have made up about a
third of the sample, and it is mostly serious reporting (label "matches"). We changed the sampler to balance by outlet
(site), not by feed, and added a targeted half of the sample (click-bait headline patterns, low word overlap).

**4. Using a language model to label the pairs (2026-11-20)**
Because annotation by the team was slow, we considered letting an LLM produce the labels. We rejected it: the labels
are the ground truth that all models are evaluated against, and an LLM labelling the data would make the evaluation
circular. The team annotated by hand instead (4 annotators; [140 pairs per person, time spent around 1,5 hours each]).

**5. Three-class labels are too imbalanced and the annotators disagree (2026-11-20)**
We annotated 400 pairs with three classes (1 matches, 2 exaggerates or withholds, 3 does not match). After merging,
395 pairs have a final label: 337 x class 1, 48 x class 2, only 10 x class 3. On 40 pairs labelled by two people the
raw agreement is 87.5 %, but Cohen's kappa is -0.06: all five disagreements are "1 vs 2", and in no pair did both
annotators give a 2 or a 3. One annotator used class 2 for 14 % of pairs, another for 5 %. With 10 examples of class 3 no
metric on three classes is reliable, so we made the main task binary (1 = matches, 2 or 3 = does not match; 58 positive
pairs, 14.7 %) and kept the three classes only as an exploratory check of the score ordering.

**6. Word-overlap and style features barely beat chance (2026-11-21)**
We expected that headlines that do not match the article share fewer words with it. We tried a one-number overlap baseline (TF-IDF cosine), 15 coverage features (words, names, numbers, quotes) and headline-only style features, with repeated 5-fold cross-validation. First numbers, before the data fix in entry 11 (PR-AUC, always guessing "mismatch": 0.15): overlap baseline 0.14, headline only 0.19, coverage features 0.24, coverage + style with logistic regression 0.19, random forest 0.35 (95 % CI 0.25-0.50, ROC-AUC 0.72). The overlap baseline had ROC-AUC 0.47, below chance. After the fix the picture is weaker: overlap 0.10, headline only 0.19, coverage 0.24, coverage + style 0.19 (logistic regression) and 0.21 (random forest), against 0.13 for guessing, and overlap has ROC-AUC 0.39. The mismatches we labelled are mostly subtle (same words, different claim, or exaggeration), so lexical overlap cannot see them. We moved to models that read the meaning (natural language inference and sentence embeddings).

**7. NLI sanity check gives an odd result for class 3 (2026-11-21)**
The mean probability that the best-supporting article sentence entails the headline is 0.33 for label 1, 0.15 for label 2 and 0.62 for label 3 (n = 337 / 48 / 10, before the exclusion in entry 11). Class 3 should be the lowest. When we read the pairs with label 3 the explanation was not subtle: at least six of the ten were NBC video pages whose extracted "article" was only a list of other video titles with durations (see entry 11). Annotators who saw such a text understandably marked it as not matching. So the odd NLI result was a data error, not a property of class 3.

**8. Semantic models (NLI and sentence embeddings) do not beat word features (2026-11-21)**
We expected a pretrained NLI model, which reads whether the text supports the headline, to find the subtle mismatches that word overlap misses. On the cleaned data (after entry 10) NLI alone reached PR-AUC 0.15 and embeddings 0.13 with random folds, the base rate being 0.13. Adding them to the coverage features changed nothing (0.24 versus 0.24, difference +0.01, interval -0.05 to +0.08). We kept both as frozen feature extractors because we have only 51 positive pairs, which is too few to fine-tune.

**9. A large gap between random and leave-outlet-out validation, explained wrongly at first (2026-11-22)**
Our first evaluation used repeated stratified 5-fold cross-validation, where the best model reached PR-AUC 0.35 and beat a headline-only control by +0.11. Leave-outlet-out validation (17 outlets) gave 0.20 and +0.03. We concluded that the model had learned outlet style and wrote that down as the main lesson. That explanation was mostly wrong: after the data cleaning in entry 10 the gap is small (0.21-0.24 against 0.16-0.20, overlapping intervals), so a large part of the gap came from the video-list pairs. Leave-outlet-out validation and the within-outlet ROC-AUC were still the right tools, because they made us look at the data again. We also found that we had compared the random forest with a logistic-regression headline-only control, which was unfair, and added a random-forest control.

**10. Video pages of one outlet were labelled as mismatches (2026-11-22)**
While reading the false positives of the best model we found NBC pairs whose text was a list of video titles ("- ... 02:21"). Our scraper had taken the page body of video pages. Looking at the NBC rows of the gold data confirmed it: most of the NBC pairs labelled 3 were of this kind, which also explained why NBC seemed to have 44 % mismatches. We did not notice it earlier because annotation, model comparison and reporting all treated the pairs as ordinary data. Fix: a rule that detects texts in which at least half of the lines end with a duration (`is_video_list` in `consistency/data.py`), applied when sampling new pairs and when building the gold file. Eight pairs were excluded (listed in `data/labels/excluded_video_pages.csv`) and all results were rerun. The effect was large: the best PR-AUC with random folds fell from 0.35 to 0.24, and the apparent gain from reading the article (+0.11 over the control) disappeared. Our earlier headline result was partly an artefact of this data error. Lesson: look at the extracted text of every outlet before sampling, and read the lowest-scoring and highest-scoring pairs of the rarest class first.
