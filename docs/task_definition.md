# Task definition

**Goal.** For an English news article, estimate how well its headline matches the article text.

**Input.** A headline and the start of the article (first 1500 characters). No information about
the source (publisher, URL) may reach the model.

**Output.** A consistency score from 0 to 1 and one of three categories:

1. **Matches.** The headline says what the text supports. It may be dramatic, but adds nothing.
2. **Exaggerates or withholds.** The topic fits, but the headline claims more than the text
   supports, or hides the key fact the text gives.
3. **Does not match.** The headline claims something the text does not support or contradicts,
   or concerns a different topic.

In the prefinal state the models solve the **binary task "mismatch" (category 2 or 3)**, because our hand
labels contain only 3 pairs of category 3. The consistency score is 1 - P(mismatch). The original
three-class score, P(matches) + 0.5 * P(exaggerates or withholds), needs a three-class model and
more labelled pairs, and stays a planned extension.

**Data.** Articles scraped by the team (RSS feeds of 17 English-language outlets and the Guardian API,
November 2026, about 2,000 articles). The team labelled 400 sampled pairs by hand (4 annotators, 40 pairs by two
people); 387 pairs have a final label, 51 of them are mismatches. The public Webis Clickbait Corpus 2017 was
considered at the start and dropped: the assignment asks for our own data, and its labels measure clickbait,
not consistency (failure journal, entry 1). Whether a headline is clickbait is kept only as a side variable.
Raw articles are not published.

**Evaluation.** PR-AUC as the main metric for the binary task, with ROC-AUC and ROC-AUC computed only
between headlines of the same outlet, all with 95 % bootstrap intervals. Two validations: repeated stratified
5-fold cross-validation and leave-outlet-out validation (17 outlets). Paired bootstrap for differences between
models. Quadratically weighted kappa between annotators (-0.06 on 40 double-labelled pairs) is the practical
ceiling, and it is poor. A control model that sees only the headline shows whether a model actually uses the
article. Macro-F1 and weighted kappa against the three classes are not reported, because class 3 has 3 pairs.

**Out of scope.** Truthfulness of the news; judging publishers or authors.

**Planned extensions (not part of the prefinal state).** More annotation targeted at mismatches and a calibration
round for the annotators; a zero-shot large language model as one more model (not as a source of labels); a
contrast set of minimally edited headlines to test whether the model reads the text; splitting the headline into
claims and checking each against the text; transfer to other sources and languages.
