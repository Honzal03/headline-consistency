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
