# Failure cases

Model: logistic regression on coverage features plus frozen NLI and sentence-embedding features (`semantic_plus_pair`), out-of-fold scores, target "mismatch" (gold label 2 or 3). Base rate of mismatches in our data: 0.13. Article excerpts are shortened; full texts are not published.

## Case 1: contradiction hidden in one word (false negative)

- Outlet: Fox News, gold label 2 (exaggerates or withholds), model score 0.10.
- Headline: "Hard Rock Bet Promo Code: Bet ... in No Sweat Bets on Thanksgiving"
- Article (start): "... No Hard Rock Bet promo code is required for new users to bet ... in No Sweat Bets on Thanksgiving ..."
- Why the model fails: headline and article use almost the same words, so overlap, coverage and NLI features say "matches". The article says that no code is needed, the headline suggests one is. Features that count shared content cannot see a negation.
- Related: a Wired coupon page ("Klook Promo Code: 20% Off November 2026", gold 2, score 0.05) promises a discount that the article never states.

## Case 2: tabloid style is not a mismatch (false positive)

- Outlet: BuzzFeed, gold label 1 (matches), model score 0.97.
- Headline: "'I Don't Have Time For All That' — 18 TV Shows That People Refuse To Watch, And They Don't Care How Unpopular Their Opinion Is"
- Article (start): a round-up of 18 TV shows taken from a Reddit thread; the list does contain 18 items.
- Why the model fails: the headline is long, emotional and contains a quote and a number, which in our tabloid-heavy sample often goes with mismatches. The model punishes style, not content. Similar false positives: Daily Mail (x2), Mirror and Metro headlines judged as accurate by annotators.

## Case 3: a data error found through error analysis (NBC)

- For some NBC video pages the scraper extracted only a list of other video titles with durations ("- ... 02:21"). Annotators saw such texts and most of them labelled the pair as "does not match".
- The first model scored these pairs high, and they inflated both the model's PR-AUC (0.35 instead of 0.24 after the fix) and the number of mismatches. We excluded eight such pairs with a rule (`is_video_list` in `consistency/data.py`) and reran every result. See entry 11 of the failure journal.

## What the confident correct hits look like

The eight highest-scored true positives are long headlines of personal health stories from the Daily Mail and similar outlets; seven of the eight were labelled by one annotator, who labelled 42 % of all pairs. We cannot separate "the model learned tabloid style" from "the model learned this annotator's habits".
