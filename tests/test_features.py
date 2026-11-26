import pandas as pd

from consistency.features import PAIR_FEATURES, STYLE_FEATURES, PairFeatures, StyleFeatures

ARTICLE = ("Net migration to the UK fell to 77,000 in the year to June, the lowest level since 1997. "
           "Prime Minister Andy Burnham said the figures showed control. The ONS published the data on Thursday.")


def _frame(headline: str) -> pd.DataFrame:
    return pd.DataFrame({"headline": [headline, "Totally unrelated football story"], "article_start": [ARTICLE, ARTICLE]})


def test_matching_headline_scores_higher_overlap_than_unrelated():
    X = _frame("UK net migration falls to 77,000")
    feats = PairFeatures().fit(X).transform(X)
    names = PAIR_FEATURES
    i = names.index("cw_recall")
    assert feats[0, i] > feats[1, i]
    assert feats[0, names.index("numbers_missing")] == 0


def test_missing_number_and_quote_are_detected():
    X = _frame("Migration hits 99,000 as 'completely out of control'")
    feats = PairFeatures().fit(X).transform(X)[0]
    assert feats[PAIR_FEATURES.index("numbers_missing")] == 1
    assert feats[PAIR_FEATURES.index("n_quotes")] == 0  # straight single quotes are not treated as quotes


def test_curly_quote_missing_from_article_is_counted():
    X = _frame("Burnham says ‘finally in control of borders’")
    feats = PairFeatures().fit(X).transform(X)[0]
    assert feats[PAIR_FEATURES.index("n_quotes")] == 1
    assert feats[PAIR_FEATURES.index("quotes_missing")] == 1


def test_style_features_shape_and_clickbait_flag():
    X = pd.DataFrame({"headline": ["You won't believe what happened next?", "Council approves bus plan"]})
    feats = StyleFeatures().transform(X)
    assert feats.shape == (2, len(STYLE_FEATURES))
    assert feats[0, STYLE_FEATURES.index("clickbait_pattern")] == 1
    assert feats[1, STYLE_FEATURES.index("clickbait_pattern")] == 0