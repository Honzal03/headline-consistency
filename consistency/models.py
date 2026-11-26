"""Models for the mismatch task (label 1 = headline does not match: 2 or 3).

All models are scikit-learn pipelines taking a DataFrame with `headline` and `article_start`
and returning predict_proba. They differ in what they are allowed to see:

  headline_only       headline text + style, NO article  -> control: how far does style alone get?
  headline_only_rf    style features only, random forest -> fair control for the random-forest models
  overlap_baseline    one number: TF-IDF cosine of headline and article start
  pair_features       15 overlap / coverage features (words, names, numbers, quotes)
  pair_plus_style     pair features + headline style features
  pair_plus_style_rf  the same features, random forest instead of logistic regression

Semantic models (need data/labels/nlp_features.csv from scripts/03b_extract_nlp_features.py):
  nli_only               NLI probabilities (does the text support the headline?)
  embedding_only         cosine similarity of sentence vectors
  semantic_plus_pair     NLI + embeddings + the pair features
  semantic_plus_pair_rf  the same, random forest
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import PairFeatures, StyleFeatures
from .nlp import EMB_FEATURES, NLI_FEATURES

MODEL_NAMES = ["headline_only", "headline_only_rf", "overlap_baseline", "pair_features", "pair_plus_style",
               "pair_plus_style_rf"]
SEMANTIC_MODEL_NAMES = ["nli_only", "embedding_only", "semantic_plus_pair", "semantic_plus_pair_rf"]
SEMANTIC_COLUMNS = {
    "nli_only": NLI_FEATURES,
    "embedding_only": EMB_FEATURES,
    "semantic_plus_pair": NLI_FEATURES + EMB_FEATURES,
    "semantic_plus_pair_rf": NLI_FEATURES + EMB_FEATURES,
}
PAIR_COLS = ["headline", "article_start"]


def available_semantic_models(columns) -> list[str]:
    """Semantic models whose feature columns are all present in the data."""
    return [m for m in SEMANTIC_MODEL_NAMES if set(SEMANTIC_COLUMNS[m]) <= set(columns)]


def _lr(c: float, seed: int) -> LogisticRegression:
    return LogisticRegression(C=c, class_weight="balanced", max_iter=3000, random_state=seed)


def build_model(name: str, seed: int = 42) -> Pipeline:
    if name == "headline_only":
        features = ColumnTransformer(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), "headline"),
                ("style", Pipeline([("f", StyleFeatures()), ("s", StandardScaler())]), ["headline"]),
            ],
            sparse_threshold=0.0,
        )
        return Pipeline([("features", features), ("clf", _lr(0.3, seed))])
    if name == "headline_only_rf":
        forest = RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
            random_state=seed, n_jobs=-1,
        )
        features = ColumnTransformer([("style", StyleFeatures(), ["headline"])], sparse_threshold=0.0)
        return Pipeline([("features", features), ("clf", forest)])
    if name == "overlap_baseline":
        return Pipeline([
            ("features", ColumnTransformer([("pair", PairFeatures(only=["cos_full"]), PAIR_COLS)], sparse_threshold=0.0)),
            ("scale", StandardScaler()), ("clf", _lr(1.0, seed)),
        ])
    if name == "pair_features":
        return Pipeline([
            ("features", ColumnTransformer([("pair", PairFeatures(), PAIR_COLS)], sparse_threshold=0.0)),
            ("scale", StandardScaler()), ("clf", _lr(0.5, seed)),
        ])
    if name in ("pair_plus_style", "pair_plus_style_rf"):
        features = ColumnTransformer(
            [("pair", PairFeatures(), PAIR_COLS), ("style", StyleFeatures(), ["headline"])],
            sparse_threshold=0.0,
        )
        if name == "pair_plus_style":
            return Pipeline([("features", features), ("scale", StandardScaler()), ("clf", _lr(0.3, seed))])
        forest = RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
            random_state=seed, n_jobs=-1,
        )
        return Pipeline([("features", features), ("clf", forest)])
    if name in SEMANTIC_MODEL_NAMES:
        cols = SEMANTIC_COLUMNS[name]
        parts = [("sem", "passthrough", cols)]
        if name.startswith("semantic_plus_pair"):
            parts.append(("pair", PairFeatures(), PAIR_COLS))
        features = ColumnTransformer(parts, sparse_threshold=0.0)
        if name.endswith("_rf"):
            forest = RandomForestClassifier(
                n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
                random_state=seed, n_jobs=-1,
            )
            return Pipeline([("features", features), ("clf", forest)])
        return Pipeline([("features", features), ("scale", StandardScaler()), ("clf", _lr(0.3, seed))])
    raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES + SEMANTIC_MODEL_NAMES}.")