"""Features of a (headline, article) pair.

Two groups, deliberately separate so the comparison can show what the article adds:
  * PairFeatures  - how well the headline is covered by the article text (needs both texts)
  * StyleFeatures - how the headline looks (needs the headline only)
Both are scikit-learn transformers that take a DataFrame with the columns `headline` and
`article_start`, so they can sit inside a Pipeline and are fitted only on training folds.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

CLICKBAIT_RE = re.compile(
    r"^\d+\s|\byou (won'?t|will not|need|should|have to|must)\b|\bthis (is|one|simple|man|woman)\b"
    r"|\bhere'?s\b|\bwhat (happens|you|this)\b|\bhow (to|this)\b|\?\s*$|\b(shocking|incredible|"
    r"unbelievable|stunning|secret|revealed|terrifying|heartbreaking)\b|\bwill (shock|surprise|change)\b",
    re.IGNORECASE,
)
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’]*|\d+(?:[.,]\d+)*")
NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
QUOTE_RE = re.compile(r"[“\"]([^”\"]{4,}?)[”\"]|‘([^’]{4,}?)’")
SENT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

PAIR_FEATURES = [
    "cos_full", "cos_first_sent", "cos_first3", "cos_max_sent",
    "cw_recall", "cw_recall_first3", "cap_recall", "n_caps",
    "n_numbers", "numbers_missing", "numbers_missing_frac",
    "n_quotes", "quotes_missing", "article_len_log", "headline_len",
]
STYLE_FEATURES = [
    "n_words", "n_chars_log", "starts_digit", "n_digits", "has_question", "has_exclaim",
    "has_colon", "n_quote_spans", "allcaps_ratio", "has_you", "starts_wh_demo", "clickbait_pattern",
]


def stem(word: str) -> str:
    """Very rough stemming, enough to match 'approves' with 'approved'."""
    word = word.lower().replace("’", "'")
    if word.endswith("'s"):
        word = word[:-2]
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def content_stems(text: str) -> set[str]:
    out = set()
    for tok in WORD_RE.findall(text):
        low = tok.lower()
        if low in ENGLISH_STOP_WORDS or low[0].isdigit() or len(low) < 3:
            continue
        out.add(stem(low))
    return out


def norm_number(tok: str) -> str:
    return tok.replace(",", "")


def split_sentences(text: str, limit: int = 15) -> list[str]:
    return [s.strip() for s in SENT_RE.split(text) if s and s.strip()][:limit]


def _quotes(headline: str) -> list[str]:
    return [a or b for a, b in QUOTE_RE.findall(headline)]


class PairFeatures(BaseEstimator, TransformerMixin):
    """How much of the headline is found in the article start."""

    def __init__(self, only: list[str] | None = None):
        self.only = only

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.tfidf_ = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        self.tfidf_.fit(pd.concat([X["headline"], X["article_start"]]).astype(str))
        self.columns_ = list(self.only) if self.only else list(PAIR_FEATURES)
        return self

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_)

    def _row(self, headline: str, article: str, h_vec, a_vec, s_vecs) -> dict:
        sentences = split_sentences(article)
        cos_full = float(h_vec.multiply(a_vec).sum())
        sent_cos = [float(h_vec.multiply(s_vecs[i]).sum()) for i in range(len(sentences))]
        first3 = self.tfidf_.transform([" ".join(sentences[:3])]) if sentences else a_vec
        art_stems = content_stems(article)
        first3_stems = content_stems(" ".join(sentences[:3]))
        head_stems = content_stems(headline)

        tokens = WORD_RE.findall(headline)
        caps = [t for i, t in enumerate(tokens) if i > 0 and t[0].isupper() and t.lower() not in ENGLISH_STOP_WORDS]
        cap_found = [stem(t) in art_stems for t in caps]

        head_nums = {norm_number(n) for n in NUM_RE.findall(headline)}
        art_nums = {norm_number(n) for n in NUM_RE.findall(article)}
        missing_nums = head_nums - art_nums
        quotes = _quotes(headline)
        art_low = article.lower()
        return {
            "cos_full": cos_full,
            "cos_first_sent": sent_cos[0] if sent_cos else 0.0,
            "cos_first3": float(h_vec.multiply(first3).sum()),
            "cos_max_sent": max(sent_cos) if sent_cos else 0.0,
            "cw_recall": len(head_stems & art_stems) / len(head_stems) if head_stems else 1.0,
            "cw_recall_first3": len(head_stems & first3_stems) / len(head_stems) if head_stems else 1.0,
            "cap_recall": float(np.mean(cap_found)) if cap_found else 1.0,
            "n_caps": len(caps),
            "n_numbers": len(head_nums),
            "numbers_missing": len(missing_nums),
            "numbers_missing_frac": len(missing_nums) / len(head_nums) if head_nums else 0.0,
            "n_quotes": len(quotes),
            "quotes_missing": sum(q.lower() not in art_low for q in quotes),
            "article_len_log": float(np.log1p(len(article))),
            "headline_len": len(tokens),
        }

    def transform(self, X):
        X = pd.DataFrame(X)
        heads = X["headline"].astype(str).tolist()
        arts = X["article_start"].astype(str).tolist()
        h_mat = self.tfidf_.transform(heads)
        a_mat = self.tfidf_.transform(arts)
        rows = []
        for i, (h, a) in enumerate(zip(heads, arts)):
            sents = split_sentences(a)
            s_mat = self.tfidf_.transform(sents) if sents else None
            rows.append(self._row(h, a, h_mat[i], a_mat[i], s_mat))
        return pd.DataFrame(rows)[self.columns_].to_numpy(dtype=float)


class StyleFeatures(BaseEstimator, TransformerMixin):
    """What the headline looks like, without reading the article."""

    def fit(self, X, y=None):
        return self

    def get_feature_names_out(self, input_features=None):
        return np.array(STYLE_FEATURES)

    def transform(self, X):
        X = pd.DataFrame(X)
        rows = []
        for h in X["headline"].astype(str):
            words = h.split()
            allcaps = [w for w in words if len(w) >= 2 and w.isupper() and w.isalpha()]
            rows.append({
                "n_words": len(words),
                "n_chars_log": float(np.log1p(len(h))),
                "starts_digit": float(h[:1].isdigit()),
                "n_digits": len(NUM_RE.findall(h)),
                "has_question": float("?" in h),
                "has_exclaim": float("!" in h),
                "has_colon": float(":" in h),
                "n_quote_spans": len(_quotes(h)),
                "allcaps_ratio": len(allcaps) / max(len(words), 1),
                "has_you": float(bool(re.search(r"\byou(r|rs)?\b", h, re.I))),
                "starts_wh_demo": float(bool(re.match(r"(this|these|here|why|how|what|who|when)\b", h, re.I))),
                "clickbait_pattern": float(bool(CLICKBAIT_RE.search(h))),
            })
        return pd.DataFrame(rows)[STYLE_FEATURES].to_numpy(dtype=float)