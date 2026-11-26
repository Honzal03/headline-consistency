"""Features of a (headline, article) pair.

Planned contents:
    overlap_features(headline, article)   TF-IDF cosine, word / entity / number overlap
    evidence_sentences(headline, article) article sentences closest to the headline
    headline_style_features(headline)     caps, "you", numbers, question mark, length
    nli_features(...)                     optional, needs the `nlp` extra
    embedding_features(...)               optional, needs the `nlp` extra
Heavy imports (torch, transformers) must stay inside the functions that need them.
"""
