"""Semantic features from frozen pretrained models (no training on our labels, so no leakage).

  NLI features        a natural-language-inference model reads (premise = article sentence(s),
                      hypothesis = headline) and gives P(entailment / neutral / contradiction).
                      "entailment" = the text supports the headline.
  Embedding features  cosine similarity of sentence vectors of the headline and the article.

The heavy libraries (torch, transformers, sentence-transformers) are imported only inside the
`build_*` functions. Everything else takes the model as a plain function, so the logic can be
tested without downloading anything:
    scorer(premises: list[str], hypotheses: list[str]) -> array (n, 3) with columns
        [contradiction, neutral, entailment]
    encoder(texts: list[str]) -> array (n, d) of L2-normalised vectors
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .features import split_sentences

MAX_SENT = 8  # article sentences scored one by one

NLI_FEATURES = [
    "nli_ent_first", "nli_neu_first", "nli_con_first",
    "nli_ent_first3", "nli_neu_first3", "nli_con_first3",
    "nli_ent_full", "nli_neu_full", "nli_con_full",
    "nli_ent_max_sent", "nli_ent_mean_sent", "nli_con_max_sent", "nli_ent_best_pos",
]
EMB_FEATURES = ["emb_cos_excerpt", "emb_cos_first", "emb_cos_max_sent", "emb_cos_mean_top3"]


def _sentences(article: str) -> list[str]:
    sents = [s for s in split_sentences(article, limit=15) if len(s.split()) >= 4]
    return sents or [article[:300]]


# --------------------------------------------------------------------------- NLI
def build_nli_scorer(model_name: str = "cross-encoder/nli-deberta-v3-base", device: str | None = None,
                     batch_size: int = 16, max_length: int = 512):
    """Load a Hugging Face NLI model and return scorer(premises, hypotheses) -> (n, 3)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    position = {}
    for idx, label in model.config.id2label.items():
        label = str(label).lower()
        if "contra" in label:
            position["con"] = int(idx)
        elif "entail" in label:
            position["ent"] = int(idx)
        elif "neutral" in label:
            position["neu"] = int(idx)
    if len(position) != 3:
        raise ValueError(f"Cannot find contradiction/neutral/entailment in {model.config.id2label}")
    columns = [position["con"], position["neu"], position["ent"]]

    def scorer(premises: list[str], hypotheses: list[str]) -> np.ndarray:
        order = np.argsort([len(p) for p in premises])  # similar lengths together = less padding
        out = np.zeros((len(premises), 3))
        try:
            from tqdm import tqdm
            starts = tqdm(range(0, len(order), batch_size), desc="NLI", unit="batch")
        except ImportError:
            starts = range(0, len(order), batch_size)
        for start in starts:
            idx = order[start:start + batch_size]
            enc = tokenizer([premises[i] for i in idx], [hypotheses[i] for i in idx], truncation="only_first",
                            max_length=max_length, padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
            out[idx] = probs[:, columns]
        return out

    return scorer


def nli_features(headlines: list[str], articles: list[str], scorer) -> np.ndarray:
    """One row of NLI_FEATURES per pair."""
    items = []  # (pair index, kind, premise)
    for i, article in enumerate(articles):
        sents = _sentences(article)
        items.append((i, "first", sents[0]))
        items.append((i, "first3", " ".join(sents[:3])))
        for k, sent in enumerate(sents[:MAX_SENT]):
            items.append((i, f"s{k}", sent))
        items.append((i, "full", article))
    probs = scorer([p for _, _, p in items], [headlines[i] for i, _, _ in items])  # con, neu, ent

    by_pair: dict[int, dict] = defaultdict(dict)
    for (i, kind, _), p in zip(items, probs):
        by_pair[i][kind] = p
    rows = []
    for i in range(len(articles)):
        d = by_pair[i]
        sent_p = np.array([v for k, v in d.items() if k.startswith("s")])
        row = {}
        for kind in ("first", "first3", "full"):
            row[f"nli_con_{kind}"], row[f"nli_neu_{kind}"], row[f"nli_ent_{kind}"] = d[kind]
        row["nli_ent_max_sent"] = sent_p[:, 2].max()
        row["nli_ent_mean_sent"] = sent_p[:, 2].mean()
        row["nli_con_max_sent"] = sent_p[:, 0].max()
        row["nli_ent_best_pos"] = sent_p[:, 2].argmax() / max(len(sent_p) - 1, 1)
        rows.append([row[c] for c in NLI_FEATURES])
    return np.array(rows, dtype=float)


# --------------------------------------------------------------------------- embeddings
def build_encoder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str | None = None,
                  batch_size: int = 32):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    return lambda texts: np.asarray(
        model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    )


def embedding_features(headlines: list[str], articles: list[str], encoder) -> np.ndarray:
    """One row of EMB_FEATURES per pair (cosine similarities of L2-normalised vectors)."""
    sents = [_sentences(a) for a in articles]
    texts = list(headlines) + list(articles) + [s for group in sents for s in group]
    vectors = np.asarray(encoder(texts))
    n = len(headlines)
    h_vec, a_vec = vectors[:n], vectors[n:2 * n]
    s_vec = vectors[2 * n:]
    rows, pos = [], 0
    for i, group in enumerate(sents):
        sims = s_vec[pos:pos + len(group)] @ h_vec[i]
        pos += len(group)
        rows.append([
            float(a_vec[i] @ h_vec[i]), float(sims[0]), float(sims.max()),
            float(np.sort(sims)[-3:].mean()),
        ])
    return np.array(rows, dtype=float)