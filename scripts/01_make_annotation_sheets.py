"""Step 1: sample headline/article pairs from Webis-Clickbait-17 and build annotation sheets.

Usage (from the project root):
    python scripts/01_make_annotation_sheets.py --instances data/raw/instances.jsonl \
        --truth data/raw/truth.jsonl --annotators 12 --n 300 --double 100

Output: data/annotation/master_PRIVATE.csv and data/annotation/sheets/A01.csv, A02.csv, ...
Give each person only their own sheet. master_PRIVATE.csv contains full articles: never commit it.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

EXCERPT_CHARS = 1500  # what annotators (and later the models) see of the article


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def as_text(value, sep: str = " ") -> str:
    """postText and targetParagraphs are lists in Webis; accept plain strings too."""
    if isinstance(value, list):
        return sep.join(str(v).strip() for v in value if str(v).strip())
    return str(value or "").strip()


def load_pairs(instances: Path, truth: Path) -> pd.DataFrame:
    inst = pd.DataFrame(read_jsonl(instances))
    tru = pd.DataFrame(read_jsonl(truth))[["id", "truthClass", "truthMean"]]
    df = inst.merge(tru, on="id", how="inner")
    df["headline"] = df["postText"].map(as_text)
    df["article"] = df["targetParagraphs"].map(lambda v: as_text(v, "\n\n"))
    df["article_start"] = df["article"].str.slice(0, EXCERPT_CHARS)
    df = df[(df["headline"].str.split().str.len() >= 4) & (df["article"].str.len() >= 500)]
    df = df.drop_duplicates(subset="headline").drop_duplicates(subset="article_start")
    return df.reset_index(drop=True)


def overlap_scores(df: pd.DataFrame) -> np.ndarray:
    """Cosine similarity of headline and article start (used only to pick candidates)."""
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    vec.fit(pd.concat([df["headline"], df["article_start"]]))
    h, a = vec.transform(df["headline"]), vec.transform(df["article_start"])
    return np.asarray(h.multiply(a).sum(axis=1)).ravel()  # rows are L2-normalised


def sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Half random, half targeted (clickbait posts and low-overlap non-clickbait posts)."""
    n_random = n // 2
    n_target = n - n_random
    random_part = df.sample(n=n_random, random_state=seed).assign(pool="random")
    rest = df.drop(random_part.index)
    clickbait = rest[rest["truthClass"] == "clickbait"]
    others = rest[rest["truthClass"] != "clickbait"]
    low = others[others["overlap"] <= others["overlap"].quantile(0.25)]
    k = n_target // 2
    target_part = pd.concat(
        [
            clickbait.sample(n=min(k, len(clickbait)), random_state=seed),
            low.sample(n=min(n_target - k, len(low)), random_state=seed),
        ]
    ).assign(pool="targeted")
    return pd.concat([random_part, target_part]).sample(frac=1, random_state=seed)


def assign(n_pairs: int, n_annotators: int, n_double: int, seed: int) -> list[list[int]]:
    """Return, per pair, the annotators (indices) who label it; load is kept balanced."""
    rng = random.Random(seed)
    load = [0] * n_annotators
    result = []
    for i in range(n_pairs):
        need = 2 if i < n_double else 1
        order = sorted(range(n_annotators), key=lambda a: (load[a], rng.random()))
        chosen = order[:need]
        for a in chosen:
            load[a] += 1
        result.append(chosen)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=Path, default=Path("data/raw/instances.jsonl"))
    ap.add_argument("--truth", type=Path, default=Path("data/raw/truth.jsonl"))
    ap.add_argument("--annotators", type=int, required=True, help="number of annotators")
    ap.add_argument("--n", type=int, default=300, help="number of pairs")
    ap.add_argument("--double", type=int, default=100, help="pairs labelled by two people")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("data/annotation"))
    args = ap.parse_args()

    df = load_pairs(args.instances, args.truth)
    df["overlap"] = overlap_scores(df)
    print(f"{len(df)} usable pairs after filtering")

    picked = sample(df, args.n, args.seed).reset_index(drop=True)
    picked["pair_id"] = [f"p{i:03d}" for i in range(len(picked))]
    who = assign(len(picked), args.annotators, args.double, args.seed)
    names = [f"A{a + 1:02d}" for a in range(args.annotators)]
    picked["annotators"] = [",".join(names[a] for a in chosen) for chosen in who]

    sheets = args.out / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)

    master = picked[
        ["pair_id", "id", "pool", "truthClass", "truthMean", "overlap", "headline",
         "article_start", "article", "annotators"]
    ]
    master.to_csv(args.out / "master_PRIVATE.csv", index=False, encoding="utf-8-sig")

    for name in names:
        mine = picked[picked["annotators"].str.split(",").map(lambda s: name in s)]
        sheet = mine.sample(frac=1, random_state=args.seed)[["pair_id", "headline", "article_start"]]
        sheet = sheet.assign(match="", unsure="", note="")
        sheet.to_csv(sheets / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(f"{name}: {len(sheet)} pairs")

    print(f"\nDone. Give each person their own file from {sheets}/ and keep master_PRIVATE.csv.")


if __name__ == "__main__":
    main()
