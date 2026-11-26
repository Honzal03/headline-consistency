"""Step 1: sample headline/article pairs from the scraped data and build annotation sheets.

Usage (from anywhere; paths default to the project root):
    python scripts/01_make_annotation_sheets.py --annotators 10
    python scripts/01_make_annotation_sheets.py --annotators 10 --n 300 --double 100

Input:  data/raw/articles.jsonl (written by 00_scrape_articles.py)
Output: data/annotation/master_PRIVATE.csv      (full articles, sources, URLs: never share or commit)
        data/annotation/sheets/A01.xlsx, A02.xlsx, ...   (one blind sheet per annotator)

More pairs later (a second round): run it again with --round 2 (then 3, ...). It never touches the
earlier rounds, skips every article already used, and writes to data/annotation/round2/
(master_PRIVATE.csv, sheets/, and the returned sheets go to round2/returned/).
    python scripts/01_make_annotation_sheets.py --round 2 --annotators 5 --n 100 --double 30

Give each person only their own sheet. Annotators do not see the source (publisher) of a pair.
Needs: pip install openpyxl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from sklearn.feature_extraction.text import TfidfVectorizer

from consistency.data import is_video_list  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EXCERPT_CHARS = 1500  # what annotators (and later the models) see of the article

# Typical click-bait headline patterns; only used to oversample risky headlines, never as a label.
CLICKBAIT_RE = re.compile(
    r"^\d+\s|\byou (won'?t|will not|need|should|have to|must)\b|\bthis (is|one|simple|man|woman)\b"
    r"|\bhere'?s\b|\bwhat (happens|you|this)\b|\bhow (to|this)\b|\?\s*$|\b(shocking|incredible|"
    r"unbelievable|stunning|secret|revealed|terrifying|heartbreaking)\b|\bwill (shock|surprise|change)\b",
    re.IGNORECASE,
)
# Layout leftovers at the start of extracted articles ("- Published", "Image caption", ...).
BOILERPLATE_RE = re.compile(
    r"^[-*•]?\s*(published|updated|share|save|image|getty|advertisement|listen|watch|follow|related|"
    r"by\b|photo)", re.IGNORECASE,
)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def clean_article(text: str) -> str:
    """Drop layout leftovers at the beginning (up to 5 short non-sentence lines)."""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    dropped = 0
    while lines and dropped < 5:
        first = lines[0]
        is_sentence = first.endswith((".", "!", "?", '"', "”", "'"))
        if BOILERPLATE_RE.match(first) or (len(first) < 40 and not is_sentence):
            lines.pop(0)
            dropped += 1
        else:
            break
    return "\n".join(lines)


def excerpt(text: str, limit: int = EXCERPT_CHARS) -> str:
    """First `limit` characters, cut at a word boundary."""
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut + " …"


def load_pairs(path: Path) -> pd.DataFrame:
    df = pd.DataFrame(read_jsonl(path))
    df["headline"] = df["headline"].astype(str).str.strip()
    df["article"] = df["text"].astype(str).map(clean_article)
    df["article_start"] = df["article"].map(excerpt)
    df = df[(df["headline"].str.split().str.len() >= 4) & (df["article"].str.len() >= 500)]
    df = df[~df["article"].map(is_video_list)]  # video pages: the text is a list of other videos
    df = df.drop_duplicates(subset="headline").drop_duplicates(subset="article_start")
    df["outlet"] = df["source"].str.split("_").str[0]  # bbc_top, bbc_world -> bbc
    df["clickbait_pattern"] = df["headline"].map(lambda h: bool(CLICKBAIT_RE.search(h)))
    return df.reset_index(drop=True)


def overlap_scores(df: pd.DataFrame) -> np.ndarray:
    """Cosine similarity of headline and article start (used only to pick candidates)."""
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    vec.fit(pd.concat([df["headline"], df["article_start"]]))
    h, a = vec.transform(df["headline"]), vec.transform(df["article_start"])
    return np.asarray(h.multiply(a).sum(axis=1)).ravel()  # rows are L2-normalised


def source_balanced(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Draw n rows without replacement; every outlet (bbc, guardian, ...) is about equally likely."""
    if n >= len(frame):
        return frame
    weights = 1.0 / frame.groupby("outlet")["id"].transform("count")
    rng = np.random.default_rng(seed)
    keys = rng.random(len(frame)) ** (1.0 / weights.to_numpy())  # Efraimidis-Spirakis
    return frame.iloc[np.argsort(-keys)[:n]]


def sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Half random (every outlet equally likely), half targeted (risky headlines).

    Targeted = headlines with click-bait patterns, and headlines with low headline/article
    word overlap. Without this, most pairs from serious outlets would simply be label 1.
    """
    n_random = n // 2
    n_target = n - n_random
    random_part = source_balanced(df, n_random, seed).assign(pool="random")

    rest = df.drop(random_part.index)
    patterned = rest[rest["clickbait_pattern"]]
    low = rest[(~rest["clickbait_pattern"]) & (rest["overlap"] <= rest["overlap"].quantile(0.25))]
    k = n_target // 2
    target_part = pd.concat(
        [source_balanced(patterned, k, seed), source_balanced(low, n_target - k, seed)]
    ).assign(pool="targeted")
    picked = pd.concat([random_part, target_part])
    if len(picked) < n:  # not enough risky headlines: top up with more random pairs
        extra = source_balanced(df.drop(picked.index), n - len(picked), seed).assign(pool="random")
        picked = pd.concat([picked, extra])
    return picked.sample(frac=1, random_state=seed)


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


def write_sheet(sheet: pd.DataFrame, path: Path) -> None:
    """Excel sheet with wrapped text, frozen header and a 1/2/3 drop-down in column `match`."""
    wb = Workbook()
    ws = wb.active
    ws.title = "annotation"
    columns = ["pair_id", "headline", "article_start", "match", "unsure", "note"]
    ws.append(columns)
    for row in sheet[columns].itertuples(index=False):
        ws.append(["" if v is None else v for v in row])

    widths = {"A": 8, "B": 48, "C": 95, "D": 9, "E": 9, "F": 30}
    for col, width in widths.items():
        ws.column_dimensions[col].width = width
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDDDDD")
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in ws["D"][1:]:
        cell.fill = PatternFill("solid", fgColor="FFF2CC")  # cells to fill in
    ws.freeze_panes = "A2"

    last = ws.max_row
    match_dv = DataValidation(type="list", formula1='"1,2,3"', allow_blank=True,
                              showErrorMessage=True, errorTitle="match", error="Use 1, 2 or 3.")
    unsure_dv = DataValidation(type="list", formula1='"1"', allow_blank=True)
    ws.add_data_validation(match_dv)
    ws.add_data_validation(unsure_dv)
    match_dv.add(f"D2:D{last}")
    unsure_dv.add(f"E2:E{last}")
    wb.save(path)


def used_article_ids(base: Path) -> set:
    """Ids of all articles already sampled in any earlier round."""
    ids: set = set()
    for master in [base / "master_PRIVATE.csv", *sorted(base.glob("round*/master_PRIVATE.csv"))]:
        if master.exists():
            ids |= set(pd.read_csv(master, usecols=["id"])["id"].astype(str))
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--articles", type=Path, default=ROOT / "data" / "raw" / "articles.jsonl")
    ap.add_argument("--annotators", type=int, required=True, help="number of annotators")
    ap.add_argument("--n", type=int, default=300, help="number of pairs")
    ap.add_argument("--double", type=int, default=100, help="pairs labelled by two people")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--round", type=int, default=1, help="1 = first batch, 2 = next batch, ...")
    ap.add_argument("--out", type=Path, default=None, help="default: data/annotation (round 1) or data/annotation/roundN")
    ap.add_argument("--force", action="store_true", help="overwrite an existing round (careful!)")
    args = ap.parse_args()

    base = ROOT / "data" / "annotation"
    out_dir = args.out or (base if args.round == 1 else base / f"round{args.round}")
    if (out_dir / "master_PRIVATE.csv").exists() and not args.force:
        raise SystemExit(f"Round {args.round} already exists in {out_dir}. For a new batch use "
                         f"--round {args.round + 1}. (--force overwrites it, sheets already sent out would no longer match.)")
    args.out = out_dir
    id_prefix = "p" if args.round == 1 else f"r{args.round}_p"
    args.seed = args.seed + args.round - 1

    df = load_pairs(args.articles)
    used = used_article_ids(base)
    if used:
        before = len(df)
        df = df[~df["id"].astype(str).isin(used)].reset_index(drop=True)
        print(f"{before - len(df)} articles already used in earlier rounds were skipped")
    df["overlap"] = overlap_scores(df)
    print(f"{len(df)} usable pairs after cleaning and filtering")
    print(df["outlet"].value_counts().to_string())
    if len(df) < args.n * 1.5:
        print(f"\nWARNING: only {len(df)} usable pairs for a sample of {args.n}. "
              "Scrape more first (run 00_scrape_articles.py again) or lower --n.")

    picked = sample(df, args.n, args.seed).reset_index(drop=True)
    picked["pair_id"] = [f"{id_prefix}{i:03d}" for i in range(len(picked))]
    who = assign(len(picked), args.annotators, args.double, args.seed)
    names = [f"A{a + 1:02d}" for a in range(args.annotators)]
    picked["annotators"] = [",".join(names[a] for a in chosen) for chosen in who]

    sheets = args.out / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)

    master = picked[
        ["pair_id", "id", "outlet", "source", "url", "published", "pool", "clickbait_pattern", "overlap",
         "headline", "article_start", "article", "annotators"]
    ]
    master.to_csv(args.out / "master_PRIVATE.csv", index=False, encoding="utf-8-sig")

    for name in names:
        mine = picked[picked["annotators"].str.split(",").map(lambda s: name in s)]
        sheet = mine.sample(frac=1, random_state=args.seed)  # each person sees their own order
        sheet = sheet.assign(match="", unsure="", note="")
        write_sheet(sheet, sheets / f"{name}.xlsx")
        print(f"{name}: {len(sheet)} pairs")

    print(f"\nOutlets in the sample:\n{picked['outlet'].value_counts().to_string()}")
    returned = args.out / "returned"
    returned.mkdir(parents=True, exist_ok=True)
    print(f"\nDone. Give each person only their own file from {sheets}/ and keep master_PRIVATE.csv.")
    print(f"Put the filled sheets back into {returned}/")


if __name__ == "__main__":
    main()