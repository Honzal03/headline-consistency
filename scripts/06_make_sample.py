"""Step 6: build the small public data sample (data/sample/sample_pairs.csv).

The raw scraped articles are NOT published. The sample has 30 pairs: 10 mismatches and 20 matches, spread over
as many outlets as possible. The article is cut to 300 characters, annotator ids and the raw labels per
person are dropped. If out-of-fold predictions exist, the score of one model is added, so the sample also
shows an output of the model.

    python scripts/06_make_sample.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def cut(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + " ..."


def spread(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Take n rows, going round the outlets so that as many outlets as possible are represented."""
    frame = frame.sample(frac=1.0, random_state=seed)
    frame = frame.assign(_rank=frame.groupby("outlet").cumcount())
    return frame.sort_values(["_rank", "outlet"]).head(n).drop(columns="_rank")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--gold", type=Path, default=ROOT / "data" / "labels" / "gold.csv")
    ap.add_argument("--oof", type=Path, default=ROOT / "reports" / "tables" / "oof_predictions.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "sample" / "sample_pairs.csv")
    ap.add_argument("--model", default="semantic_plus_pair", help="whose out-of-fold score to add")
    ap.add_argument("--n-mismatch", type=int, default=10)
    ap.add_argument("--n-match", type=int, default=20)
    ap.add_argument("--chars", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    gold = pd.read_csv(args.gold)
    gold["mismatch"] = (gold["match_final"] >= 2).astype(int)
    parts = [spread(gold[gold["mismatch"] == 1], args.n_mismatch, args.seed),
             spread(gold[gold["mismatch"] == 0], args.n_match, args.seed)]
    sample = pd.concat(parts)

    col = f"p_{args.model}"
    if args.oof.exists():
        oof = pd.read_csv(args.oof)
        if col in oof.columns:
            sample = sample.merge(oof[["pair_id", col]], on="pair_id", how="left")
            sample = sample.rename(columns={col: "model_score_mismatch"})
            sample["model_score_mismatch"] = sample["model_score_mismatch"].round(3)
        else:
            print(f"Column {col} not found in {args.oof.name}; score left out.")

    sample["article_start"] = sample["article_start"].map(lambda t: cut(t, args.chars))
    keep = ["pair_id", "outlet", "headline", "article_start", "match_final", "mismatch", "model_score_mismatch"]
    sample = sample[[c for c in keep if c in sample.columns]].sort_values("pair_id")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"Written {len(sample)} pairs ({int(sample['mismatch'].sum())} mismatches, "
          f"{sample['outlet'].nunique()} outlets) to {args.out}")


if __name__ == "__main__":
    main()
