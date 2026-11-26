"""Step 3b: compute semantic features (NLI + sentence embeddings) for all gold pairs.

Run once on your computer (needs internet for the first download of the models):

    pip install torch transformers sentence-transformers sentencepiece
    python scripts/03b_extract_nlp_features.py                 # about 5-15 minutes on a laptop CPU
    python scripts/03b_extract_nlp_features.py --limit 20      # quick test on 20 pairs first

Output: data/labels/nlp_features.csv (pair_id + features, no article text). The models are used as
they are (not trained on our labels), so the features can be cached and reused in cross-validation.
Then run: python scripts/03_run_comparison.py   (it picks the file up automatically)

Smaller / faster NLI model:  --nli-model cross-encoder/nli-deberta-v3-small
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from consistency.data import load_gold  # noqa: E402
from consistency.nlp import (  # noqa: E402
    EMB_FEATURES, NLI_FEATURES, build_encoder, build_nli_scorer, embedding_features, nli_features,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--gold", type=Path, default=ROOT / "data" / "labels" / "gold.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "labels" / "nlp_features.csv")
    ap.add_argument("--nli-model", default="cross-encoder/nli-deberta-v3-base")
    ap.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--only", choices=["both", "nli", "embed"], default="both")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="only the first N pairs (for a quick test)")
    ap.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    args = ap.parse_args()

    df = load_gold(args.gold)
    if args.limit:
        df = df.head(args.limit)
    heads, arts = df["headline"].tolist(), df["article_start"].tolist()
    out = pd.DataFrame({"pair_id": df["pair_id"]})
    print(f"{len(df)} pairs")

    if args.only in ("both", "embed"):
        t = time.time()
        print(f"Embeddings: {args.embed_model}")
        encoder = build_encoder(args.embed_model, args.device)
        out[EMB_FEATURES] = embedding_features(heads, arts, encoder)
        print(f"  done in {time.time() - t:.0f} s")
    if args.only in ("both", "nli"):
        t = time.time()
        print(f"NLI: {args.nli_model}")
        scorer = build_nli_scorer(args.nli_model, args.device, args.batch_size)
        out[NLI_FEATURES] = nli_features(heads, arts, scorer)
        print(f"  done in {time.time() - t:.0f} s")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"\nWritten {args.out}  ({out.shape[0]} rows, {out.shape[1] - 1} features)")
    if "nli_ent_max_sent" in out:
        merged = df[["pair_id", "match_final"]].merge(out, on="pair_id")
        print("\nSanity check, mean P(entailment) of the best-supporting sentence per gold label "
              "(should be highest for 1):")
        print(merged.groupby("match_final")["nli_ent_max_sent"].agg(["mean", "count"]).round(3).to_string())


if __name__ == "__main__":
    main()