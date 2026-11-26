"""Step 4: pick concrete cases for the error analysis.

Usage (after 03_run_comparison.py):
    python scripts/04_export_errors.py                 # uses the model with the best PR-AUC
    python scripts/04_export_errors.py --model pair_plus_style_rf --k 10

Writes
    data/labels/error_candidates.md   (private: article excerpts, read it and choose 2-3 cases)
    data/labels/error_candidates.csv  (private)
    reports/tables/outlet_breakdown.csv   (public: no text, per outlet counts and mean scores)

Cases are chosen with a threshold that flags as many pairs as there are true mismatches:
    false negative  real mismatch, model says it matches (lowest score first)
    false positive  headline is fine, model says mismatch (highest score first)
    true positive   real mismatch, model is confident (highest score first)
For the report, copy 2-3 chosen cases into reports/failure_cases.md with SHORT excerpts only and
write down WHY the model failed. Do not commit error_candidates.* (they are under data/).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from consistency.data import load_gold  # noqa: E402

SNIPPET = 350


def best_model(comparison: Path) -> str:
    table = pd.read_csv(comparison)
    table = table[~table["model"].str.startswith("always")]
    return str(table.sort_values("pr_auc", ascending=False).iloc[0]["model"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--gold", type=Path, default=ROOT / "data" / "labels" / "gold.csv")
    ap.add_argument("--oof", type=Path, default=ROOT / "reports" / "tables" / "oof_predictions.csv")
    ap.add_argument("--comparison", type=Path, default=ROOT / "reports" / "tables" / "model_comparison.csv")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--k", type=int, default=8, help="cases per category")
    ap.add_argument("--private-out", type=Path, default=ROOT / "data" / "labels")
    ap.add_argument("--tables", type=Path, default=ROOT / "reports" / "tables")
    args = ap.parse_args()

    model = best_model(args.comparison) if args.model == "auto" else args.model
    gold = load_gold(args.gold)
    oof = pd.read_csv(args.oof)[["pair_id", f"p_{model}"]].rename(columns={f"p_{model}": "score"})
    df = gold.merge(oof, on="pair_id", how="inner")
    y, p = df["y_mismatch"].to_numpy(), df["score"].to_numpy()

    threshold = float(np.sort(p)[::-1][int(y.sum()) - 1]) if y.sum() else 0.5
    df["predicted"] = (p >= threshold).astype(int)
    print(f"Model: {model}. Threshold {threshold:.3f} flags {int(df['predicted'].sum())} pairs "
          f"(real mismatches: {int(y.sum())}).")
    groups = {
        "False negatives (real mismatch, model says it matches)":
            df[(df.y_mismatch == 1) & (df.predicted == 0)].sort_values("score").head(args.k),
        "False positives (headline fine, model says mismatch)":
            df[(df.y_mismatch == 0) & (df.predicted == 1)].sort_values("score", ascending=False).head(args.k),
        "True positives (real mismatch, model confident)":
            df[(df.y_mismatch == 1) & (df.predicted == 1)].sort_values("score", ascending=False).head(args.k),
    }

    lines = [f"# Error candidates, model `{model}`", "",
             "Private working file (contains article excerpts). Pick 2-3 cases, explain why the model "
             "failed or succeeded, and copy them with short excerpts into reports/failure_cases.md.", ""]
    frames = []
    for title, part in groups.items():
        lines += [f"## {title}", ""]
        for i, r in enumerate(part.itertuples(), 1):
            excerpt = " ".join(str(r.article_start).split())[:SNIPPET]
            lines += [
                f"### {i}. {r.pair_id}  |  {r.outlet}  |  gold {r.match_final} ({r.labels_by_annotator})  |  score {r.score:.2f}",
                f"**Headline:** {r.headline}", "",
                f"**Article start:** {excerpt}...", "",
                "**Why?** (write the reason here)", "",
            ]
        frames.append(part.assign(category=title.split(" (")[0]))
    args.private_out.mkdir(parents=True, exist_ok=True)
    (args.private_out / "error_candidates.md").write_text("\n".join(lines), encoding="utf-8")
    pd.concat(frames)[["category", "pair_id", "outlet", "pool", "match_final", "labels_by_annotator",
                       "score", "headline", "article_start"]].to_csv(
        args.private_out / "error_candidates.csv", index=False, encoding="utf-8-sig")

    by_outlet = df.groupby("outlet").agg(
        n=("pair_id", "size"), n_mismatch=("y_mismatch", "sum"),
        mismatch_rate=("y_mismatch", "mean"), mean_score=("score", "mean"),
    ).round(3).sort_values("mismatch_rate", ascending=False)
    args.tables.mkdir(parents=True, exist_ok=True)
    by_outlet.to_csv(args.tables / "outlet_breakdown.csv")
    print("\nPer outlet (mismatch_rate = share of gold labels 2 or 3, mean_score = mean model score):")
    print(by_outlet.to_string())
    print(f"\nRead {args.private_out / 'error_candidates.md'} and choose the cases for the report.")


if __name__ == "__main__":
    main()
