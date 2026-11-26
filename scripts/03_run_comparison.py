"""Step 3: compare approaches on the gold labels.

Usage:
    python scripts/03_run_comparison.py                 # repeated stratified 5-fold CV
    python scripts/03_run_comparison.py --cv group      # leave-outlets-out (harder, more honest)

Task: predict whether a headline does NOT match its article (gold label 2 or 3).
Every number comes from out-of-fold predictions, so no pair is scored by a model that saw it.

Output (reports/tables/ and reports/figures/):
    model_comparison[_group].csv / .md   metrics with 95 % bootstrap intervals
    paired_differences[_group].csv       model A minus model B with interval (paired bootstrap)
    oof_predictions[_group].csv          out-of-fold score per pair (used by 04_export_errors.py)
    pr_curves[_group].png                precision-recall curves
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from consistency.data import load_gold  # noqa: E402
from consistency.evaluation import (  # noqa: E402
    binary_metrics, bootstrap_ci, bootstrap_within_group_auc, cross_val_oof, ordinal_summary, paired_bootstrap_diff,
    pr_auc, roc_auc, within_group_auc,
)
from consistency.models import MODEL_NAMES, SEMANTIC_MODEL_NAMES, available_semantic_models, build_model  # noqa: E402
from consistency.nlp import EMB_FEATURES, NLI_FEATURES  # noqa: E402

PAIRS_TO_COMPARE = [
    ("pair_features", "headline_only"),
    ("pair_plus_style", "headline_only"),
    ("pair_plus_style_rf", "headline_only"),
    ("pair_plus_style_rf", "headline_only_rf"),
    ("pair_features", "overlap_baseline"),
    ("pair_plus_style", "pair_features"),
    ("nli_only", "headline_only"),
    ("nli_only", "pair_features"),
    ("semantic_plus_pair", "pair_features"),
    ("semantic_plus_pair", "headline_only"),
    ("semantic_plus_pair_rf", "pair_plus_style_rf"),
    ("semantic_plus_pair_rf", "headline_only"),
    ("semantic_plus_pair_rf", "headline_only_rf"),
]


def fmt(value: float, lo: float | None = None, hi: float | None = None) -> str:
    return f"{value:.2f}" if lo is None else f"{value:.2f} [{lo:.2f}, {hi:.2f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--gold", type=Path, default=ROOT / "data" / "labels" / "gold.csv")
    ap.add_argument("--cv", choices=["stratified", "group"], default="stratified")
    ap.add_argument("--semantic", type=Path, default=ROOT / "data" / "labels" / "nlp_features.csv",
                    help="features from 03b_extract_nlp_features.py (used if the file exists)")
    ap.add_argument("--models", nargs="*", default=None, help="default: all lexical + all available semantic models")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3, help="repeats of the stratified CV")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tables", type=Path, default=ROOT / "reports" / "tables")
    ap.add_argument("--figures", type=Path, default=ROOT / "reports" / "figures")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    df = load_gold(args.gold)
    if args.semantic.exists():
        nlp = pd.read_csv(args.semantic)
        before = len(df)
        df = df.merge(nlp, on="pair_id", how="inner").reset_index(drop=True)
        if len(df) < before:
            print(f"WARNING: {before - len(df)} gold pairs have no semantic features (run 03b again) and are left out.")
        print(f"Semantic features loaded from {args.semantic.name}")
    feature_cols = [c for c in NLI_FEATURES + EMB_FEATURES if c in df.columns]
    models = args.models or (MODEL_NAMES + available_semantic_models(df.columns))
    if not feature_cols:
        print("(no semantic features yet: run scripts/03b_extract_nlp_features.py to add the NLI / embedding models)")
    y = df["y_mismatch"].to_numpy()
    X = df[["headline", "article_start"] + feature_cols]
    groups = df["outlet"] if args.cv == "group" else None
    suffix = "_group" if args.cv == "group" else ""
    print(f"{len(df)} pairs, {y.sum()} mismatches ({y.mean():.1%}); "
          f"3-class counts: {df['match_final'].value_counts().sort_index().to_dict()}")
    if y.sum() < 20:
        print("WARNING: fewer than 20 positive pairs - the numbers below are very unstable.")
    print(f"CV: {args.cv}" + (f", {df['outlet'].nunique()} outlets" if groups is not None else
                              f", {args.folds} folds x {args.repeats} repeats"))

    oof = {}
    for name in models:
        print(f"  running {name} ...", flush=True)
        oof[name] = cross_val_oof(lambda n=name: build_model(n, args.seed), X, y, groups,
                                  args.folds, args.repeats, args.seed)

    rows = []
    is_random = (df["pool"] == "random").to_numpy()
    for name, p in oof.items():
        m = binary_metrics(y, p)
        pr_lo, pr_hi = bootstrap_ci(y, p, pr_auc, args.n_boot, seed=args.seed)
        roc_lo, roc_hi = bootstrap_ci(y, p, roc_auc, args.n_boot, seed=args.seed)
        row = {"model": name, **m, "pr_auc_lo": pr_lo, "pr_auc_hi": pr_hi, "roc_auc_lo": roc_lo, "roc_auc_hi": roc_hi}
        row["roc_auc_within_outlet"] = within_group_auc(y, p, df["outlet"])
        row["within_lo"], row["within_hi"] = bootstrap_within_group_auc(y, p, df["outlet"], min(args.n_boot, 500), seed=args.seed)
        row.update(ordinal_summary(p, df["match_final"].to_numpy()))
        if is_random.sum() > 20 and y[is_random].sum() >= 3:
            row["pr_auc_random_pool"] = pr_auc(y[is_random], p[is_random])
        rows.append(row)
    prevalence = float(y.mean())
    rows.append({"model": "always_predict_mismatch (reference)", "pr_auc": prevalence, "roc_auc": 0.5,
                 "pr_auc_lo": np.nan, "pr_auc_hi": np.nan, "roc_auc_lo": np.nan, "roc_auc_hi": np.nan})
    table = pd.DataFrame(rows)

    diffs = []
    for a, b in PAIRS_TO_COMPARE:
        if a in oof and b in oof:
            d = paired_bootstrap_diff(y, oof[a], oof[b], pr_auc, args.n_boot, seed=args.seed)
            diffs.append({"model_a": a, "model_b": b, "metric": "pr_auc", **d})
    diff_table = pd.DataFrame(diffs)

    args.tables.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.tables / f"model_comparison{suffix}.csv", index=False)
    diff_table.to_csv(args.tables / f"paired_differences{suffix}.csv", index=False)
    out = df[["pair_id", "match_final", "y_mismatch", "pool", "outlet"]].copy()
    for name, p in oof.items():
        out[f"p_{name}"] = p
    out.to_csv(args.tables / f"oof_predictions{suffix}.csv", index=False)

    md = ["| Model | PR-AUC [95 % CI] | ROC-AUC [95 % CI] | ROC-AUC within outlets [95 % CI] | F1 @0.5 | F1 best thr. (optimistic) | Precision @0.5 | Recall @0.5 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows[:-1]:
        md.append(f"| {r['model']} | {fmt(r['pr_auc'], r['pr_auc_lo'], r['pr_auc_hi'])} | "
                  f"{fmt(r['roc_auc'], r['roc_auc_lo'], r['roc_auc_hi'])} | {fmt(r['roc_auc_within_outlet'], r['within_lo'], r['within_hi'])} | {r['f1']:.2f} | {r['f1_best']:.2f} | {r['precision']:.2f} | {r['recall']:.2f} |")
    md.append(f"| always predict mismatch (reference) | {prevalence:.2f} | 0.50 | 0.50 | | | | |")
    (args.tables / f"model_comparison{suffix}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import precision_recall_curve
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for name, p in oof.items():
            prec, rec, _ = precision_recall_curve(y, p)
            ax.plot(rec, prec, label=f"{name} (AP {pr_auc(y, p):.2f})")
        ax.axhline(prevalence, color="grey", ls="--", label=f"always mismatch ({prevalence:.2f})")
        ax.set_xlabel("Recall (mismatch)"); ax.set_ylabel("Precision (mismatch)")
        ax.set_title(f"Mismatch detection, {args.cv} CV"); ax.legend(fontsize=7); ax.set_ylim(0, 1.02)
        fig.tight_layout(); fig.savefig(args.figures / f"pr_curves{suffix}.png", dpi=150)
    except ImportError:
        print("(matplotlib not installed: pip install matplotlib for the PR curve figure)")

    print("\n" + "\n".join(md))
    if len(diff_table):
        print("\nPaired differences in PR-AUC (A - B), 95 % bootstrap interval:")
        for r in diffs:
            print(f"  {r['model_a']} - {r['model_b']}: {r['diff']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}], A better in {r['share_a_better']:.0%} of resamples")
    print("\nHow the score orders the original 3 categories (mean consistency score per gold label; "
          "should fall from 1 to 3):")
    for r in rows[:-1]:
        print(f"  {r['model']}: 1 -> {r['mean_score_class1']:.2f}, 2 -> {r['mean_score_class2']:.2f}, 3 -> {r['mean_score_class3']:.2f}")
    print(f"\nWritten to {args.tables} and {args.figures}")


if __name__ == "__main__":
    main()