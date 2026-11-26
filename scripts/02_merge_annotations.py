"""Step 2: merge the returned annotation sheets, measure agreement, write the gold labels.

Usage (from anywhere):
    python scripts/02_merge_annotations.py

Input:  data/annotation/master_PRIVATE.csv  (written by step 1)
        data/annotation/returned/A01.xlsx, A02.xlsx, ...  (filled sheets, original file names)
        and the same for every later round: data/annotation/round2/master_PRIVATE.csv,
        data/annotation/round2/returned/..., round3, ... (all rounds are merged together)
        data/labels/adjudicated.csv         (optional: pair_id, match_final for resolved conflicts)
Output: data/labels/gold.csv        one row per labelled pair with the final label
        data/labels/conflicts.csv   pairs where two annotators disagree (to be resolved together)
        reports/tables/annotation_agreement.csv   agreement numbers for the report

How the final label is decided:
  * one annotator            -> that label
  * two annotators agree     -> that label
  * two annotators disagree  -> label from adjudicated.csv if the pair is listed there,
                                otherwise empty (such pairs are excluded from training and testing)
Run it again whenever more sheets are returned or conflicts are resolved.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from consistency.data import is_video_list  # noqa: E402
VALID = {1, 2, 3}


def read_returned(folder: Path) -> tuple[pd.DataFrame, list[str]]:
    """Read all returned sheets into one long table: pair_id, annotator, match, unsure, note."""
    frames, problems = [], []
    files = sorted(list(folder.glob("*.xlsx")) + list(folder.glob("*.csv")))
    for path in files:
        if path.name.startswith("~$"):  # Excel lock file of an open workbook
            continue
        sheet = pd.read_excel(path) if path.suffix == ".xlsx" else pd.read_csv(path)
        missing_cols = {"pair_id", "match"} - set(sheet.columns)
        if missing_cols:
            problems.append(f"{path.name}: missing columns {sorted(missing_cols)}")
            continue
        sheet = sheet.copy()
        sheet["annotator"] = path.stem
        for col in ("unsure", "note"):
            if col not in sheet.columns:
                sheet[col] = ""
        match = pd.to_numeric(sheet["match"], errors="coerce")
        empty = int(match.isna().sum())
        bad = int((~match.isna() & ~match.isin(VALID)).sum())
        if empty:
            problems.append(f"{path.name}: {empty} of {len(sheet)} pairs have no label yet (left out)")
        if bad:
            problems.append(f"{path.name}: {bad} labels are not 1, 2 or 3 (left out)")
        sheet["match"] = match
        sheet = sheet[sheet["match"].isin(VALID)]
        sheet["match"] = sheet["match"].astype(int)
        sheet["unsure"] = pd.to_numeric(sheet["unsure"], errors="coerce").fillna(0).astype(int)
        frames.append(sheet[["pair_id", "annotator", "match", "unsure", "note"]])
    if not frames:
        return pd.DataFrame(columns=["pair_id", "annotator", "match", "unsure", "note"]), problems
    return pd.concat(frames, ignore_index=True), problems


def agreement(pairs: pd.DataFrame) -> dict:
    """pairs has columns a, b (labels of the two annotators of the same pair)."""
    out = {"n_double_pairs": len(pairs)}
    if len(pairs) < 2:
        return out
    a, b = pairs["a"], pairs["b"]
    out["exact_agreement"] = round(float((a == b).mean()), 3)
    out["cohen_kappa"] = round(float(cohen_kappa_score(a, b)), 3)
    out["weighted_kappa_quadratic"] = round(float(cohen_kappa_score(a, b, weights="quadratic")), 3)
    out["kappa_mismatch_vs_match"] = round(float(cohen_kappa_score(a > 1, b > 1)), 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--annotation-dir", type=Path, default=ROOT / "data" / "annotation")
    ap.add_argument("--adjudicated", type=Path, default=ROOT / "data" / "labels" / "adjudicated.csv")
    ap.add_argument("--labels-out", type=Path, default=ROOT / "data" / "labels")
    ap.add_argument("--tables-out", type=Path, default=ROOT / "reports" / "tables")
    args = ap.parse_args()

    masters, longs, problems = [], [], []
    rounds = [(args.annotation_dir / "master_PRIVATE.csv", args.annotation_dir / "returned")]
    rounds += [(d / "master_PRIVATE.csv", d / "returned") for d in sorted(args.annotation_dir.glob("round*"))]
    for master_path, returned_dir in rounds:
        if not master_path.exists():
            continue
        masters.append(pd.read_csv(master_path))
        if any(returned_dir.glob("*.xlsx")) or any(returned_dir.glob("*.csv")):
            part, probs = read_returned(returned_dir)
            longs.append(part)
            problems += [f"[{master_path.parent.name}] {p}" for p in probs]
        else:
            problems.append(f"[{master_path.parent.name}] no returned sheets yet in {returned_dir}")
    if not masters or not longs:
        raise SystemExit("Nothing to merge: put the returned sheets into data/annotation/returned/ (or roundN/returned/).")
    master = pd.concat(masters, ignore_index=True)
    long = pd.concat(longs, ignore_index=True)

    unknown = sorted(set(long["pair_id"]) - set(master["pair_id"]))
    if unknown:
        problems.append(f"{len(unknown)} pair_ids are not in master_PRIVATE.csv (left out), e.g. {unknown[:3]}")
        long = long[long["pair_id"].isin(master["pair_id"])]
    dup = long.duplicated(["pair_id", "annotator"], keep="first")
    if dup.any():
        problems.append(f"{int(dup.sum())} duplicate rows (same person, same pair) - first one kept")
        long = long[~dup]
    # an annotator may only label pairs that were assigned to them
    assigned = master.set_index("pair_id")["annotators"].str.split(",")
    ok = [a in assigned[p] for p, a in zip(long["pair_id"], long["annotator"])]
    if not all(ok):
        problems.append(f"{ok.count(False)} labels are for pairs not assigned to that person (left out)")
        long = long[ok]

    # ---- who labelled what -------------------------------------------------------------
    n_expected = master["annotators"].str.split(",").str.len()
    n_got = long.groupby("pair_id").size().reindex(master["pair_id"]).fillna(0).astype(int).to_numpy()
    complete = n_got == n_expected.to_numpy()

    wide = long.sort_values("annotator").groupby("pair_id").agg(
        labels=("match", list), who=("annotator", list), unsure=("unsure", "max")
    )
    rows = []
    adjudicated = {}
    if args.adjudicated.exists():
        adj = pd.read_csv(args.adjudicated)
        adjudicated = dict(zip(adj["pair_id"], adj["match_final"].astype(int)))
    for pair_id, rec in wide.iterrows():
        labels = rec["labels"]
        m = master.loc[master["pair_id"] == pair_id].iloc[0]
        expected = len(str(m["annotators"]).split(","))
        if len(labels) < expected:
            continue  # second annotator has not returned yet
        agreed = len(set(labels)) == 1
        if agreed:
            final = labels[0]
        else:
            final = adjudicated.get(pair_id)
        rows.append({
            "pair_id": pair_id, "headline": m["headline"], "article_start": m["article_start"],
            "match_final": final, "n_annotators": len(labels), "agreed": agreed,
            "labels_by_annotator": ";".join(f"{w}={l}" for w, l in zip(rec["who"], labels)),
            "unsure": int(rec["unsure"]), "pool": m["pool"], "outlet": m.get("outlet", ""),
            "source": m.get("source", ""),
            "invalid_text": is_video_list(m["article"] if "article" in m and isinstance(m["article"], str) else m["article_start"]),
        })
    gold_all = pd.DataFrame(rows)
    # pairs whose "article" is only a list of video titles are scraping errors, not real pairs
    excluded = gold_all[gold_all["invalid_text"]]
    args.labels_out.mkdir(parents=True, exist_ok=True)
    excluded.drop(columns="invalid_text").to_csv(args.labels_out / "excluded_video_pages.csv", index=False, encoding="utf-8-sig")
    gold_all = gold_all[~gold_all["invalid_text"]].drop(columns="invalid_text").reset_index(drop=True)
    args.labels_out.mkdir(parents=True, exist_ok=True)
    args.tables_out.mkdir(parents=True, exist_ok=True)

    conflicts = gold_all[(~gold_all["agreed"]) & gold_all["match_final"].isna()]
    conflicts[["pair_id", "headline", "article_start", "labels_by_annotator"]].assign(
        match_final=""
    ).to_csv(args.labels_out / "conflicts.csv", index=False, encoding="utf-8-sig")
    gold = gold_all.dropna(subset=["match_final"]).copy()
    gold["match_final"] = gold["match_final"].astype(int)
    gold.to_csv(args.labels_out / "gold.csv", index=False, encoding="utf-8-sig")

    # ---- agreement -------------------------------------------------------------------
    dbl = long.groupby("pair_id").filter(lambda g: len(g) == 2).sort_values("annotator")
    pairs = dbl.groupby("pair_id")["match"].agg(a="first", b="last").reset_index(drop=True)
    stats = agreement(pairs)
    stats["n_excluded_video_pages"] = len(excluded)
    stats["n_labelled_pairs"] = len(gold_all)
    stats["n_gold_pairs"] = len(gold)
    stats["n_open_conflicts"] = len(conflicts)
    stats["share_unsure"] = round(float((gold_all["unsure"] > 0).mean()), 3) if len(gold_all) else 0
    pd.Series(stats, name="value").rename_axis("metric").to_csv(args.tables_out / "annotation_agreement.csv")

    # ---- console report ----------------------------------------------------------------
    print(f"Sheets read: {long['annotator'].nunique()} annotators, {len(long)} labels")
    print(f"Excluded because the text is a list of videos (scraping error): {len(excluded)} -> excluded_video_pages.csv")
    print(f"Pairs fully labelled: {len(gold_all)} of {len(master)} "
          f"(waiting for the rest: {len(master) - len(gold_all)})")
    for p in problems:
        print("  PROBLEM:", p)
    print("\nAgreement on double-annotated pairs:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    if len(pairs) >= 2:
        print("\nConfusion matrix (rows: annotator with lower ID, columns: the other), labels 1/2/3:")
        print(confusion_matrix(pairs["a"], pairs["b"], labels=[1, 2, 3]))
    print("\nFinal label distribution in gold.csv:")
    print(gold["match_final"].value_counts().sort_index().to_string() if len(gold) else "  (none)")
    print("\nLabels per annotator (a person who gives almost only one label is worth a look):")
    print(pd.crosstab(long["annotator"], long["match"]).to_string())
    if len(conflicts):
        print(f"\n{len(conflicts)} conflicts written to {args.labels_out / 'conflicts.csv'}: discuss them, then "
              f"save the decisions as data/labels/adjudicated.csv with columns pair_id,match_final and run this again.")
    print(f"\nWritten: {args.labels_out / 'gold.csv'}, {args.tables_out / 'annotation_agreement.csv'}")


if __name__ == "__main__":
    main()