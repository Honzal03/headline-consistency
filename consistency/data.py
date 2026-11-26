"""Data helpers: load the merged gold labels."""

from __future__ import annotations

from pathlib import Path

import re

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def load_gold(path: Path | str | None = None) -> pd.DataFrame:
    """Read data/labels/gold.csv (written by scripts/02_merge_annotations.py).

    Adds `y_mismatch` = 1 when the final label is 2 or 3 ("does not match"), else 0.
    """
    path = Path(path) if path else ROOT / "data" / "labels" / "gold.csv"
    df = pd.read_csv(path)
    df = df.dropna(subset=["match_final", "headline", "article_start"]).reset_index(drop=True)
    df["match_final"] = df["match_final"].astype(int)
    df["y_mismatch"] = (df["match_final"] > 1).astype(int)
    for col in ("outlet", "pool"):
        if col not in df.columns:
            df[col] = "unknown"
        df[col] = df[col].fillna("unknown")
    return df


_VIDEO_LINE_RE = re.compile(r"\d{1,2}:\d{2}\s*$")


def is_video_list(text: str) -> bool:
    """True if the extracted text is a list of video titles (lines ending with a duration such as 02:21)
    and not an article. This is what the scraper gets from video pages of some outlets (NBC)."""
    lines = [ln.strip() for ln in str(text).split("\n") if ln.strip()]
    if len(lines) < 3:
        return False
    n_video = sum(bool(_VIDEO_LINE_RE.search(ln)) for ln in lines)
    return n_video >= 3 and n_video / len(lines) >= 0.5