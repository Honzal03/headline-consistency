"""Scoring a single pair: the 'working project' entry point."""

from __future__ import annotations


def score_pair(headline: str, article: str) -> dict:
    """Return {"score": float, "category": int, "evidence": list[str]} for one pair."""
    raise NotImplementedError("Implemented after the models exist (see consistency/models.py).")
