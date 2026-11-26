"""Smoke test: the package imports and gold labels load."""

import pandas as pd

import consistency
from consistency.data import load_gold


def test_package_has_version():
    assert consistency.__version__


def test_load_gold_adds_binary_target(tmp_path):
    path = tmp_path / "gold.csv"
    pd.DataFrame({"pair_id": ["p0", "p1", "p2"], "headline": ["a b c d", "e f g h", "i j k l"],
                  "article_start": ["x", "y", "z"], "match_final": [1, 2, 3]}).to_csv(path, index=False)
    df = load_gold(path)
    assert df["y_mismatch"].tolist() == [0, 1, 1]
    assert (df["outlet"] == "unknown").all()


def test_is_video_list():
    from consistency.data import is_video_list

    junk = "- Young St. Jude Patient's NASCAR Design Hits the Track 05:54\n- Andy Taylor Dies at 65 00:48\n- Macy's Parade Postponed 02:28\n- Al Roker Tracks Forecast 02:56"
    article = "A federal judge on Tuesday denied bail to the former student.\nHe was arrested earlier this month.\nHis lawyer said they will appeal."
    assert is_video_list(junk)
    assert not is_video_list(article)
    assert not is_video_list("Short text with a time 10:30")