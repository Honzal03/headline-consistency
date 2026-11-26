import numpy as np
import pandas as pd

from consistency.evaluation import bootstrap_ci, binary_metrics, cross_val_oof, ordinal_summary, paired_bootstrap_diff, pr_auc
from consistency.models import build_model


def test_perfect_scores_give_perfect_metrics():
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0])
    p = y * 0.9 + 0.05
    m = binary_metrics(y, p)
    assert m["pr_auc"] == 1.0 and m["roc_auc"] == 1.0 and m["f1"] == 1.0


def test_bootstrap_interval_contains_point_estimate_and_is_ordered():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(y * 0.3 + rng.random(200) * 0.7, 0, 1)
    lo, hi = bootstrap_ci(y, p, pr_auc, n_boot=200)
    assert lo < pr_auc(y, p) < hi


def test_paired_difference_is_positive_for_better_model():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    good = np.clip(y * 0.6 + rng.random(300) * 0.4, 0, 1)
    bad = rng.random(300)
    res = paired_bootstrap_diff(y, good, bad, n_boot=200)
    assert res["diff"] > 0 and res["lo"] > 0


def test_ordinal_summary_orders_classes():
    label3 = np.array([1, 1, 1, 2, 2, 3, 3])
    p = np.array([0.1, 0.2, 0.1, 0.6, 0.5, 0.9, 0.8])
    out = ordinal_summary(p, label3)
    assert out["spearman_vs_3class"] > 0.8
    assert out["mean_score_class1"] > out["mean_score_class2"] > out["mean_score_class3"]


def test_cross_val_oof_covers_every_row_and_model_runs():
    texts = ["Council approves new bus plan", "Mayor resigns after scandal over budget"] * 30
    arts = ["The council approved a new bus plan on Tuesday. Twelve lines will be added.",
            "The mayor defended the budget on Tuesday. He said no cuts are planned."] * 30
    X = pd.DataFrame({"headline": texts, "article_start": arts})
    y = np.array([0, 1] * 30)
    oof = cross_val_oof(lambda: build_model("pair_features"), X, y, n_splits=3, n_repeats=1)
    assert oof.shape == (60,) and (oof > 0).all()


def test_within_group_auc_ignores_group_base_rates():
    from consistency.evaluation import within_group_auc

    rng = np.random.default_rng(3)
    groups = np.array(["a"] * 100 + ["b"] * 100)
    y = np.concatenate([rng.random(100) < 0.4, rng.random(100) < 0.05]).astype(int)
    p_group_only = np.where(groups == "a", 0.8, 0.2) + rng.random(200) * 0.01  # knows the outlet, nothing else
    p_real = y * 0.5 + rng.random(200) * 0.5
    assert within_group_auc(y, p_group_only, groups) < 0.65  # outlet knowledge is worthless within an outlet
    assert within_group_auc(y, p_real, groups) > 0.8
