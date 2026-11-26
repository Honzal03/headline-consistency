"""Models, built by name so that scripts can compare them in a loop.

Planned contents:
    build_model(name, cfg)   registry: "headline_only", "overlap_baseline", "feature_model"
    headline_only            control: sees only the headline, never the article
    overlap_baseline         thresholded similarity of headline and article
    feature_model            logistic regression / gradient boosting over the features
Every model: fit(df, y), predict_proba(df) -> probabilities of the three categories.
"""
