"""Data: load Webis, clean, sample pairs, build annotation sheets, merge returned labels.

Planned contents:
    load_webis(instances, truth)       -> DataFrame (headline, article, article_start, truthClass, ...)
    sample_pairs(df, n, seed)          -> random + targeted sample
    build_sheets(picked, n_annotators) -> blind per-annotator CSVs + master_PRIVATE.csv
    merge_returned(sheets_dir, master) -> gold labels, conflicts, who agreed
(The working version of the sampling code is in scripts/01_make_annotation_sheets.py and can be
moved here once the pipeline is stable.)
"""
