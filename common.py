"""Shared helpers: config, loading the NCC-G CSVs, label binarisation, feature list."""
import glob
import os
import re

import numpy as np
import pandas as pd
import yaml

LABEL_CANDIDATES = ["label", "Label", "LABEL", "class", "Class", "target", "Target", "y"]


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def scenario_id(fname, regex):
    stem = os.path.splitext(os.path.basename(fname))[0]
    m = re.search(regex, stem)
    if not m:
        raise ValueError(f"Cannot read a scenario number from '{fname}' with regex {regex}")
    return int(m.group(1))


def load_split(folder, cfg):
    """Read every CSV in `folder`, add a 'scenario' column from the file name."""
    files = sorted(glob.glob(os.path.join(folder, cfg["file_glob"])))
    flt = (cfg.get("file_filter") or "").lower()
    if flt:
        files = [f for f in files if flt in os.path.basename(f).lower()]
    if not files:
        raise FileNotFoundError(f"No files found in {folder} (glob={cfg['file_glob']}, filter='{flt}')")
    frames, seen = [], {}
    for f in files:
        sid = scenario_id(f, cfg["scenario_regex"])
        if sid in seen:
            raise ValueError(f"Scenario {sid} matched two files: {seen[sid]} and {f}. "
                             "Fix scenario_regex or file_filter in config.yaml.")
        seen[sid] = f
        df = pd.read_csv(f)
        df["scenario"] = sid
        frames.append(df)
    return pd.concat(frames, ignore_index=True), seen


def find_label_col(df, cfg):
    if cfg.get("label_col"):
        if cfg["label_col"] not in df.columns:
            raise KeyError(f"label_col '{cfg['label_col']}' not in columns: {list(df.columns)}")
        return cfg["label_col"]
    for c in LABEL_CANDIDATES:
        if c in df.columns:
            return c
    raise KeyError("Could not auto-detect the label column. Set label_col in config.yaml. "
                   f"Columns are: {list(df.columns)}")


def binarize(series, cfg):
    """1 = botnet, 0 = normal. Prints how it decided so you can verify."""
    pos = cfg.get("positive_values")
    if pos is not None:
        pos_set = {str(p).strip().lower() for p in pos}
        return series.astype(str).str.strip().str.lower().isin(pos_set).astype(int)
    if pd.api.types.is_numeric_dtype(series):
        return (series > 0).astype(int)          # assumes 0 = normal, anything else = botnet
    s = series.astype(str).str.strip().str.lower()
    return (~s.str.contains("normal|benign|background|legit")).astype(int)


def feature_columns(df, label_col, cfg):
    skip = {label_col, "scenario", "y"} | set(cfg.get("drop_cols") or [])
    num = [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
    non_num = [c for c in df.columns if c not in skip and c not in num]
    return num, non_num


def load_all(cfg):
    """Returns train, test (with 'scenario' and binary 'y'), label_col, feature list, non-numeric cols."""
    train, tr_files = load_split(cfg["train_dir"], cfg)
    test, te_files = load_split(cfg["test_dir"], cfg)
    label_col = find_label_col(train, cfg)
    for df in (train, test):
        df["y"] = binarize(df[label_col], cfg)
    feats, non_num = feature_columns(train, label_col, cfg)
    feats = [c for c in feats if c in test.columns]
    for df in (train, test):
        df[feats] = df[feats].replace([np.inf, -np.inf], np.nan)
    return train, test, label_col, feats, non_num, tr_files, te_files
