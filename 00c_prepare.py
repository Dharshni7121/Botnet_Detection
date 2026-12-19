import json
import os
import sys

import numpy as np
import pandas as pd

from common import load_all, load_config

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
addr = cfg["addr_col"]
out = cfg["prepared_dir"]
os.makedirs(out, exist_ok=True)

train, test, label_col, feats, non_num, _, _ = load_all(cfg)
tcol = cfg.get("time_col", "OutStartTime")
for df in (train, test):
    df["start_time"] = df[tcol].astype("float64")      
timelike = [c for c in feats if train[c].median() > 1e8]       
excluded = set(cfg.get("exclude_features") or [])
print("Columns that look like absolute timestamps:", timelike)
if set(timelike) - excluded:
    print("  WARNING: these look like timestamps but are NOT excluded:", sorted(set(timelike) - excluded),
          "-> add them to exclude_features in config.yaml")
feats = [c for c in feats if c not in excluded]
std_cols = [c for c in feats if c.startswith("Std")]

for df in (train, test):
    df["Std_missing"] = df[std_cols[0]].isna().astype("int8") if std_cols else 0
    if std_cols:
        df[std_cols] = df[std_cols].fillna(0)
final_feats = feats + ["Std_missing"]

# any NaN left in other columns? fill with 0 but tell the user
for name, df in (("train", train), ("test", test)):
    left = df[final_feats].isna().sum()
    left = left[left > 0]
    if len(left):
        print(f"WARNING: NaNs remain in {name}: {left.to_dict()} -> filling with 0")
        df[final_feats] = df[final_feats].fillna(0)

# integer ids, consistent across train and test
both = pd.concat([train[["scenario", addr]].assign(_s="train"), test[["scenario", addr]].assign(_s="test")],
                 ignore_index=True)
both["group_id"] = both.groupby(["scenario", addr], sort=False).ngroup().astype("int32")
both["host_id"] = both.groupby(addr, sort=False).ngroup().astype("int32")
n_tr = len(train)
train["group_id"], test["group_id"] = both.group_id.values[:n_tr], both.group_id.values[n_tr:]
train["host_id"], test["host_id"] = both.host_id.values[:n_tr], both.host_id.values[n_tr:]
del both

test["host_seen_in_train"] = test.host_id.isin(train.host_id.unique())            # Address seen in any train scenario
test["group_seen_in_train"] = test.group_id.isin(train.group_id.unique())         # same scenario + Address seen in train

keep_tr = final_feats + ["y", "scenario", "group_id", "host_id", "start_time"]
keep_te = keep_tr + ["host_seen_in_train", "group_seen_in_train"]
for df, keep, name in ((train, keep_tr, "train"), (test, keep_te, "test")):
    d = df[keep].copy()
    d[final_feats] = d[final_feats].astype("float32")
    d["y"] = d["y"].astype("int8")
    d["scenario"] = d["scenario"].astype("int8")
    d.to_parquet(os.path.join(out, f"{name}.parquet"), index=False)
    print(f"saved {name}.parquet  {d.shape}  ~{d.memory_usage(deep=True).sum() / 1e9:.2f} GB in RAM")
json.dump({"features": final_feats, "label": "y"}, open(os.path.join(out, "features.json"), "w"), indent=1)

print("\nTEST SET: seen vs unseen hosts")
rows = []
for flag in ["host_seen_in_train", "group_seen_in_train"]:
    g = test.groupby(flag)["y"].agg(rows="size", botnet="sum")
    g["botnet_%"] = (100 * g.botnet / g.rows).round(3)
    g.insert(0, "definition", flag)
    rows.append(g.reset_index().rename(columns={flag: "seen"}))
summary = pd.concat(rows)
print(summary.to_string(index=False))
summary.to_csv(os.path.join(cfg["out_dir"], "audit", "test_seen_vs_unseen_hosts.csv"), index=False) \
    if os.path.isdir(os.path.join(cfg["out_dir"], "audit")) else None
print("\nTIME-ORDERED VALIDATION CHECK (last 20% of each TRAIN scenario by start_time)")
train["_pct"] = train.groupby("scenario")["start_time"].rank(pct=True, method="first")
train["_val"] = train["_pct"] > 0.8
vt = train.groupby(["scenario", "_val"])["y"].agg(rows="size", botnet="sum").unstack("_val")
vt.columns = [f"{a}_{'val(last20%)' if b else 'fit(first80%)'}" for a, b in vt.columns]
print(vt.to_string())
vt.to_csv(os.path.join(cfg["out_dir"], "audit", "time_validation_counts.csv")) if os.path.isdir(os.path.join(cfg["out_dir"], "audit")) else None
print(f"\nfinal feature count: {len(final_feats)} (includes Std_missing)")
print("Upload the folder", out, "to Kaggle/Colab; scripts from day 2 read from it.")
