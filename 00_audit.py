import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from common import load_all, load_config

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
out = os.path.join(cfg["out_dir"], "audit")
os.makedirs(out, exist_ok=True)

train, test, label_col, feats, non_num, tr_files, te_files = load_all(cfg)

print("=" * 70, "\n1. FILES -> SCENARIO (check this mapping by eye!)")
for name, files in (("train", tr_files), ("test", te_files)):
    for sid, f in sorted(files.items()):
        print(f"  {name:5s} scenario {sid:2d}  <-  {os.path.basename(f)}")
tr_ids, te_ids = sorted(tr_files), sorted(te_files)
print(f"  train scenarios ({len(tr_ids)}): {tr_ids}")
print(f"  test  scenarios ({len(te_ids)}): {te_ids}")
print(f"  in test but NOT in train (unseen scenarios): {sorted(set(te_ids) - set(tr_ids))}")

print("=" * 70, "\n2. SHAPES AND COLUMNS")
print(f"  train {train.shape}, test {test.shape}")
only_tr = set(train.columns) - set(test.columns) - {"y"}
only_te = set(test.columns) - set(train.columns) - {"y"}
print(f"  columns only in train: {sorted(only_tr)}\n  columns only in test: {sorted(only_te)}")
print(f"  label column: '{label_col}'")
print(f"  label values (train): {train[label_col].value_counts(dropna=False).to_dict()}")
print(f"  label values (test):  {test[label_col].value_counts(dropna=False).to_dict()}")
print(f"  -> binary y: train botnet share {train.y.mean():.4%}, test botnet share {test.y.mean():.4%}")
print(f"  numeric features used: {len(feats)}")
print(f"  NON-numeric columns (excluded; look for IDs/IPs): {non_num}")
pd.Series(feats, name="feature").to_csv(f"{out}/feature_list.csv", index=False)

print("=" * 70, "\n3. CLASS COUNTS PER SCENARIO")
rows = []
for name, df in (("train", train), ("test", test)):
    g = df.groupby("scenario")["y"].agg(rows="size", botnet="sum").reset_index()
    g["normal"] = g["rows"] - g["botnet"]
    g["botnet_%"] = (100 * g["botnet"] / g["rows"]).round(3)
    g.insert(0, "split", name)
    rows.append(g)
counts = pd.concat(rows)
counts.to_csv(f"{out}/class_counts_per_scenario.csv", index=False)
print(counts.to_string(index=False))
zero = counts[counts.botnet == 0]
if len(zero):
    print("  WARNING: scenarios with zero botnet rows (cannot be scored for recall/F1):")
    print(zero[["split", "scenario"]].to_string(index=False))

print("=" * 70, "\n4. MISSING / INFINITE / CONSTANT / ID-LIKE COLUMNS")
miss = pd.DataFrame({"train_missing": train[feats].isna().sum(), "test_missing": test[feats].isna().sum()})
miss = miss[(miss.train_missing > 0) | (miss.test_missing > 0)]
print("  columns with missing values (incl. inf):\n", miss.to_string() if len(miss) else "  none")
const = [c for c in feats if train[c].nunique(dropna=False) <= 1]
print(f"  constant columns in train: {const}")
idlike = [c for c in feats if train[c].nunique() / len(train) > 0.95]
print(f"  columns with >95% unique values (possible identifiers/time stamps): {idlike}")

print("=" * 70, "\n5. DUPLICATES AND TRAIN/TEST OVERLAP (feature values only)")
def row_hash(df):
    return pd.util.hash_pandas_object(df[feats].round(6).fillna(-9e9), index=False)
htr, hte = row_hash(train), row_hash(test)
print(f"  duplicate rows inside train: {htr.duplicated().sum()} ({htr.duplicated().mean():.2%})")
print(f"  duplicate rows inside test:  {hte.duplicated().sum()} ({hte.duplicated().mean():.2%})")
ov = hte.isin(set(htr))
print(f"  test rows whose exact feature vector also appears in train: {ov.sum()} ({ov.mean():.2%})")
if ov.any():
    lab = train.assign(h=htr).groupby("h")["y"].agg(["min", "max"])
    m = test.assign(h=hte)[ov].merge(lab, left_on="h", right_index=True)
    conflict = ((m.y < m["min"]) | (m.y > m["max"])).sum()
    print(f"    ...of which the label differs from train: {conflict}")
    test.loc[ov, ["scenario", "y"]].value_counts().to_csv(f"{out}/overlap_rows_by_scenario.csv")
    print("    (details: overlap_rows_by_scenario.csv)")

print("=" * 70, "\n6. LEAKAGE PROBE (stratified split of TRAIN only; test untouched)")
def fit_eval(cols, seed=0):
    Xtr, Xva, ytr, yva = train_test_split(train[cols], train.y, test_size=cfg["val_size"],
                                          stratify=train.y, random_state=seed)
    m = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist",
                      n_jobs=-1, random_state=seed, eval_metric="logloss")
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xva)[:, 1]
    yh = (p >= 0.5).astype(int)
    return dict(precision=precision_score(yva, yh, zero_division=0), recall=recall_score(yva, yh),
                f1=f1_score(yva, yh), pr_auc=average_precision_score(yva, p)), m
res = {}
res["all features"], full_model = fit_eval(feats)
for s in cfg.get("suspect_features") or []:
    if s in feats:
        res[f"without {s}"], _ = fit_eval([c for c in feats if c != s])
    else:
        print(f"  (suspect feature '{s}' not found in columns)")
probe = pd.DataFrame(res).T.round(4)
print(probe.to_string())
probe.to_csv(f"{out}/leakage_probe.csv")
print("  A big drop when a feature is removed means the model leans on it: investigate before trusting it.")
imp = pd.Series(full_model.feature_importances_, index=feats).sort_values(ascending=False)
print("\n  XGBoost gain importance, top 10 (quick look only; SHAP comes on day 3):")
print(imp.head(10).round(4).to_string())
imp.to_csv(f"{out}/quick_importance.csv")

print("=" * 70, f"\nDone. Files saved in {out}/")
