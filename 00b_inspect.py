import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from xgboost import XGBClassifier

from common import load_all, load_config

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
out = os.path.join(cfg["out_dir"], "audit")
os.makedirs(out, exist_ok=True)
train, test, label_col, feats, non_num, _, _ = load_all(cfg)

print("=" * 70, "\nA. IDENTIFIER-LIKE (non-numeric) COLUMNS")
for c in non_num:
    per = train.groupby(c).size()
    print(f"\n  [{c}] unique in train: {per.size:,} | rows per value: median {per.median():.0f}, max {per.max():,}")
    print(f"      examples: {train[c].dropna().astype(str).unique()[:5].tolist()}")
    # does the same (scenario, value) appear in both train and test?
    tp = train[["scenario", c]].drop_duplicates()
    ep = test[["scenario", c]].drop_duplicates()
    shared = ep.merge(tp, on=["scenario", c]).shape[0]
    print(f"      test (scenario,{c}) pairs also present in train: {shared:,} of {len(ep):,} ({shared / max(len(ep),1):.2%})")
    gl = set(test[c].dropna().unique()) & set(train[c].dropna().unique())
    print(f"      test {c} values (ignoring scenario) also in train: {len(gl):,} of {test[c].nunique():,}")

print("=" * 70, "\nB. WHERE ARE THE NaNs? (Std* columns)")
std_cols = [c for c in feats if c.startswith("Std")]
if std_cols:
    nan_mask = train[std_cols[0]].isna()
    print(f"  NaN share in {std_cols[0]}: {nan_mask.mean():.2%}")
    print(f"  all Std* columns NaN together? {(train[std_cols].isna().all(axis=1) == train[std_cols].isna().any(axis=1)).all()}")
    print(f"  botnet rate where NaN: {train.y[nan_mask].mean():.3%} | where not NaN: {train.y[~nan_mask].mean():.3%}")
    for c in [c for c in ["OutDegree", "SumDiff", "SumDur"] if c in feats]:
        print(f"  {c}: NaN rows -> {train.loc[nan_mask, c].describe()[['min','50%','max']].round(3).to_dict()} | "
              f"non-NaN rows -> {train.loc[~nan_mask, c].describe()[['min','50%','max']].round(3).to_dict()}")

print("=" * 70, "\nC. ProtoUniqueCount BY CLASS AND SCENARIO")
if "ProtoUniqueCount" in feats:
    print(train.groupby("y")["ProtoUniqueCount"].describe().round(3).to_string())
    pv = train.pivot_table(index="scenario", columns="y", values="ProtoUniqueCount", aggfunc="mean").round(3)
    pv.columns = ["mean_normal", "mean_botnet"]
    print(pv.to_string())
    pv.to_csv(f"{out}/protouniquecount_by_scenario.csv")

print("=" * 70, "\nD. RANDOM vs GROUPED VALIDATION (is a random row split too optimistic?)")
n = cfg.get("probe_rows")
d = train.sample(n=min(n, len(train)), random_state=0) if n else train
X_all = d[feats].astype("float32")

def fit_score(cols, tr_idx, va_idx):
    m = XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1, tree_method="hist",
                      n_jobs=-1, random_state=0, eval_metric="logloss")
    m.fit(X_all.iloc[tr_idx][cols], d.y.iloc[tr_idx])
    p = m.predict_proba(X_all.iloc[va_idx][cols])[:, 1]
    yv = d.y.iloc[va_idx]
    return f1_score(yv, p >= 0.5), average_precision_score(yv, p)

idx = np.arange(len(d))
rand_tr, rand_va = train_test_split(idx, test_size=cfg["val_size"], stratify=d.y, random_state=0)
group_cols = [cfg["group_col"]] if cfg.get("group_col") else non_num
rows = []
for gc in group_cols:
    groups = d["scenario"].astype(str) + "_" + d[gc].astype(str)
    gss = GroupShuffleSplit(n_splits=1, test_size=cfg["val_size"], random_state=0)
    g_tr, g_va = next(gss.split(idx, d.y, groups))
    print(f"  grouped by {gc}: validation botnet rows = {int(d.y.iloc[g_va].sum()):,}")
    for name, cols in [("all features", feats),
                       ("without OutStartTime", [c for c in feats if c != "OutStartTime"]),
                       ("without ProtoUniqueCount", [c for c in feats if c != "ProtoUniqueCount"])]:
        if len(cols) == len(feats) and name != "all features":
            continue
        f1r, apr = fit_score(cols, rand_tr, rand_va)
        f1g, apg = fit_score(cols, g_tr, g_va)
        rows.append(dict(group_col=gc, features=name, f1_random=f1r, prauc_random=apr, f1_grouped=f1g, prauc_grouped=apg))
res = pd.DataFrame(rows).round(4)
print(res.to_string(index=False))
res.to_csv(f"{out}/random_vs_grouped.csv", index=False)
print("  If grouped scores are clearly lower than random scores, random splits leak (same host/group on both sides).")
print("=" * 70, f"\nDone. Files saved in {out}/")
