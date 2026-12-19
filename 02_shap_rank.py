
import argparse
import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.feature_selection import mutual_info_classif

from common import load_config
from protocol import load_prepared, make_model, time_split

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--frac", type=float, default=None)
a = ap.parse_args()
cfg = load_config(a.config)
out = os.path.join(cfg["out_dir"], "shap" + ("_dev" if a.frac else ""))
os.makedirs(out, exist_ok=True)

train, _, feats = load_prepared(cfg, a.frac)
fit_m, _ = time_split(train, cfg["val_frac"])
X = train.loc[fit_m, feats].to_numpy(dtype="float32")
y = train.loc[fit_m, "y"].to_numpy()
print(f"ranking on fit part: {X.shape}, botnet rows {int(y.sum()):,}")

model = make_model("xgb", cfg, 0, y).fit(X, y)           # same XGBoost settings as the experiments

rng = np.random.default_rng(0)
n = cfg.get("shap_n_per_class", 20000)
pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
idx = np.concatenate([rng.choice(pos, min(n, len(pos)), replace=False),
                      rng.choice(neg, min(n, len(neg)), replace=False)])
ys = y[idx]

# TreeSHAP via XGBoost's own exact implementation (pred_contribs); last column is the bias term
contrib = model.get_booster().predict(xgb.DMatrix(X[idx]), pred_contribs=True)[:, :-1]
shap_all = np.abs(contrib).mean(axis=0)
shap_bot = np.abs(contrib[ys == 1]).mean(axis=0)

gain = model.get_booster().get_score(importance_type="gain")
gain = np.array([gain.get(f"f{i}", 0.0) for i in range(len(feats))])
mi = mutual_info_classif(X[idx], ys, random_state=0)

rk = pd.DataFrame({"feature": feats, "mean_abs_shap": shap_all, "mean_abs_shap_botnet_rows": shap_bot,
                   "gain": gain, "mutual_info": mi})
rk["rank_shap"] = rk.mean_abs_shap.rank(ascending=False).astype(int)
rk["rank_gain"] = rk.gain.rank(ascending=False).astype(int)
rk["rank_mi"] = rk.mutual_info.rank(ascending=False).astype(int)
rk = rk.sort_values("rank_shap")
rk.to_csv(os.path.join(out, "ranking.csv"), index=False)
print(rk.round(4).head(15).to_string(index=False))

sets = {}
for k in cfg["feature_ks"]:
    sets[f"shap{k}"] = rk.feature.head(min(k, len(feats))).tolist()
k = cfg.get("other_selector_k", 6)
sets[f"gain{k}"] = rk.sort_values("rank_gain").feature.head(k).tolist()
sets[f"mi{k}"] = rk.sort_values("rank_mi").feature.head(k).tolist()
mg = [f for f in cfg.get("magnet_features", []) if f in feats]
if len(mg) == len(cfg.get("magnet_features", [])) and mg:
    sets["magnet6"] = mg
else:
    print("note: some MAGNET-Bot features are missing from your columns; 'magnet6' set skipped")
json.dump(sets, open(os.path.join(out, "feature_sets.json"), "w"), indent=1)
print("\nfeature sets:")
for name, fs in sets.items():
    print(f"  {name}: {fs}")
print("\noverlap of shap6 with magnet6:", sorted(set(sets.get('shap6', [])) & set(sets.get('magnet6', []))))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top = rk.head(15).iloc[::-1]
    plt.figure(figsize=(6, 5))
    plt.barh(top.feature, top.mean_abs_shap, color="#4C72B0")
    plt.xlabel("mean |SHAP value| (class-balanced sample, first 80% of training)")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "shap_bar.png"), dpi=200)
except ImportError:
    print("matplotlib not installed: skipped the bar plot")
print("saved in", out)
