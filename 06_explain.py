
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from common import load_config
from protocol import load_prepared, make_model
from samplers import make_sampler

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--out_dir", default="results_v2")
ap.add_argument("--frac", type=float, default=None)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n_per_class", type=int, default=5000)
a = ap.parse_args()
cfg = load_config(a.config)
cfg["out_dir"] = a.out_dir
out = os.path.join(a.out_dir, "explain" + ("_dev" if a.frac else ""))
os.makedirs(out, exist_ok=True)

feats = json.load(open(os.path.join(a.out_dir, "shap", "feature_sets.json")))["shap20"]
res = pd.read_csv(os.path.join(a.out_dir, "results.csv"))
row = res[(res.key == f"resampling|xgb|ros|shap20|{a.seed}|None") & (res.thr_type == "val_tuned")]
thr = float(row.threshold.iloc[0])

train, test, _ = load_prepared(cfg, a.frac)
X, y = make_sampler("ros", cfg)(train[feats].to_numpy(dtype="float32"), train.y.to_numpy(), a.seed)
model = make_model("xgb", cfg, a.seed, y).fit(X, y)
del X, y, train

Xt = test[feats].to_numpy(dtype="float32")
yt = test.y.to_numpy()
p = model.predict_proba(Xt)[:, 1]


def contribs(rows):
    c = model.get_booster().predict(xgb.DMatrix(Xt[rows]), pred_contribs=True)
    return c[:, :-1], c[:, -1]


rng = np.random.default_rng(a.seed)
idx = np.concatenate([rng.choice(np.flatnonzero(yt == c), min(a.n_per_class, int((yt == c).sum())), replace=False)
                      for c in (1, 0)])
sv, _ = contribs(idx)
Xs = pd.DataFrame(Xt[idx], columns=feats)


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(out, name), dpi=300, bbox_inches="tight")
    plt.close("all")


shap.summary_plot(sv, Xs, show=False, max_display=15)
save("1_beeswarm.png")
shap.summary_plot(sv, Xs, plot_type="bar", show=False, max_display=15)
save("2_bar.png")

mean_abs = np.abs(sv).mean(axis=0)
order = np.argsort(-mean_abs)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, i in zip(axes, order[:3]):
    ax.scatter(Xs.iloc[:, i], sv[:, i], c=yt[idx], cmap="coolwarm", s=4, alpha=0.4)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xscale("symlog")
    ax.set_xlabel(feats[i] + " (symlog; red = botnet)")
    ax.set_ylabel("SHAP value (log-odds)")
save("3_dependence.png")

yh = p >= thr
for label, mask in [("4_detected_bot", (yt == 1) & yh), ("5_missed_bot", (yt == 1) & ~yh)]:
    cand = np.flatnonzero(mask)
    if len(cand) == 0:
        print("no example for", label)
        continue
    i = cand[np.argsort(p[cand])[len(cand) // 2]]          # the median-score case, not a hand-picked one
    c, base = contribs([i])
    top = np.argsort(-np.abs(c[0]))[:10][::-1]
    plt.figure(figsize=(7, 4))
    plt.barh([f"{feats[j]} = {Xt[i, j]:.4g}" for j in top], c[0][top],
             color=["#c44e52" if v > 0 else "#4c72b0" for v in c[0][top]])
    plt.axvline(0, color="grey", lw=0.8)
    plt.xlabel("SHAP value (log-odds); positive pushes towards botnet")
    plt.title(f"score {p[i]:.3f}, threshold {thr:.3f}, scenario {int(test.scenario.iloc[i])}; top 10 features")
    save(label + ".png")

rows = []
for i in order[:8]:
    v = Xs.iloc[:, i]
    hi, lo = v > v.median(), v <= v.median()
    rows.append(dict(feature=feats[i], mean_abs_shap=mean_abs[i],
                     mean_shap_above_median=sv[hi.to_numpy(), i].mean() if hi.any() else np.nan,
                     mean_shap_below_median=sv[lo.to_numpy(), i].mean() if lo.any() else np.nan,
                     median_botnet=v[yt[idx] == 1].median(), median_normal=v[yt[idx] == 0].median()))
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(out, "feature_directions.csv"), index=False)
print(tab.round(3).to_string(index=False))
print(f"sample explained: {int((yt[idx] == 1).sum())} botnet + {int((yt[idx] == 0).sum())} normal test rows; saved in {out}")
