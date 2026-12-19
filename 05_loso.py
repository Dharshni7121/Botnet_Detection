
import argparse
import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb

from common import load_config
from protocol import Results, load_prepared, make_model, run_experiment, time_split
from samplers import make_sampler

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--out_dir", default="results_v2")
ap.add_argument("--frac", type=float, default=None)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--k", type=int, default=20)
a = ap.parse_args()
cfg = load_config(a.config)
cfg["out_dir"] = a.out_dir
cfg["save_probs"] = False
tag = "_dev" if a.frac else ""
CONFIGS = [("xgb", "none"), ("xgb_cw", "none"), ("xgb", "ros")]

train, test, feats = load_prepared(cfg, a.frac)
results = Results(os.path.join(a.out_dir, f"loso{tag}.csv"))
rank_path = os.path.join(a.out_dir, f"loso_features{tag}.json")
ranked = json.load(open(rank_path)) if os.path.exists(rank_path) else {}
info = []

for s in sorted(int(v) for v in test.scenario.unique()):
    tr = train[train.scenario != s].reset_index(drop=True)
    te = test[test.scenario == s].reset_index(drop=True)
    n_bot = int(te.y.sum())
    if n_bot == 0:
        print(f"scenario {s}: no botnet rows in held-out test data, skipped")
        continue
    bot_hosts = te.loc[te.y == 1, "host_id"]
    seen = float(bot_hosts.isin(tr.host_id.unique()).mean())
    info.append(dict(scenario=s, test_botnet_rows=n_bot, botnet_rows_from_seen_hosts=round(seen, 3)))
    print(f"\nheld-out scenario {s}: {n_bot} botnet rows, {seen:.0%} from hosts also in the fold's training data")

    key = f"{s}|k{a.k}|seed{a.seed}"
    if key not in ranked:
        fit_m, _ = time_split(tr, cfg["val_frac"])
        X = tr.loc[fit_m, feats].to_numpy(dtype="float32")
        y = tr.loc[fit_m, "y"].to_numpy()
        model = make_model("xgb", cfg, a.seed, y).fit(X, y)
        rng = np.random.default_rng(a.seed)
        n = cfg.get("shap_n_per_class", 20000)
        idx = np.concatenate([rng.choice(np.flatnonzero(y == c), min(n, int((y == c).sum())), replace=False)
                              for c in (1, 0)])
        contrib = model.get_booster().predict(xgb.DMatrix(X[idx]), pred_contribs=True)[:, :-1]
        order = np.argsort(-np.abs(contrib).mean(axis=0))[:a.k]
        ranked[key] = [feats[i] for i in order]
        json.dump(ranked, open(rank_path, "w"), indent=1)
        del X, y, model

    for name, sname in CONFIGS:
        sampler = None if sname == "none" else make_sampler(sname, cfg)
        run_experiment(tr, te, ranked[key], name, a.seed, cfg, results, frac=a.frac, stage=f"loso{s}",
                       sampler=sampler, sampler_name=sname, feature_set=f"fold_shap{a.k}")

# ---- per-scenario table, LOSO vs pooled split ----
loso = pd.read_csv(results.scn_path)
loso = loso[(loso.thr_type == "val_tuned") & (loso.seed == a.seed)]
pooled = pd.read_csv(os.path.join(a.out_dir, "results_by_scenario.csv"))
pooled = pooled[(pooled.thr_type == "val_tuned") & (pooled.seed == a.seed) & (pooled.feature_set == f"shap{a.k}")]


def scores(d):
    g = d.groupby(["model", "sampler", "scenario"])[["tp", "fp", "fn"]].sum()
    g["precision"] = g.tp / (g.tp + g.fp).clip(lower=1)
    g["recall"] = g.tp / (g.tp + g.fn).clip(lower=1)
    g["f1"] = 2 * g.tp / (2 * g.tp + g.fp + g.fn).clip(lower=1)
    return g[["precision", "recall", "f1"]]


tab = scores(loso).join(scores(pooled), lsuffix="_loso", rsuffix="_pooled").reset_index()
tab = tab.merge(pd.DataFrame(info), on="scenario")
tab["f1_drop"] = tab.f1_pooled - tab.f1_loso
tab.round(4).to_csv(os.path.join(a.out_dir, f"loso_table{tag}.csv"), index=False)
print("\n" + tab.round(3).to_string(index=False))
big = tab[tab.test_botnet_rows >= (1 if a.frac else 100)]
print("\nMEAN over scenarios with >= 100 test botnet rows:")
print(big.groupby(["model", "sampler"])[["f1_pooled", "f1_loso", "f1_drop", "recall_loso", "precision_loso"]]
      .mean().round(3).to_string())
