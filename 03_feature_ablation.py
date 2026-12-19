
import argparse
import json
import os

import pandas as pd

from common import load_config
from protocol import Results, load_prepared, run_experiment

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--frac", type=float, default=None)
ap.add_argument("--out_dir", default=None, help="write results here instead of config out_dir (e.g. results_v2)")
ap.add_argument("--models", nargs="+", default=None)
ap.add_argument("--seeds", nargs="+", type=int, default=None)
ap.add_argument("--sets", nargs="+", default=None, help="subset of feature-set names to run")
a = ap.parse_args()
cfg = load_config(a.config)
if a.out_dir:
    cfg["out_dir"] = a.out_dir
shap_dir = os.path.join(cfg["out_dir"], "shap" + ("_dev" if a.frac else ""))
sets = json.load(open(os.path.join(shap_dir, "feature_sets.json")))
if a.sets:
    missing = [k for k in a.sets if k not in sets]
    if missing:
        raise SystemExit(f"Feature set(s) {missing} not found in {shap_dir}/feature_sets.json. "
                         f"Available: {list(sets)}. Add them to that file first (see the snippet), then rerun.")
    sets = {k: v for k, v in sets.items() if k in a.sets}
models = a.models or cfg["ablation_models"]
seeds = a.seeds or cfg["ablation_seeds"]
results = Results(os.path.join(cfg["out_dir"], "results_dev.csv" if a.frac else "results.csv"))
train, test, _ = load_prepared(cfg, a.frac)

for name, fs in sets.items():
    print(f"feature set {name} ({len(fs)} features): {fs}")
    for seed in seeds:
        for m in models:
            run_experiment(train, test, fs, m, seed, cfg, results, frac=a.frac, stage="ablation", feature_set=name)

print("\nDone. Now run:  python summarize.py --stage ablation --file", results.path)
print("Select the feature set by val_f1 (validation); pr_auc and the f1@ columns are for reporting.")
