import argparse
import os

from common import load_config
from protocol import Results, load_prepared, run_experiment

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--frac", type=float, default=None)
ap.add_argument("--out_dir", default=None, help="write results here instead of config out_dir (e.g. results_v2)")
ap.add_argument("--models", nargs="+", default=None)
ap.add_argument("--seeds", nargs="+", type=int, default=None)
a = ap.parse_args()

cfg = load_config(a.config)
if a.out_dir:
    cfg["out_dir"] = a.out_dir
models = a.models or cfg["models"]
seeds = a.seeds or cfg["seeds"]
name = "results_dev.csv" if a.frac else "results.csv"
results = Results(os.path.join(cfg["out_dir"], name))
train, test, feats = load_prepared(cfg, a.frac)
print(f"train {train.shape}, test {test.shape}, {len(feats)} features, device={cfg.get('device', 'cpu')}")

for seed in seeds:
    print(f"seed {seed}")
    for m in models:
        run_experiment(train, test, feats, m, seed, cfg, results, frac=a.frac,
                       probs_dir=os.path.join(cfg["out_dir"], "probs"))
print("done ->", results.path)
