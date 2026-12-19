
import argparse
import json
import os
import time

import numpy as np
from sklearn.neighbors import NearestNeighbors

from common import load_config
from protocol import Results, load_prepared, run_experiment
from samplers import _standardise, make_sampler

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--frac", type=float, default=None)
ap.add_argument("--out_dir", default=None)
ap.add_argument("--models", nargs="+", default=None)
ap.add_argument("--seeds", nargs="+", type=int, default=None)
ap.add_argument("--samplers", nargs="+", default=None)
ap.add_argument("--probe", action="store_true")
ap.add_argument("--no_cw", action="store_true", help="skip the class-weighted XGBoost baseline")
a = ap.parse_args()
cfg = load_config(a.config)
if a.out_dir:
    cfg["out_dir"] = a.out_dir
shap_dir = os.path.join(cfg["out_dir"], "shap" + ("_dev" if a.frac else ""))
fset = cfg["final_feature_set"]
feats = json.load(open(os.path.join(shap_dir, "feature_sets.json")))[fset]
train, test, _ = load_prepared(cfg, a.frac)

if a.probe:
    X = train[feats].to_numpy(dtype="float32")
    y = train["y"].to_numpy()
    Xs = _standardise(X)
    t0 = time.time()
    nn = NearestNeighbors(n_neighbors=1, algorithm="kd_tree", n_jobs=cfg.get("nn_jobs", -1)).fit(Xs[y == 0])
    build = time.time() - t0
    q = Xs[y == 1][np.random.default_rng(0).choice(int(y.sum()), min(2000, int(y.sum())), replace=False)]
    t0 = time.time(); nn.kneighbors(q, n_neighbors=1); t1 = time.time() - t0
    t0 = time.time(); nn.kneighbors(q, n_neighbors=6); t6 = time.time() - t0
    nb = int(y.sum())
    print(f"tree build on {int((y == 0).sum()):,} normal rows: {build:.0f}s")
    print(f"{len(q)} queries: k=1 {t1:.1f}s, k=6 {t6:.1f}s")
    print(f"extrapolated to all {nb:,} botnet rows: k=1 ~{t1 * nb / len(q) / 60:.1f} min, k=6 ~{t6 * nb / len(q) / 60:.1f} min")
    print("each sampler needs this search for the early-80% data and for the full data (results are cached and reused across seeds and models).")
    raise SystemExit

results = Results(os.path.join(cfg["out_dir"], "results_dev.csv" if a.frac else "results.csv"))
models = a.models or cfg["resample_models"]
seeds = a.seeds or cfg["resample_seeds"]
samplers = a.samplers or cfg["resample_samplers"]
probs = os.path.join(cfg["out_dir"], "probs")
print(f"feature set {fset} ({len(feats)} features); ratio {cfg['resample_ratio']}; samplers {samplers}; models {models}; seeds {seeds}")

for seed in seeds:
    print(f"seed {seed}")
    for sname in samplers:
        sp = make_sampler(sname, cfg)
        for m in models:
            run_experiment(train, test, feats, m, seed, cfg, results, frac=a.frac, stage="resampling",
                           sampler=sp, sampler_name=sname, feature_set=fset, probs_dir=probs)
    if not a.no_cw:
        run_experiment(train, test, feats, "xgb_cw", seed, cfg, results, frac=a.frac, stage="resampling",
                       sampler=None, sampler_name="none", feature_set=fset, probs_dir=probs)
print("done ->", results.path)
print("next: python summarize.py --stage resampling --file", results.path)
