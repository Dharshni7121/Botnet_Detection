
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

COLUMNS = ["key", "stage", "model", "sampler", "feature_set", "seed", "frac", "thr_type", "threshold",
           "val_f1_at_thr", "accuracy", "precision", "recall", "f1", "mcc", "pr_auc",
           "tp", "fp", "fn", "tn", "n_features", "fit_seconds"]


def load_prepared(cfg, frac=None):
    d = cfg["prepared_dir"]
    feats = json.load(open(os.path.join(d, "features.json")))["features"]
    train = pd.read_parquet(os.path.join(d, "train.parquet"))
    test = pd.read_parquet(os.path.join(d, "test.parquet"))
    if frac and frac < 1:                                   # quick dev runs only
        train = train.sample(frac=frac, random_state=0).sort_index().reset_index(drop=True)
        test = test.sample(frac=frac, random_state=0).sort_index().reset_index(drop=True)
    return train, test, feats


def time_split(train, val_frac):
    """Boolean masks (fit, val): last val_frac of every scenario by start_time is validation."""
    pct = train.groupby("scenario")["start_time"].rank(pct=True, method="first").to_numpy()
    is_val = pct > (1 - val_frac)
    return ~is_val, is_val


def best_threshold(y, p):
    """Threshold that maximises botnet-class F1 on the validation data."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i]), float(f1[i])


def confusion(y, p, thr):
    yh = p >= thr
    tp = int((yh & (y == 1)).sum()); fp = int((yh & (y == 0)).sum())
    fn = int((~yh & (y == 1)).sum()); tn = int((~yh & (y == 0)).sum())
    return tp, fp, fn, tn


def metrics_from_counts(tp, fp, fn, tn):
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    return dict(accuracy=(tp + tn) / (tp + fp + fn + tn), precision=prec, recall=rec, f1=f1, mcc=mcc)


def make_model(name, cfg, seed, y_fit):
    P = cfg.get("params", {})
    if name in ("xgb", "xgb_cw"):
        kw = dict(P.get("xgb", {}))
        if name == "xgb_cw":
            kw["scale_pos_weight"] = float((y_fit == 0).sum() / max((y_fit == 1).sum(), 1))
        return XGBClassifier(**kw, tree_method="hist", device=cfg.get("device", "cpu"),
                             n_jobs=-1, random_state=seed, eval_metric="logloss")
    if name == "rf":
        return RandomForestClassifier(**P.get("rf", {}), n_jobs=-1, random_state=seed)
    if name == "dt":
        return DecisionTreeClassifier(**P.get("dt", {}), random_state=seed)
    raise ValueError(f"unknown model '{name}'")


class Results:
    """Append-only CSV so a crashed/disconnected run can resume without redoing finished runs."""
    def __init__(self, path):
        self.path = path
        self.scn_path = path.replace(".csv", "_by_scenario.csv")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.keys = set(pd.read_csv(path, usecols=["key"])["key"]) if os.path.exists(path) else set()

    def done(self, key):
        return key in self.keys

    def append(self, rows, scn_rows):
        pd.DataFrame(rows, columns=COLUMNS).to_csv(self.path, mode="a", index=False,
                                                   header=not os.path.exists(self.path))
        pd.DataFrame(scn_rows).to_csv(self.scn_path, mode="a", index=False,
                                      header=not os.path.exists(self.scn_path))
        self.keys.update(r["key"] for r in rows)


def prior_threshold(y, p, pi_train):
    """F1-optimal threshold after re-weighting validation negatives so the class ratio equals the TRAINING prevalence.
    Removes the effect of the validation slice having a different botnet share than the data the model was built for."""
    n_pos, n_neg = (y == 1).sum(), (y == 0).sum()
    w = np.where(y == 1, 1.0, (n_pos / n_neg) * ((1 - pi_train) / pi_train))
    prec, rec, thr = precision_recall_curve(y, p, sample_weight=w)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i]), float(f1[i])


def run_experiment(train, test, feats, model_name, seed, cfg, results, frac=None,
                   stage="baseline", sampler=None, sampler_name="none", feature_set="all", probs_dir=None):
    """sampler: optional function (X, y, seed) -> (X_res, y_res); applied to training data only.

    Rows written per run (thr_type):
      val_tuned / default_0.5 / val_prior : final model (refit on all training data), threshold tuned on validation /
                                            fixed 0.5 / tuned on validation after prior (prevalence) correction
      A_val_tuned / A_default_0.5         : the early-80% model that chose the threshold, scored on test (diagnostic:
                                            separates 'threshold mismatch from refitting' from other causes)
    """
    key = f"{stage}|{model_name}|{sampler_name}|{feature_set}|{seed}|{frac}"
    if results.done(key):
        print(f"  skip (already done): {key}")
        return
    t0 = time.time()
    fit_m, val_m = time_split(train, cfg["val_frac"])
    X = train[feats].to_numpy(dtype="float32")
    y = train["y"].to_numpy()
    Xf, yf, Xv, yv = X[fit_m], y[fit_m], X[val_m], y[val_m]
    Xt = test[feats].to_numpy(dtype="float32")
    yt = test["y"].to_numpy()
    first_seed = seed == cfg["seeds"][0]

    # 1) fit on the early part (Model A), choose thresholds on the late (validation) part
    Xr, yr = sampler(Xf, yf, seed) if sampler else (Xf, yf)
    m = make_model(model_name, cfg, seed, yr).fit(Xr, yr)
    pv = m.predict_proba(Xv)[:, 1]
    thr, val_f1 = best_threshold(yv, pv)
    thr_prior, val_f1_prior = prior_threshold(yv, pv, float(y.mean()))
    pa = m.predict_proba(Xt)[:, 1]                         # Model A on the test set (diagnostic only)
    pr_auc_a = float(average_precision_score(yt, pa))
    if probs_dir and cfg.get("save_probs") and first_seed:
        os.makedirs(probs_dir, exist_ok=True)
        np.save(os.path.join(probs_dir, f"val_{model_name}_{sampler_name}_{feature_set}_s{seed}.npy"), pv)
    del m, Xr, Xf, Xv

    # 2) refit on ALL training data (Model B), predict the test set once
    Xr, yr = sampler(X, y, seed) if sampler else (X, y)
    m = make_model(model_name, cfg, seed, yr).fit(Xr, yr)
    pt = m.predict_proba(Xt)[:, 1]
    pr_auc = float(average_precision_score(yt, pt))
    if probs_dir and cfg.get("save_probs") and first_seed:
        np.save(os.path.join(probs_dir, f"{model_name}_{sampler_name}_{feature_set}_s{seed}.npy"), pt)

    evals = [("val_tuned", pt, thr, val_f1, pr_auc), ("default_0.5", pt, 0.5, val_f1, pr_auc),
             ("val_prior", pt, thr_prior, val_f1_prior, pr_auc),
             ("A_val_tuned", pa, thr, val_f1, pr_auc_a), ("A_default_0.5", pa, 0.5, val_f1, pr_auc_a)]
    rows, scn_rows = [], []
    scn = test["scenario"].to_numpy()
    secs = round(time.time() - t0, 1)
    for thr_type, p, t, vf, pa_ in evals:
        tp, fp, fn, tn = confusion(yt, p, t)
        rows.append(dict(key=key, stage=stage, model=model_name, sampler=sampler_name, feature_set=feature_set,
                         seed=seed, frac=frac, thr_type=thr_type, threshold=t, val_f1_at_thr=vf, pr_auc=pa_,
                         tp=tp, fp=fp, fn=fn, tn=tn, n_features=len(feats), fit_seconds=secs,
                         **metrics_from_counts(tp, fp, fn, tn)))
        for s_ in np.unique(scn):
            k = scn == s_
            a, b, c, d = confusion(yt[k], p[k], t)
            scn_rows.append(dict(key=key, model=model_name, sampler=sampler_name, feature_set=feature_set,
                                 seed=seed, thr_type=thr_type, scenario=int(s_), tp=a, fp=b, fn=c, tn=d))
    results.append(rows, scn_rows)
    r = rows[0]
    print(f"  {model_name:7s} seed {seed}  thr {thr:.3f} | test P {r['precision']:.4f} R {r['recall']:.4f} "
          f"F1 {r['f1']:.4f} PR-AUC {pr_auc:.4f} | {secs:.0f}s")
