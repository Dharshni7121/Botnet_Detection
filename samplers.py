
import hashlib
import os
import time

import numpy as np
from sklearn.neighbors import NearestNeighbors

_MEM = {}


def _key(X, y, what):
    h = hashlib.md5()
    h.update(str(X.shape).encode())
    h.update(np.ascontiguousarray(X[::499]).tobytes())
    h.update(np.ascontiguousarray(y[::499]).tobytes())
    h.update(what.encode())
    return h.hexdigest()[:16]


def _cached(cache_dir, key, fn):
    if key in _MEM:
        return _MEM[key]
    path = os.path.join(cache_dir, f"nn_{key}.npy") if cache_dir else None
    if path and os.path.exists(path):
        out = np.load(path)
    else:
        t0 = time.time()
        out = fn()
        print(f"    neighbour search ({key}) took {time.time() - t0:.0f}s")
        if path:
            os.makedirs(cache_dir, exist_ok=True)
            np.save(path, out)
    _MEM[key] = out
    return out


def _standardise(X):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    return ((X - mu) / sd).astype("float32")


def _min_neighbours(Xs_min, k, nj):
    kk = min(k + 1, len(Xs_min))
    nn = NearestNeighbors(n_neighbors=kk, algorithm="kd_tree", n_jobs=nj).fit(Xs_min)
    return nn.kneighbors(Xs_min, return_distance=False)[:, 1:]


def _n_new(y, ratio):
    n_min, n_maj = int((y == 1).sum()), int((y == 0).sum())
    return max(0, int(ratio * n_maj) - n_min)


def _finish(X, y, X_new):
    Xr = np.vstack([X, X_new.astype("float32")])
    yr = np.concatenate([y, np.ones(len(X_new), dtype=y.dtype)])
    return Xr, yr


class Sampler:
    def __init__(self, name, ratio=0.10, k=5, cache_dir=None, n_jobs=-1):
        self.name, self.ratio, self.k, self.cache_dir, self.nj = name, ratio, k, cache_dir, n_jobs

    def __call__(self, X, y, seed):
        rng = np.random.default_rng(seed)
        n_new = _n_new(y, self.ratio)
        if n_new == 0:
            return X, y
        Xmin = X[y == 1]
        n_min = len(Xmin)
        print(f"  [{self.name}] botnet rows {n_min:,} -> {n_min + n_new:,} (+{n_new:,} synthetic), normal rows {(y == 0).sum():,}")

        if self.name == "ros":
            return _finish(X, y, Xmin[rng.integers(0, n_min, n_new)])

        Xs = _standardise(X)
        Xs_min = Xs[y == 1]
        mn_idx = _cached(self.cache_dir, _key(X, y, f"minnn{self.k}"), lambda: _min_neighbours(Xs_min, self.k, self.nj))
        k_eff = mn_idx.shape[1]

        if self.name == "adasyn":
            def whole():
                nn = NearestNeighbors(n_neighbors=self.k + 1, algorithm="kd_tree", n_jobs=self.nj).fit(Xs)
                idx = nn.kneighbors(Xs_min, return_distance=False)[:, 1:]
                return (y[idx] == 0).mean(axis=1).astype("float32")
            r = _cached(self.cache_dir, _key(X, y, f"adasynfrac{self.k}"), whole)
            w = r / r.sum() if r.sum() > 0 else np.full(n_min, 1.0 / n_min)
            w = np.asarray(w, dtype=np.float64)
            w = w / w.sum()
            counts = rng.multinomial(n_new, w)
            base = np.repeat(np.arange(n_min), counts)
            nbr = mn_idx[base, rng.integers(0, k_eff, len(base))]
            lam = rng.random(len(base), dtype=np.float32)[:, None]
            return _finish(X, y, Xmin[base] + lam * (Xmin[nbr] - Xmin[base]))

        if self.name == "radius_smote":
            def dmaj():
                nn = NearestNeighbors(n_neighbors=1, algorithm="kd_tree", n_jobs=self.nj).fit(Xs[y == 0])
                return nn.kneighbors(Xs_min, return_distance=True)[0][:, 0].astype("float32")
            d = _cached(self.cache_dir, _key(X, y, "dmajority"), dmaj)
            cand = np.flatnonzero(d > 0)                      # samples identical to a normal row have no safe region
            if len(cand) == 0:
                return _finish(X, y, Xmin[rng.integers(0, n_min, n_new)])
            base = cand[rng.integers(0, len(cand), n_new)]
            nbr = mn_idx[base, rng.integers(0, k_eff, n_new)]
            gap = np.linalg.norm(Xs_min[nbr] - Xs_min[base], axis=1)
            lam = rng.random(n_new, dtype=np.float32)
            lam_max = np.where(gap > 0, d[base] / np.maximum(gap, 1e-12), 1.0)
            lam = np.minimum(lam, np.minimum(lam_max, 1.0)).astype("float32")[:, None]   # stay inside the safe radius
            return _finish(X, y, Xmin[base] + lam * (Xmin[nbr] - Xmin[base]))

        raise ValueError(f"unknown sampler '{self.name}'")


def make_sampler(name, cfg):
    cache = os.path.join(cfg["out_dir"], "cache")
    return Sampler(name, cfg.get("resample_ratio", 0.10), cfg.get("resample_k", 5), cache, cfg.get("nn_jobs", -1))
