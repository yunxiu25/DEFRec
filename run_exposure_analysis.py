from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT_DIR, os.path.join(ROOT_DIR, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gr.data import build_benchmark
from gr.measure import compute_slate_metrics
from gr.popularity import PopStats

CFG = {
    "datasets": ["beauty", "instruments", "yelp"],
    "diger_dir": os.path.join(ROOT_DIR, "assets", "diger_ckpt"),
    "main_ckpt_dir": os.path.join(ROOT_DIR, "assets", "checkpoints"),
    "main_out_root": os.path.join(ROOT_DIR, "output"),
    "out_root": os.path.join(ROOT_DIR, "output", "exposure_analysis"),
    "K": 10,
    "n_deciles": 10,
    "n_item_groups": 5,
    "n_user_groups": 5,
    "boot": 10000,
    "boot_seed": 20261213,
    "boot_chunk": 500,
}
DS_LABEL = {"beauty": "Beauty", "instruments": "Instruments", "yelp": "Yelp"}
DS_COLOR = {"beauty": "#56B4E9", "instruments": "#0072B2", "yelp": "#16385B"}
METRIC_KEYS = ("HR10", "NDCG10", "HR10_snips", "coverage", "gini")
PAPER_DIGER = {
    "beauty": (0.0688, 0.0362, 0.0283, 0.3271, 0.9314),
    "instruments": (0.1113, 0.0817, 0.0228, 0.2420, 0.9652),
    "yelp": (0.0415, 0.0219, 0.0164, 0.3785, 0.9277),
}
PAPER_MAIN = {
    "beauty": {"raw": (0.0739, 0.0389, 0.0345, 0.3438, 0.9285), "full": (0.0742, 0.0395, 0.0382, 0.3755, 0.9170)},
    "instruments": {"raw": (0.1143, 0.0830, 0.0250, 0.2941, 0.9585), "full": (0.1134, 0.0821, 0.0267, 0.3448, 0.9468)},
    "yelp": {"raw": (0.0466, 0.0245, 0.0215, 0.4722, 0.9053), "full": (0.0459, 0.0242, 0.0230, 0.5170, 0.8885)},
}
DC = np.array([1.0 / math.log2(r + 2) for r in range(20)], dtype=np.float64)
PAIR_LISTS = {"field": ("raw", "full"), "raw": ("diger", "raw"), "full": ("diger", "full")}
PAIR_NAME = {
    "field": ("树场重排（同一个生成器，RawBeam → Full）", "tree field re-ranking"),
    "raw": ("只换生成器（DIGER → RawBeam）", "generator only"),
    "full": ("整体（DIGER → Full）", "full system"),
}


def log(msg: str) -> None:
    print(msg, flush=True)


def f4(x) -> str:
    try:
        return "nan" if not math.isfinite(float(x)) else "%.4f" % float(x)
    except (TypeError, ValueError):
        return "nan"


def f2(x) -> str:
    try:
        return "  nan" if not math.isfinite(float(x)) else "%6.2f" % float(x)
    except (TypeError, ValueError):
        return "  nan"


def ci_txt(lo, hi, nd: int = 2, sign: bool = True) -> str:
    fmt = "[%+.*f, %+.*f]" if sign else "[%.*f, %.*f]"
    try:
        if math.isfinite(float(lo)) and math.isfinite(float(hi)):
            return fmt % (nd, float(lo), nd, float(hi))
    except (TypeError, ValueError):
        pass
    return "[nan, nan]"


def to_py(o):
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_py(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


def wr_csv(path: str, rows: List[dict]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow(["" if r.get(k) is None else r.get(k) for k in keys])
    os.replace(tmp, path)


def wr_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(to_py(obj), f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def export_path(opt, ds: str) -> str:
    return os.path.join(opt.export_dir, "%s_e2e_test.npz" % ds)


_POP_CACHE: Dict[str, tuple] = {}


def load_pop(ds: str) -> Tuple[PopStats, np.ndarray]:
    if ds in _POP_CACHE:
        return _POP_CACHE[ds]
    bench = build_benchmark(data_dir=os.path.join(ROOT_DIR, "dataset", ds), name=ds)
    pop = PopStats(bench.train, item_size=bench.n_items)
    hist_len = np.asarray([len(h) for h, _ in bench.test], dtype=np.int64)
    _POP_CACHE[ds] = (pop, hist_len)
    return _POP_CACHE[ds]


def load_diger(ds: str, diger_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    p = os.path.join(diger_dir, "%s_cand_c200.npz" % ds)
    if not os.path.isfile(p):
        raise FileNotFoundError("没有找到 DIGER 的候选缓存 %s（主表 DIGER 行用的就是它，不能删）" % p)
    with np.load(p) as z:
        ids = np.asarray(z["cand_item_ids"], dtype=np.int64)
        tgt = np.asarray(z["target_item_ids"], dtype=np.int64)
    return ids, tgt


def load_export(ds: str, opt) -> Optional[dict]:
    p = export_path(opt, ds)
    if not os.path.isfile(p):
        return None
    with np.load(p, allow_pickle=False) as z:
        ex = {
            "raw10": np.asarray(z["raw10"], dtype=np.int64),
            "full10": np.asarray(z["full10"], dtype=np.int64),
            "gamma": np.asarray(z["gamma"], dtype=np.float64),
            "hist_len": np.asarray(z["hist_len"], dtype=np.int64),
            "target_item_ids": np.asarray(z["target_item_ids"], dtype=np.int64),
            "fake": bool(int(z["fake"])) if "fake" in z.files else False,
            "src": p,
        }
    return ex


def lists_of(L: np.ndarray) -> List[List[int]]:
    return [row[row > 0].tolist() for row in np.asarray(L, dtype=np.int64)]


def pad10(ids: np.ndarray, K: int = 10) -> np.ndarray:
    n = ids.shape[0]
    out = np.zeros((n, K), dtype=np.int64)
    k = min(K, ids.shape[1])
    out[:, :k] = ids[:, :k]
    return out


def metrics_of(L: np.ndarray, tgt: np.ndarray, pop) -> dict:
    return compute_slate_metrics(lists_of(L), tgt.tolist(), pop, K=10)


def hit_ndcg(L: np.ndarray, tgt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    eq = L == tgt[:, None]
    has = eq.any(axis=1)
    rank = np.argmax(eq, axis=1)
    return has.astype(np.float64), np.where(has, DC[rank], 0.0)


def slot_counts(L: np.ndarray, key: np.ndarray, n_keys: int) -> np.ndarray:
    n = L.shape[0]
    valid = L > 0
    rows = np.broadcast_to(np.arange(n)[:, None], L.shape)[valid]
    cols = key[L[valid]]
    out = np.bincount(rows * n_keys + cols, minlength=n * n_keys).astype(np.float64)
    return out.reshape(n, n_keys)


def tail_counts(L: np.ndarray, is_tail: np.ndarray) -> np.ndarray:
    valid = L > 0
    rows = np.broadcast_to(np.arange(L.shape[0])[:, None], L.shape)[valid]
    return np.bincount(rows[is_tail[L[valid]]], minlength=L.shape[0]).astype(np.float64)


def swap_stats(A: np.ndarray, B: np.ndarray, tgt: np.ndarray, pop) -> dict:
    n = A.shape[0]
    names = ("out", "in", "stay")
    cnt = {k: np.zeros(n) for k in names}
    hit = {k: np.zeros(n) for k in names}
    dc = {k: np.zeros(n) for k in names}
    dec = {k: np.zeros((n, 10)) for k in ("out", "in")}
    tail = {k: np.zeros(n) for k in ("out", "in")}
    zsum = {k: np.zeros(n) for k in ("out", "in")}
    stay_dc_a = np.zeros(n)
    dup = 0
    bucket, is_tail, z = pop.bucket, pop.is_tail, pop.z
    for u in range(n):
        a, b = A[u], B[u]
        a, b = a[a > 0], b[b > 0]
        sa, sb = set(a.tolist()), set(b.tolist())
        dup += (len(sa) != a.size) + (len(sb) != b.size)
        cls = (("out", sa - sb, a), ("in", sb - sa, b), ("stay", sa & sb, b))
        t = int(tgt[u])
        for k, ss, arr in cls:
            cnt[k][u] = len(ss)
            if t in ss:
                hit[k][u] = 1.0
                dc[k][u] = DC[int(np.flatnonzero(arr == t)[0])]
        if t in (sa & sb):
            stay_dc_a[u] = DC[int(np.flatnonzero(a == t)[0])]
        for k, ss in (("out", sa - sb), ("in", sb - sa)):
            for x in ss:
                dec[k][u, bucket[x]] += 1.0
                tail[k][u] += float(is_tail[x])
                zsum[k][u] += float(z[x])
    return dict(cnt=cnt, hit=hit, dc=dc, dec=dec, tail=tail, zsum=zsum, stay_dc_a=stay_dc_a, dup=int(dup))


def item_groups(tgt: np.ndarray, bucket: np.ndarray, n_groups: int = 5) -> np.ndarray:
    return np.minimum(bucket[tgt].astype(np.int64) * n_groups // 10, n_groups - 1)


def user_groups(hist_len: np.ndarray, n_groups: int = 5) -> Tuple[np.ndarray, List[str]]:
    h = np.asarray(hist_len, dtype=np.int64)
    edges = np.unique(np.quantile(h, np.linspace(0.0, 1.0, n_groups + 1)[1:-1]))
    g = np.searchsorted(edges, h, side="left").astype(np.int64)
    labels = []
    ng = int(g.max()) + 1 if g.size else 0
    for k in range(ng):
        v = h[g == k]
        if v.size == 0:
            labels.append("")
            continue
        lab = "%d" % v.min() if v.min() == v.max() else "%d-%d" % (v.min(), v.max())
        if ng > 1 and k == 0 and v.min() == v.max():
            lab = "≤%d" % v.min()
        if ng > 1 and k == ng - 1:
            lab = "%d+" % v.min()
        labels.append(lab)
    return g, labels


class Cols:

    def __init__(self, n: int) -> None:
        self.n = int(n)
        self.d: Dict[str, np.ndarray] = {}
        self.order: List[str] = []
        self.S: Dict[str, np.ndarray] = {}

    def add(self, name: str, arr) -> None:
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 1:
            a = a.reshape(self.n, 1)
        for j in range(a.shape[1]):
            key = name if a.shape[1] == 1 else "%s_%d" % (name, j)
            self.d[key] = a[:, j].copy()
            self.order.append(key)

    def run(self, boot: "PairedBoot") -> None:
        S = boot.sums(np.stack([self.d[k] for k in self.order], axis=1))
        self.S = {k: S[:, j] for j, k in enumerate(self.order)}

    def pt(self, name: str) -> float:
        return float(self.d[name].sum())

    def pt_ratio(self, num: str, den: str) -> float:
        return self.pt(num) / max(self.pt(den), 1e-12)

    def boot_ratio(self, num: str, den: str) -> np.ndarray:
        return self.S[num] / np.maximum(self.S[den], 1e-12)

    def ratio(self, num: str, den: str) -> Tuple[float, float, float]:
        b = self.boot_ratio(num, den)
        return self.pt_ratio(num, den), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def ci_of(b: np.ndarray) -> Tuple[float, float]:
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


class PairedBoot:

    def __init__(self, n: int, B: int, seed: int, chunk: int = 500) -> None:
        self.n, self.B, self.chunk = int(n), int(B), int(chunk)
        self.rng = np.random.default_rng(int(seed))

    def sums(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        out = np.empty((self.B, X.shape[1]), dtype=np.float64)
        done = 0
        while done < self.B:
            b = min(self.chunk, self.B - done)
            idx = self.rng.integers(0, self.n, size=(b, self.n))
            W = np.empty((b, self.n), dtype=np.float64)
            for j in range(b):
                W[j] = np.bincount(idx[j], minlength=self.n)
            out[done:done + b] = W @ X
            done += b
        return out


def _read_main_csv(ds: str, main_out_root: str) -> Optional[dict]:
    p = os.path.join(main_out_root, ds, "e2e_poisson_%s_results.csv" % ds)
    if not os.path.isfile(p):
        return None
    out = {}
    with open(p, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[r["method"]] = {k: float(r[k]) for k in METRIC_KEYS}
    return out


def gamma_stats(g: np.ndarray, gmin: float, gmax: float) -> dict:
    g = np.asarray(g, dtype=np.float64)
    g = g[np.isfinite(g)]
    if g.size == 0:
        return {}
    out = {
        "mean": float(g.mean()), "median": float(np.median(g)),
        "p05": float(np.quantile(g, 0.05)), "p95": float(np.quantile(g, 0.95)),
    }
    if math.isfinite(gmin) and math.isfinite(gmax):
        span = max(gmax - gmin, 1e-12)
        out.update({
            "at_lo": float((g <= gmin + 0.01 * span).mean()), "at_hi": float((g >= gmax - 0.01 * span).mean()),
            "near_hi": float((g >= gmax - 0.05 * span).mean()), "near_lo": float((g <= gmin + 0.05 * span).mean()),
            "gap_hi_mean_pct": float((100.0 * (gmax - g) / span).mean()),
            "gmin": float(gmin), "gmax": float(gmax),
        })
    return out


def export_dataset(ds: str, opt, device, use_amp: bool = False) -> dict:
    import torch
    import run_e2e_hparam as hp

    abl, base_e2e = hp.abl, hp.base_e2e
    ckpt_path = os.path.join(opt.main_ckpt_dir, "best_e2e_poisson_%s.pt" % ds)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError("没有找到主模型的检查点 %s" % ckpt_path)
    t0 = time.perf_counter()
    with hp.tiny_root(None):
        d = abl._prepare(ds, device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    saved = ck.get("config")
    if not isinstance(saved, dict) or "dataset_configs" not in saved:
        saved = base_e2e.CONFIG
    gmin, gmax, ginit = (float(hp.default_value(ds, k, saved)) for k in ("gamma_min", "gamma_max", "init_gamma"))
    sem_levels = int(saved.get("sem_levels", base_e2e.CONFIG["sem_levels"]))
    edge_w = saved.get("edge_weights", base_e2e.CONFIG["edge_weights"])
    tau_q = float(saved.get("tau_quantile", base_e2e.CONFIG["tau_quantile"]))
    norm_s = bool(saved.get("normalize_s", base_e2e.CONFIG["normalize_s"]))
    num_beams = int(saved.get("num_beams", base_e2e.CONFIG["num_beams"]))
    code_len = int(base_e2e.CONFIG["code_length"])
    eval_bsz = int(opt.eval_batch_size) or int(hp.default_value(ds, "eval_batch_size", saved))
    adaptive = any(str(k).startswith("net.") for k in ck["ctrl_state"])
    log("[%s] 导出：检查点第 %s 轮，树深 %d，边权 %s，tau 分位 %g，分数归一化 %s，%d 束，批大小 %d%s" % (
        ds, ck.get("epoch"), sem_levels, edge_w, tau_q, norm_s, num_beams, eval_bsz,
        "" if not int(opt.eval_batch_size) else "（主脚本用的是 %d，这里按 --eval_batch_size 调小；每个用户的 200 束解码不受同批其他用户影响）"
        % int(hp.default_value(ds, "eval_batch_size", saved))))

    t5, token_embeddings, ctrl = abl.build_models(device, None, adaptive, gmin, gmax, ginit)
    t5.load_state_dict(ck["t5_state"])
    token_embeddings.load_state_dict(ck["token_emb_state"])
    ctrl.load_state_dict(ck["ctrl_state"])
    ctrl.eval()
    del ck

    bench, pop = d["bench"], d["pop"]
    n_cap = int(opt.max_users) if opt.max_users else 0
    test = bench.test[:n_cap] if n_cap else bench.test
    cands = abl.beam_candidates(
        t5, token_embeddings, d["item_code"], d["allowed_tables"], d["code_to_item"], test, pop,
        eval_bsz, device, use_amp, num_beams, "[%s] export decode" % ds,
    )
    tau = pop.tau(tau_q)
    n = len(cands)
    ids = np.zeros((n, num_beams), dtype=np.int64)
    codes = np.zeros((n, num_beams, code_len), dtype=np.int64)
    lp = np.zeros((n, num_beams), dtype=np.float32)
    raw10 = np.zeros((n, 10), dtype=np.int32)
    full10 = np.zeros((n, 10), dtype=np.int32)
    gam = np.full(n, np.nan, dtype=np.float64)
    tgt = np.zeros(n, dtype=np.int64)
    hlen = np.zeros(n, dtype=np.int64)
    with torch.inference_mode():
        for i, c in enumerate(cands):
            k = int(c.items.size)
            ids[i, :k] = c.items
            codes[i, :k] = c.paths
            lp[i, :k] = c.scores
            raw10[i, :min(k, 10)] = c.items[:10]
            tgt[i], hlen[i] = int(c.target), len(c.hist)
            if k == 0:
                continue
            items_u = c.items.tolist()
            s_arr = np.asarray(c.scores, dtype=np.float64)
            if norm_s and s_arr.size > 1 and float(s_arr.std()) > 1e-8:
                s_arr = (s_arr - float(s_arr.mean())) / float(s_arr.std())
            rho = np.array([float(pop.z[it]) - tau for it in items_u], dtype=np.float64)
            paths_u = [tuple(int(x) for x in row) for row in c.paths]
            topo = abl.build_tree_topology(paths_u, sem_levels=sem_levels, edge_weights=edge_w)
            feat = base_e2e._extract_user_features(c.hist, s_arr, items_u, pop)
            g_t = ctrl(torch.from_numpy(feat).float().to(device).unsqueeze(0)).squeeze(0)
            phi = abl.TreeFieldFunction.apply(
                torch.from_numpy(s_arr).float().to(device), torch.from_numpy(rho).float().to(device), g_t, topo,
            )
            order = torch.argsort(phi, descending=True).tolist()
            full10[i, :min(k, 10)] = [items_u[j] for j in order[:10]]
            gam[i] = float(g_t.item())

    os.makedirs(opt.export_dir, exist_ok=True)
    out_path = export_path(opt, ds)
    tmp = out_path + ".tmp.npz"
    np.savez_compressed(
        tmp, cand_item_ids=ids, cand_codes=codes, cand_total_logp=lp, target_item_ids=tgt,
        gamma=gam, hist_len=hlen, raw10=raw10, full10=full10, n_beams=np.int64(num_beams),
        fake=np.int64(1 if n_cap else 0),
    )
    os.replace(tmp, out_path)

    m_raw = metrics_of(raw10, tgt, pop)
    m_full = metrics_of(full10, tgt, pop)
    chk = {
        "dataset": ds, "n_users": n, "partial": bool(n_cap), "path": out_path, "device": str(device),
        "eval_batch_size": eval_bsz, "eval_batch_size_main": int(hp.default_value(ds, "eval_batch_size", saved)),
        "sem_levels": sem_levels, "edge_weights": edge_w, "tau_quantile": tau_q, "normalize_s": norm_s, "num_beams": num_beams,
        "raw": {k: m_raw[k] for k in METRIC_KEYS}, "full": {k: m_full[k] for k in METRIC_KEYS},
        "gamma": gamma_stats(gam, gmin, gmax),
    }
    if not n_cap:
        ref = PAPER_MAIN[ds]
        chk["max_abs_diff_vs_run_table"] = {
            m: max(abs(chk[m][k] - ref[m][j]) for j, k in enumerate(METRIC_KEYS)) for m in ("raw", "full")
        }
        main_csv = _read_main_csv(ds, opt.main_out_root)
        if main_csv:
            chk["main_results_csv"] = os.path.join(opt.main_out_root, ds, "e2e_poisson_%s_results.csv" % ds)
            chk["max_abs_diff_vs_main_csv"] = {
                "raw": max(abs(chk["raw"][k] - main_csv["PoissonDecon_E2E_RawBeam"][k]) for k in METRIC_KEYS),
                "full": max(abs(chk["full"][k] - main_csv["PoissonDecon_E2E_Adaptive"][k]) for k in METRIC_KEYS),
            }
    del t5, token_embeddings, ctrl, cands, d
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    log("[%s] 导出完成：%d 个用户，用时 %.1f 分钟；RawBeam HR@10 %s / NDCG@10 %s，完整模型 %s / %s；与主结果表的最大差 %s" % (
        ds, n, (time.perf_counter() - t0) / 60.0, f4(m_raw["HR10"]), f4(m_raw["NDCG10"]), f4(m_full["HR10"]),
        f4(m_full["NDCG10"]), json.dumps(chk.get("max_abs_diff_vs_run_table", {}))))
    return chk


def stage_export(opt, device) -> List[str]:
    import torch

    failures: List[str] = []
    checks: Dict[str, dict] = {}
    for ds in opt.datasets:
        out_path = export_path(opt, ds)
        if os.path.isfile(out_path) and not opt.force:
            ex = load_export(ds, opt)
            if ex is not None and not ex["fake"]:
                log("[%s] 已有导出 %s，跳过（要重导加 --force）" % (ds, out_path))
                continue
            log("[%s] %s 只是部分导出（--max_users），重新导出" % (ds, out_path))
        try:
            checks[ds] = export_dataset(ds, opt, device)
            wr_json(os.path.join(opt.export_dir, "export_check.json"), checks)
        except Exception:
            failures.append(ds)
            log("[%s] 导出失败：" % ds)
            log(traceback.format_exc())
        finally:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return failures


def analyze_dataset(ds: str, ex: dict, opt, boot_B: int, seed: int, fake: bool = False, max_users: int = 0) -> dict:
    t0 = time.perf_counter()
    pop, hist_len = load_pop(ds)
    ids, tgt_d = load_diger(ds, opt.diger_dir)
    A = pad10(ids)
    R = np.asarray(ex["raw10"], dtype=np.int64)
    F = np.asarray(ex["full10"], dtype=np.int64)
    tgt_e = np.asarray(ex["target_item_ids"], dtype=np.int64)
    g_e = np.asarray(ex["gamma"], dtype=np.float64)
    h_e = np.asarray(ex["hist_len"], dtype=np.int64)
    if max_users:
        A, R, F, tgt_d, tgt_e, g_e, h_e, hist_len = (x[:max_users] for x in (A, R, F, tgt_d, tgt_e, g_e, h_e, hist_len))
    n = int(A.shape[0])
    if R.shape != (n, 10) or F.shape != (n, 10) or tgt_e.shape != (n,) or g_e.shape != (n,):
        raise ValueError(
            "[%s] 导出文件与 DIGER 缓存对不上：DIGER %d 个用户，导出 %d 个（%s）。全量导出中断过的话加 --force 重导。"
            % (ds, n, int(R.shape[0]), ex.get("src", "")))
    if not fake and not np.array_equal(tgt_d, tgt_e):
        raise ValueError("[%s] 导出文件里的目标物品与 DIGER 缓存不一致，两边不是同一批测试用户。" % ds)
    if not fake and not np.array_equal(hist_len, h_e):
        log("[%s] 提示：导出里记的历史长度与当前数据文件不一致，分组用当前数据文件的。" % ds)
    tgt = tgt_d
    L = {"diger": A, "raw": R, "full": F}

    h, v, expo, tail = {}, {}, {}, {}
    for name, M in L.items():
        h[name], v[name] = hit_ndcg(M, tgt)
        expo[name] = slot_counts(M, pop.bucket, int(opt.n_deciles))
        tail[name] = tail_counts(M, pop.is_tail)
    tot = {name: expo[name].sum(axis=1) for name in L}
    sw = {"field": swap_stats(R, F, tgt, pop), "raw": swap_stats(A, R, tgt, pop), "full": swap_stats(A, F, tgt, pop)}
    for pair in sw:
        if sw[pair]["dup"]:
            log("[%s] 提示：%s 的前 10 里有 %d 个列表含重复物品，按集合算换入换出。" % (ds, pair, sw[pair]["dup"]))

    gi = item_groups(tgt, pop.bucket, int(opt.n_item_groups))
    gu, ulab = user_groups(hist_len, int(opt.n_user_groups))
    ndc = int(opt.n_deciles)
    NG, NU = int(opt.n_item_groups), int(gu.max()) + 1
    ilab = ["%d-%d" % (j * ndc // NG + 1, (j + 1) * ndc // NG) for j in range(NG)]
    grp = {"item": (gi, NG, ilab), "user": (gu, NU, ulab)}

    C = Cols(n)
    C.add("ones", np.ones(n))
    for name in L:
        C.add("tot_%s" % name, tot[name])
        C.add("e_%s" % name, expo[name])
        C.add("t_%s" % name, tail[name])
        C.add("h_%s" % name, h[name])
        C.add("v_%s" % name, v[name])
    for pair, s in sw.items():
        for k in ("out", "in", "stay"):
            C.add("%s_%s_cnt" % (pair, k), s["cnt"][k])
            C.add("%s_%s_hit" % (pair, k), s["hit"][k])
            C.add("%s_%s_dc" % (pair, k), s["dc"][k])
        C.add("%s_stay_dc_a" % pair, s["stay_dc_a"])
        for k in ("out", "in"):
            C.add("%s_%s_dec" % (pair, k), s["dec"][k])
            C.add("%s_%s_tail" % (pair, k), s["tail"][k])
            C.add("%s_%s_z" % (pair, k), s["zsum"][k])
    for gname, (g, ng, _) in grp.items():
        for j in range(ng):
            m = (g == j).astype(np.float64)
            C.add("N_%s_%d" % (gname, j), m)
            for name in L:
                C.add("H_%s_%d_%s" % (gname, j, name), m * h[name])
                C.add("V_%s_%d_%s" % (gname, j, name), m * v[name])
    C.run(PairedBoot(n, boot_B, seed, int(opt.boot_chunk)))

    res: dict = {"ds": ds, "label": DS_LABEL[ds], "n": n, "fake": bool(fake), "boot": int(boot_B), "_gamma": g_e.copy()}
    res["metrics"] = {name: metrics_of(L[name], tgt, pop) for name in L}
    res["gamma"] = gamma_stats(g_e, float("nan"), float("nan"))

    expo_out = {"share": {name: expo[name].sum(axis=0) / max(tot[name].sum(), 1e-12) for name in L}}
    expo_out["tail_share"] = {name: tail[name].sum() / max(tot[name].sum(), 1e-12) for name in L}
    for name in ("raw", "full"):
        pt, lo, hi = np.zeros(ndc), np.zeros(ndc), np.zeros(ndc)
        for dcol in range(ndc):
            b = C.boot_ratio("e_%s_%d" % (name, dcol), "tot_%s" % name) - C.boot_ratio("e_diger_%d" % dcol, "tot_diger")
            pt[dcol] = C.pt_ratio("e_%s_%d" % (name, dcol), "tot_%s" % name) - C.pt_ratio("e_diger_%d" % dcol, "tot_diger")
            lo[dcol], hi[dcol] = ci_of(b)
        expo_out["d_" + name] = (pt, lo, hi)
    res["expo"] = expo_out

    res["moved"] = {}
    for pair in ("field", "raw", "full"):
        s = sw[pair]
        a, b = PAIR_LISTS[pair]
        mv: dict = {"slots_per_user": {k: float(s["cnt"][k].mean()) for k in ("out", "in", "stay")},
                    "users_with_swap": float((s["cnt"]["out"] > 0).mean()),
                    "users_no_swap": float((s["cnt"]["out"] == 0).mean()),
                    "users_swap12": float(((s["cnt"]["out"] >= 1) & (s["cnt"]["out"] <= 2)).mean())}
        for k in ("out", "in", "stay"):
            mv[k] = {"hit": C.ratio("%s_%s_hit" % (pair, k), "%s_%s_cnt" % (pair, k)),
                     "dc": C.ratio("%s_%s_dc" % (pair, k), "%s_%s_cnt" % (pair, k))}
        mv["stay"]["dc_a"] = C.ratio("%s_stay_dc_a" % pair, "%s_stay_cnt" % pair)
        for k in ("out", "in"):
            mv[k]["tail"] = C.ratio("%s_%s_tail" % (pair, k), "%s_%s_cnt" % (pair, k))
            mv[k]["z"] = C.ratio("%s_%s_z" % (pair, k), "%s_%s_cnt" % (pair, k))
            mv[k]["dec"] = s["dec"][k].sum(axis=0) / max(s["cnt"][k].sum(), 1e-12)
            mv[k]["top10"] = C.ratio("%s_%s_dec_9" % (pair, k), "%s_%s_cnt" % (pair, k))
        mv["hr_decomp"] = {"in": float(s["hit"]["in"].mean()), "out": float(s["hit"]["out"].mean()),
                           "total": float((h[b] - h[a]).mean())}
        mv["ndcg_decomp"] = {"in": float(s["dc"]["in"].mean()), "out": float(s["dc"]["out"].mean()),
                             "stay_move": float((s["dc"]["stay"] - s["stay_dc_a"]).mean()),
                             "total": float((v[b] - v[a]).mean())}
        res["moved"][pair] = mv

    res["groups"] = {}
    for gname, (g, ng, labels) in grp.items():
        G = {"labels": list(labels), "n": [int((g == j).sum()) for j in range(ng)]}
        for metric, pre in (("HR10", "H"), ("NDCG10", "V")):
            G[metric] = {}
            for name in L:
                G[metric][name] = [C.pt_ratio("%s_%s_%d_%s" % (pre, gname, j, name), "N_%s_%d" % (gname, j)) for j in range(ng)]
            for pair in ("raw", "full"):
                pt, lo, hi = [], [], []
                for j in range(ng):
                    if G["n"][j] == 0:
                        pt.append(float("nan")), lo.append(float("nan")), hi.append(float("nan"))
                        continue
                    den = "N_%s_%d" % (gname, j)
                    num, num0 = "%s_%s_%d_%s" % (pre, gname, j, pair), "%s_%s_%d_diger" % (pre, gname, j)
                    pt.append(C.pt_ratio(num, den) - C.pt_ratio(num0, den))
                    l, u = ci_of(C.boot_ratio(num, den) - C.boot_ratio(num0, den))
                    lo.append(l)
                    hi.append(u)
                G[metric]["gain_" + pair] = (np.asarray(pt, dtype=np.float64), np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64))
        res["groups"][gname] = G
    res["overall"] = {}
    for metric, low in (("HR10", "h"), ("NDCG10", "v")):
        for pair in ("raw", "full"):
            b = C.boot_ratio("%s_%s" % (low, pair), "ones") - C.boot_ratio("%s_diger" % low, "ones")
            res["overall"]["%s_%s" % (metric, pair)] = (
                C.pt_ratio("%s_%s" % (low, pair), "ones") - C.pt_ratio("%s_diger" % low, "ones"), *ci_of(b))
    res["elapsed_s"] = time.perf_counter() - t0
    return res


def write_tables(root: str, res: dict) -> None:
    ds = res["ds"]
    ndc = len(res["expo"]["share"]["diger"])
    rows = []
    for d in range(ndc):
        p, lo, hi = res["expo"]["d_full"]
        pr, lor, hir = res["expo"]["d_raw"]
        rows.append({
            "dataset": ds, "decile": d + 1, "share_diger": res["expo"]["share"]["diger"][d], "share_raw": res["expo"]["share"]["raw"][d],
            "share_full": res["expo"]["share"]["full"][d], "d_full_pp": 100.0 * p[d], "d_full_lo_pp": 100.0 * lo[d],
            "d_full_hi_pp": 100.0 * hi[d], "d_raw_pp": 100.0 * pr[d], "d_raw_lo_pp": 100.0 * lor[d], "d_raw_hi_pp": 100.0 * hir[d],
        })
    wr_csv(os.path.join(root, "exposure_change_%s.csv" % ds), rows)

    rows = []
    for pair in ("field", "raw", "full"):
        mv = res["moved"][pair]
        for k in ("out", "in", "stay"):
            m = mv[k]
            rows.append({
                "dataset": ds, "comparison": pair, "slots": k, "slots_per_user": mv["slots_per_user"][k],
                "hit_pct": 100.0 * m["hit"][0], "hit_lo_pct": 100.0 * m["hit"][1], "hit_hi_pct": 100.0 * m["hit"][2],
                "dc_pct": 100.0 * m["dc"][0], "dc_lo_pct": 100.0 * m["dc"][1], "dc_hi_pct": 100.0 * m["dc"][2],
                "dc_before_pct": (100.0 * m["dc_a"][0]) if "dc_a" in m else None,
                "tail_pct": (100.0 * m["tail"][0]) if "tail" in m else None,
                "tail_lo_pct": (100.0 * m["tail"][1]) if "tail" in m else None,
                "tail_hi_pct": (100.0 * m["tail"][2]) if "tail" in m else None,
                "top_decile_pct": (100.0 * m["top10"][0]) if "top10" in m else None,
                "top_decile_lo_pct": (100.0 * m["top10"][1]) if "top10" in m else None,
                "top_decile_hi_pct": (100.0 * m["top10"][2]) if "top10" in m else None,
                "mean_logpop": m["z"][0] if "z" in m else None,
            })
    wr_csv(os.path.join(root, "moved_%s.csv" % ds), rows)

    rows = []
    for gname, G in res["groups"].items():
        for j in range(len(G["n"])):
            for metric in ("HR10", "NDCG10"):
                gm = G[metric]
                pf, lf, hf = gm["gain_full"]
                pr, lr, hr = gm["gain_raw"]
                rows.append({
                    "dataset": ds, "grouping": gname, "group": j, "label": G["labels"][j], "n_users": G["n"][j], "metric": metric,
                    "diger": gm["diger"][j], "raw": gm["raw"][j], "full": gm["full"][j],
                    "gain_full_pp": 100.0 * pf[j], "gain_full_lo_pp": 100.0 * lf[j], "gain_full_hi_pp": 100.0 * hf[j],
                    "gain_raw_pp": 100.0 * pr[j], "gain_raw_lo_pp": 100.0 * lr[j], "gain_raw_hi_pp": 100.0 * hr[j],
                })
    wr_csv(os.path.join(root, "group_%s.csv" % ds), rows)


def stage_analysis(opt) -> dict:
    root = opt.out_root
    os.makedirs(root, exist_ok=True)
    res_all: Dict[str, dict] = {}
    for ds in opt.datasets:
        ex = load_export(ds, opt)
        if ex is None:
            raise FileNotFoundError(
                "[%s] 没有导出文件 %s。直接跑 python -u run_exposure_analysis.py（先导出再分析），不要只跑 --stage analysis。"
                % (ds, export_path(opt, ds)))
        res = analyze_dataset(ds, ex, opt, int(opt.boot), int(opt.boot_seed))
        log("[%s] 分析完成：%d 个用户，bootstrap %d 次，用时 %.0f 秒" % (ds, res["n"], res["boot"], res["elapsed_s"]))
        res_all[ds] = res
        write_tables(root, res)
        wr_json(os.path.join(root, "result_%s.json" % ds), {k: v for k, v in res.items() if not k.startswith("_")})
    notes = fig_c(root, res_all) + fig_d(root, res_all)
    write_plot_data(root, res_all)
    checks: dict = {}
    ck_path = os.path.join(opt.export_dir, "export_check.json")
    if os.path.isfile(ck_path):
        with open(ck_path, "r", encoding="utf-8") as f:
            checks = json.load(f)
    for ds, res in res_all.items():
        g0 = (checks.get(ds) or {}).get("gamma") or {}
        if "gmin" in g0 and not res["fake"]:
            checks.setdefault(ds, {})["gamma"] = gamma_stats(res_all[ds].get("_gamma", np.zeros(0)), g0["gmin"], g0["gmax"])
    path = write_summary(root, res_all, notes, checks)
    log("[exposure] 图和汇总写在 %s（%s）" % (root, path))
    return res_all


plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
})
ORANGE, GREEN, INK, GREY = "#E69F00", "#009E73", "#222222", "#8C8C8C"


def frame(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(width=0.5, length=2.5)


def panel_title(fig, ax, text: str) -> None:
    pos = ax.get_position()
    fig.text(pos.x0 + pos.width / 2.0, 0.945, text, ha="center", va="bottom", fontsize=8, fontweight="bold")


def finite_max(vals) -> float:
    v = np.asarray([x for x in np.ravel(vals) if x is not None and np.isfinite(float(x))], dtype=np.float64)
    return float(v.max()) if v.size else 0.0


def fig_c(root: str, R: Dict[str, dict]) -> List[str]:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    dss = list(R.keys())
    ndc = len(R[dss[0]]["expo"]["share"]["diger"])
    fig = plt.figure(figsize=(16.4, 5.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 1.0, 1.0], left=0.05, right=0.99, top=0.815, bottom=0.19, wspace=0.24)
    sub_a = gs[0].subgridspec(1, 2, width_ratios=[float(ndc - 1), 1.5], wspace=0.05)
    ax_a = fig.add_subplot(sub_a[0, 0])
    ax_a2 = fig.add_subplot(sub_a[0, 1])
    ax_b, ax_c = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    for ax in (ax_a, ax_a2, ax_b, ax_c):
        frame(ax)
    ax_a2.tick_params(labelleft=False)
    ax_a.spines["right"].set_visible(True)
    ax_a2.spines["left"].set_visible(True)

    x = np.arange(ndc)
    w = 0.8 / len(dss)
    off = (np.arange(len(dss)) - (len(dss) - 1) / 2.0) * w

    def _bars(ax, xs, p, lo, hi, pr, color, lab):
        ax.bar(xs, 100.0 * p, width=w * 0.9, color=color, label=lab, lw=0)
        ax.errorbar(
            xs, 100.0 * p, yerr=[100.0 * np.maximum(p - lo, 0.0), 100.0 * np.maximum(hi - p, 0.0)],
            fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, capthick=0.6,
        )
        ax.hlines(100.0 * pr, xs - 0.42 * w, xs + 0.42 * w, color="black", lw=1.1, zorder=5)

    lo9, hi9, lo10, hi10 = [], [], [], []
    for i, ds in enumerate(dss):
        p, lo, hi = R[ds]["expo"]["d_full"]
        pr = R[ds]["expo"]["d_raw"][0]
        _bars(ax_a, x[:ndc - 1] + off[i], p[:ndc - 1], lo[:ndc - 1], hi[:ndc - 1], pr[:ndc - 1], DS_COLOR[ds], DS_LABEL[ds])
        _bars(ax_a2, np.array([off[i]]), p[-1:], lo[-1:], hi[-1:], pr[-1:], DS_COLOR[ds], None)
        lo9.append(lo[:ndc - 1])
        hi9.append(hi[:ndc - 1])
        lo10.append(lo[-1])
        hi10.append(hi[-1])
    for ax, los, his in ((ax_a, lo9, hi9), (ax_a2, lo10, hi10)):
        ax.axhline(0.0, color="black", lw=0.7)
        ymin = min(0.0, -finite_max(np.abs(los)) * 100.0)
        ymax = max(0.0, finite_max(his) * 100.0)
        ax.set_ylim(ymin - 0.12 * (ymax - ymin) - 1e-9, ymax + 0.12 * (ymax - ymin) + 1e-9)
    ax_a.set_xticks(x[:ndc - 1])
    ax_a.set_xticklabels([str(d + 1) for d in range(ndc - 1)])
    ax_a.set_xlim(-0.6, ndc - 1 - 0.4)
    half = 0.5 * (ndc - 1 - 0.4 + 0.6) * 1.5 / float(ndc - 1)
    ax_a2.set_xlim(-half, half)
    ax_a2.set_xticks([0.0])
    ax_a2.set_xticklabels([str(ndc)])
    ax_a.set_xlabel("popularity decile of the recommended item (1 = least popular)")
    ax_a.set_ylabel("change in exposure share vs. DIGER (pp)")
    handles, labels = ax_a.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="black", lw=1.1))
    labels.append("RawBeam (generator only)")
    ax_a.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=4, frameon=False,
                handlelength=1.4, columnspacing=1.6, borderaxespad=0.0)
    pos_a, pos_a2 = ax_a.get_position(), ax_a2.get_position()
    xb = (pos_a.x1 + pos_a2.x0) / 2.0
    for yb in (pos_a.y0, pos_a.y1):
        ax_a.plot([xb - 0.0022, xb + 0.0022], [yb - 0.008, yb + 0.008], color="black", lw=0.8, solid_capstyle="butt",
                  transform=fig.transFigure, clip_on=False, zorder=10)
        ax_a.plot([xb - 0.0022, xb + 0.0022], [yb - 0.008, yb + 0.008], color="white", lw=3.2, solid_capstyle="butt",
                  transform=fig.transFigure, clip_on=False, zorder=9)

    for ax, key, ylab in ((ax_b, "hit", "hit rate of the swapped slot (%)"), (ax_c, "dc", "discounted hit of the swapped slot (%)")):
        ymax = max(finite_max([100.0 * R[ds]["moved"]["field"][k][key][2] for k in ("out", "in")]) for ds in dss)
        ymax = ymax if ymax > 0 else 1.0
        for i, ds in enumerate(dss):
            mv = R[ds]["moved"]["field"]
            for xx, k, colr in ((i - 0.2, "out", ORANGE), (i + 0.2, "in", GREEN)):
                p, lo, hi = mv[k][key]
                ax.bar(xx, 100.0 * p, width=0.34, color=colr, lw=0)
                ax.errorbar(
                    [xx], [100.0 * p], yerr=[[100.0 * max(p - lo, 0.0)], [100.0 * max(hi - p, 0.0)]],
                    fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, capthick=0.6,
                )
                ax.text(xx, 100.0 * hi + 0.035 * ymax, "%.2f" % (100.0 * p), ha="center", va="bottom", fontsize=7)
            ax.text(
                i, 1.47 * ymax, "stay: %.2f%%" % (100.0 * mv["stay"][key][0]), ha="center", va="center", fontsize=6.8,
                color=DS_COLOR[ds], bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=DS_COLOR[ds], lw=0.6),
            )
        ax.set_xlim(-0.6, len(dss) - 0.4)
        ax.set_ylim(0.0, 1.85 * ymax)
        ax.set_xticks(range(len(dss)))
        ax.set_xticklabels(["%s\n%.2f slots/user" % (DS_LABEL[ds], R[ds]["moved"]["field"]["slots_per_user"]["out"]) for ds in dss])
        ax.set_ylabel(ylab)
    ax_c.legend(
        handles=[Patch(fc=ORANGE, ec="none"), Patch(fc=GREEN, ec="none")], labels=["swapped out", "swapped in"],
        loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, handlelength=1.4, borderaxespad=0.0,
    )
    fig.text((pos_a.x0 + pos_a2.x1) / 2.0, 0.945, "(a) exposure moved between popularity groups",
             ha="center", va="bottom", fontsize=8, fontweight="bold")
    panel_title(fig, ax_b, "(b) slots swapped by the tree field: hit rate")
    panel_title(fig, ax_c, "(c) slots swapped by the tree field: discounted hit")
    fig.text(
        0.5, 0.035,
        "swapped out: slot of RawBeam's top-10 (same generator) that the tree field drops;  swapped in: slot the field "
        "promotes into the top-10;  stay: slots kept by both.\n(a) bars: full model − DIGER;  black ticks: RawBeam − DIGER "
        "(generator only).  error bars and 'stay' boxes: 95% paired bootstrap over users.",
        ha="center", va="bottom", fontsize=6.8, color="#555555",
    )
    out = []
    for ext in ("pdf", "png"):
        out.append(os.path.join(root, "figC_exposure_flow.%s" % ext))
        fig.savefig(out[-1], dpi=220)
    plt.close(fig)
    return out


def fig_d(root: str, R: Dict[str, dict]) -> List[str]:
    from matplotlib.lines import Line2D

    dss = list(R.keys())
    fig = plt.figure(figsize=(13.6, 7.8))
    gs = fig.add_gridspec(2, 2, left=0.07, right=0.985, top=0.86, bottom=0.095, hspace=0.36, wspace=0.2)
    xinfo = {
        "item": "popularity group of the held-out item (train-frequency deciles, merged in pairs)",
        "user": "history length of the user (number of past items)",
    }
    for row, metric in enumerate(("HR10", "NDCG10")):
        lim = 0.0
        for gname in ("item", "user"):
            for ds in dss:
                _, lo, hi = R[ds]["groups"][gname][metric]["gain_full"]
                lim = max(lim, finite_max(np.abs(lo)), finite_max(np.abs(hi)))
        lim = 100.0 * lim if lim > 0 else 1.0
        for col, gname in enumerate(("item", "user")):
            ax = fig.add_subplot(gs[row, col])
            frame(ax)
            labels = [""] * 2
            for ds in dss:
                G = R[ds]["groups"][gname]
                gm = G[metric]
                labels = G["labels"]
                ng = len(G["n"])
                x = np.arange(ng)
                pf, lf, hf = (np.asarray(v, dtype=np.float64) for v in gm["gain_full"])
                pr = np.asarray(gm["gain_raw"][0], dtype=np.float64)
                ax.fill_between(x, 100.0 * lf, 100.0 * hf, color=DS_COLOR[ds], alpha=0.16, lw=0)
                ax.plot(x, 100.0 * pf, color=DS_COLOR[ds], lw=2.0, marker="o", ms=4.2, mec="white", mew=0.8,
                        label=DS_LABEL[ds], zorder=4)
                ax.plot(x, 100.0 * pr, color=DS_COLOR[ds], lw=0.9, marker="^", ms=3.4, zorder=3)
            ax.axhline(0.0, color=GREY, lw=0.7, ls=(0, (4, 3)))
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels)
            ax.set_xlim(-0.4, len(labels) - 0.6)
            ax.set_ylim(-0.4 * lim, 1.3 * lim)
            ax.set_ylabel("%s gain over DIGER (pp)" % ("HR@10" if metric == "HR10" else "NDCG@10"))
            ax.set_xlabel(xinfo[gname])
    panel_title(fig, fig.axes[0], "(a) by target popularity")
    panel_title(fig, fig.axes[1], "(b) by user history length")
    handles, labels = fig.axes[0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="#555555", lw=2.0, marker="o", ms=4.2, mec="white", mew=0.8))
    labels.append("full model (band: 95% CI)")
    handles.append(Line2D([0], [0], color="#555555", lw=0.9, marker="^", ms=3.4))
    labels.append("RawBeam (generator only)")
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.07, 0.995), ncol=5, frameon=False,
               handlelength=2.0, columnspacing=1.4, borderaxespad=0.0)
    out = []
    for ext in ("pdf", "png"):
        out.append(os.path.join(root, "figD_group_accuracy.%s" % ext))
        fig.savefig(out[-1], dpi=220)
    plt.close(fig)
    return out


def write_plot_data(root: str, R: Dict[str, dict]) -> str:
    out = os.path.join(root, "plot_data")
    os.makedirs(out, exist_ok=True)
    dss = list(R.keys())
    L: List[str] = []

    ndc = len(R[dss[0]]["expo"]["share"]["diger"])
    rows = []
    for d in range(ndc):
        row: Dict[str, object] = {"popularity_decile": d + 1}
        for ds in dss:
            p, lo, hi = R[ds]["expo"]["d_full"]
            pr = R[ds]["expo"]["d_raw"][0]
            nm = DS_LABEL[ds]
            row[nm + "_full_minus_DIGER_pp"] = 100.0 * p[d]
            row[nm + "_full_lo_pp"] = 100.0 * lo[d]
            row[nm + "_full_hi_pp"] = 100.0 * hi[d]
            row[nm + "_RawBeam_minus_DIGER_pp"] = 100.0 * pr[d]
        rows.append(row)
    wr_csv(os.path.join(out, "figC_a_exposure_change.csv"), rows)
    y9 = [min(0.0, -finite_max([100.0 * np.abs(R[ds]["expo"]["d_full"][1][:ndc - 1]) for ds in dss])),
          max(0.0, finite_max([100.0 * R[ds]["expo"]["d_full"][2][:ndc - 1] for ds in dss]))]
    y10 = [min(0.0, -finite_max([100.0 * np.abs(R[ds]["expo"]["d_full"][1][-1]) for ds in dss])),
           max(0.0, finite_max([100.0 * R[ds]["expo"]["d_full"][2][-1] for ds in dss]))]

    rows = []
    for ds in dss:
        mv = R[ds]["moved"]["field"]
        row: Dict[str, object] = {"dataset": DS_LABEL[ds], "slots_swapped_per_user": mv["slots_per_user"]["out"]}
        for pre, key in (("hit_rate", "hit"), ("discounted_hit", "dc")):
            for k, suf in (("out", "swapped_out"), ("in", "swapped_in")):
                p, lo, hi = mv[k][key]
                row["%s_%s_pct" % (pre, suf)] = 100.0 * p
                row["%s_%s_lo_pct" % (pre, suf)] = 100.0 * lo
                row["%s_%s_hi_pct" % (pre, suf)] = 100.0 * hi
            row[pre + "_stay_pct"] = 100.0 * mv["stay"][key][0]
        rows.append(row)
    wr_csv(os.path.join(out, "figC_bc_swapped_slots.csv"), rows)

    files_d = []
    for gname, gtxt in (("item", "item_popularity"), ("user", "history_length")):
        for metric in ("HR10", "NDCG10"):
            rows = []
            for i in range(max(len(R[ds]["groups"][gname]["n"]) for ds in dss)):
                row = {"group": i + 1}
                for ds in dss:
                    G = R[ds]["groups"][gname]
                    if i >= len(G["n"]):
                        continue
                    gf = [np.asarray(v, dtype=np.float64) for v in G[metric]["gain_full"]]
                    gr = [np.asarray(v, dtype=np.float64) for v in G[metric]["gain_raw"]]
                    nm = DS_LABEL[ds]
                    row[nm + "_group_label"] = G["labels"][i]
                    row[nm + "_n_users"] = G["n"][i]
                    row[nm + "_full_pp"] = 100.0 * gf[0][i]
                    row[nm + "_full_lo_pp"] = 100.0 * gf[1][i]
                    row[nm + "_full_hi_pp"] = 100.0 * gf[2][i]
                    row[nm + "_RawBeam_pp"] = 100.0 * gr[0][i]
                    row[nm + "_RawBeam_lo_pp"] = 100.0 * gr[1][i]
                    row[nm + "_RawBeam_hi_pp"] = 100.0 * gr[2][i]
                rows.append(row)
            fn = "figD_%s_by_%s.csv" % (metric, gtxt)
            wr_csv(os.path.join(out, fn), rows)
            files_d.append((fn, metric, gname))

    c = DS_COLOR
    L.append("图 C、图 D 各面板画的数据    （和 figC_exposure_flow、figD_group_accuracy 出自同一份结果）")
    L.append("颜色：Beauty %s，Instruments %s，Yelp %s。pp = 百分点。区间都是按用户的配对 bootstrap 95%% 区间（%d 次）。" % (
        c["beauty"], c["instruments"], c["yelp"], int(R[dss[0]]["boot"])))
    L.append("每个 csv 第一行是列名，数据集的名字是列名的前缀。重新生成：python -u run_exposure_analysis.py --stage analysis（约 40 秒，不用重新导出）。")
    L.append("")
    L.append("[图 C(a)] figC_a_exposure_change.csv")
    L.append("  一行一个流行度十分位（1 最冷门，10 最热门）。每个数据集画三样：")
    L.append("    条形：<数据集>_full_minus_DIGER_pp，误差线从 <数据集>_full_lo_pp 到 <数据集>_full_hi_pp；")
    L.append("    黑色短横：<数据集>_RawBeam_minus_DIGER_pp（只换生成器），画在条形正中，长度约为条形宽度的八成。")
    L.append("  版式：十分位 1～9 画在左边一大格，十分位 10 单独画在右边一小格（宽度约等于左边一格的 1.5 个十分位），两格之间断轴："
             "左格纵轴约 %.2f 到 %.2f pp，右格约 %.2f 到 %.2f pp，右格的纵轴不标数字；0 处一条横线。" % (
                 y9[0] - 0.12 * (y9[1] - y9[0]) - 1e-9, y9[1] + 0.12 * (y9[1] - y9[0]) + 1e-9,
                 y10[0] - 0.12 * (y10[1] - y10[0]) - 1e-9, y10[1] + 0.12 * (y10[1] - y10[0]) + 1e-9))
    L.append("")
    L.append("[图 C(b)(c)] figC_bc_swapped_slots.csv")
    L.append("  一行一个数据集。比较的是同一个生成器（端到端模型）下，树场重排（RawBeam → 完整模型）换掉了哪些槽位。")
    L.append("  图 C(b)：每个数据集两根条加误差线，hit_rate_swapped_out_pct（橙色 #E69F00，组内偏左）和 hit_rate_swapped_in_pct（绿色 #009E73，偏右），"
             "误差线从 _lo_pct 到 _hi_pct；条形上方写数值（两位小数）；这一组上方一个小框写 “stay: x%”，x 是 hit_rate_stay_pct（没动的槽位）。")
    L.append("  图 C(c)：画法相同，列名换成 discounted_hit_…。")
    L.append("  横轴每组下面写数据集名和 “x slots/user”，x 是 slots_swapped_per_user。")
    L.append("")
    L.append("[图 D] " + "、".join(f for f, _m, _g in files_d))
    L.append("  一行一个分组，五个组人数相同（各数据集的分界不同，见 <数据集>_group_label）；item_popularity 是按目标物品在训练集里的流行度分组，history_length 是按用户历史长度分组。")
    L.append("  每个数据集：粗线加圆点 <数据集>_full_pp（完整模型 − DIGER），两侧的浅色带画在 <数据集>_full_lo_pp 和 <数据集>_full_hi_pp 之间；"
             "细线加三角 <数据集>_RawBeam_pp（只换生成器）。0 处一条灰色虚线。")
    L.append("  <数据集>_RawBeam_lo_pp、_RawBeam_hi_pp、_n_users 图上没画。")
    with open(os.path.join(out, "README.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    log("[exposure] 画图用的数据写在 %s（每个面板一个表，说明见 README.txt）" % out)
    return out


def read_notes(R: Dict[str, dict]) -> List[str]:
    out: List[str] = []
    for ds in R:
        p, lo, hi = R[ds]["expo"]["d_full"]
        mv = R[ds]["moved"]["field"]
        gi = R[ds]["groups"]["item"]
        gu = R[ds]["groups"]["user"]
        out.append(
            "%s：最热十分位的曝光份额 %+.2f pp [%+.2f, %+.2f]，最冷五个十分位合计 %+.2f pp（RawBeam：%+.2f pp、%+.2f pp）。"
            % (DS_LABEL[ds], 100.0 * p[-1], 100.0 * lo[-1], 100.0 * hi[-1], 100.0 * p[:5].sum(),
               100.0 * R[ds]["expo"]["d_raw"][0][-1], 100.0 * R[ds]["expo"]["d_raw"][0][:5].sum()))
        out.append(
            "    树场重排（同一个生成器）每个用户换掉 %.2f 个槽位（%.0f%% 的用户换了 1～2 个，%.0f%% 没换）；换出的槽位里 %.1f%% 是最热十分位的物品，"
            "换入的槽位里 %.1f%% 是长尾物品、%.1f%% 来自最热十分位；换出槽位命中率 %.2f%% [%+.2f, %+.2f]，换入 %.2f%% [%+.2f, %+.2f]，不动 %.2f%%；"
            "折扣命中率换出 %.2f%%、换入 %.2f%%、不动 %.2f%%；HR@10 变化 %+.4f，NDCG@10 变化 %+.4f。"
            % (mv["slots_per_user"]["out"], 100.0 * mv["users_swap12"], 100.0 * mv["users_no_swap"],
               100.0 * mv["out"]["top10"][0], 100.0 * mv["in"]["tail"][0], 100.0 * mv["in"]["top10"][0],
               100.0 * mv["out"]["hit"][0], 100.0 * mv["out"]["hit"][1], 100.0 * mv["out"]["hit"][2],
               100.0 * mv["in"]["hit"][0], 100.0 * mv["in"]["hit"][1], 100.0 * mv["in"]["hit"][2],
               100.0 * mv["stay"]["hit"][0], 100.0 * mv["out"]["dc"][0], 100.0 * mv["in"]["dc"][0], 100.0 * mv["stay"]["dc"][0],
               mv["hr_decomp"]["total"], mv["ndcg_decomp"]["total"]))
        for gname, G, lab, order in (
            ("item", gi, "按目标物品流行度分组", "从最冷门到最热门"),
            ("user", gu, "按用户历史长度分组", "从最短到最长"),
        ):
            for metric in ("HR10", "NDCG10"):
                pf, lf, hf = G[metric]["gain_full"]
                pr = G[metric]["gain_raw"][0]
                out.append(
                    "    %s的 %s 增益（%s）：%s pp；95%% 区间半宽最大 %.2f pp（RawBeam：%s pp）。"
                    % (lab, "HR@10" if metric == "HR10" else "NDCG@10", order,
                       " / ".join("%+.2f" % (100.0 * v) for v in pf),
                       100.0 * max(max(abs(x - z), abs(y - z)) for x, y, z in zip(lf, hf, pf)),
                       " / ".join("%+.2f" % (100.0 * v) for v in pr)))
    return out


def write_summary(root: str, R: Dict[str, dict], figs: List[str], checks: Optional[dict] = None) -> str:
    dss = list(R.keys())
    L: List[str] = []
    a = L.append
    a("实验二：曝光去向与分组精度    （%s 生成）" % time.strftime("%Y-%m-%d %H:%M"))
    if any(R[ds]["fake"] for ds in dss):
        a("注意：这里有假数据或部分导出（fake），下面的数不能用在稿子里。")
    a("用户：各数据集的全量测试用户。区间 = 按用户的配对 bootstrap 95%% 区间（%d 次）。pp = 百分点。" % R[dss[0]]["boot"])
    a("RawBeam = 同一个端到端模型 200 束候选按束分数取前 10（只换生成器）；Full = 树场重排后的前 10（完整模型）。")
    a("换入换出有三张表：表 3 是树场重排自己换了什么（RawBeam → Full，同一个生成器）；表 4 是只换生成器（DIGER → RawBeam）；表 5 是整体（DIGER → Full）。")
    a("")
    a("表 1  整体指标（由逐用户的前 10 重算）")
    a("%-12s %-8s %8s %9s %9s %9s %9s %7s %8s" % ("数据集", "方法", "用户数", "HR@10", "NDCG@10", "SNIPS", "Coverage", "Gini", "长尾占比"))
    for ds in dss:
        for name, lab in (("diger", "DIGER"), ("raw", "RawBeam"), ("full", "Full")):
            m = R[ds]["metrics"][name]
            a("%-12s %-8s %8d %9.4f %9.4f %9.4f %9.4f %7.4f %8.4f" % (
                DS_LABEL[ds], lab, R[ds]["n"], m["HR10"], m["NDCG10"], m["HR10_snips"], m["coverage"], m["gini"], m["tail_frac_recs"]))
        for metric in ("HR10", "NDCG10"):
            for pair in ("raw", "full"):
                p, lo, hi = R[ds]["overall"]["%s_%s" % (metric, pair)]
                a("%-12s %-8s %s − DIGER  %+6.2f pp  95%% 区间 [%+6.2f, %+6.2f]" % (
                    "", "RawBeam" if pair == "raw" else "Full", "HR@10" if metric == "HR10" else "NDCG@10", 100.0 * p, 100.0 * lo, 100.0 * hi))
        ck = (checks or {}).get(ds)
        if ck and not ck.get("partial"):
            g = ck.get("gamma") or {}
            a("    原生 gamma：均值 %.3f，中位数 %.3f，5%%～95%% 分位 %.3f～%.3f（范围 %.2f～%.2f）；贴着上界（离上界不到量程的 1%%）的用户占 %.1f%%，"
              "不到 5%% 的占 %.1f%%；贴着下界的占 %.1f%%" % (
                g.get("mean", float("nan")), g.get("median", float("nan")), g.get("p05", float("nan")), g.get("p95", float("nan")),
                g.get("gmin", float("nan")), g.get("gmax", float("nan")), 100.0 * g.get("at_hi", float("nan")),
                100.0 * g.get("near_hi", float("nan")), 100.0 * g.get("near_lo", float("nan"))))
            d1 = ck.get("max_abs_diff_vs_run_table", {})
            d2 = ck.get("max_abs_diff_vs_main_csv", {})
            a("    导出时与主结果表的逐格对照（五列的最大差，四舍五入到四位小数就相同的话应不超过 5e-5）：RawBeam %.1e，完整模型 %.1e%s" % (
                d1.get("raw", float("nan")), d1.get("full", float("nan")),
                ("；与主脚本写出的结果文件逐位对照：RawBeam %.1e，完整模型 %.1e" % (d2.get("raw", float("nan")), d2.get("full", float("nan")))) if d2 else "；本机没有主脚本的结果文件，没做逐位对照"))
        a("-" * 100)
    a("")
    a("表 2  曝光份额按物品流行度十分位（%），1 最冷门、10 最热门")
    for ds in dss:
        sh = R[ds]["expo"]["share"]
        p, lo, hi = R[ds]["expo"]["d_full"]
        pr = R[ds]["expo"]["d_raw"][0]
        a("%s" % DS_LABEL[ds])
        for name, lab in (("diger", "  DIGER"), ("raw", "  RawBeam"), ("full", "  Full")):
            a("  %-18s" % lab + " ".join("%6.2f" % (100.0 * v) for v in sh[name]) + "   长尾物品占 %5.1f%%" % (100.0 * R[ds]["expo"]["tail_share"][name]))
        a("  %-18s" % "  Full − DIGER(pp)" + " ".join("%+6.2f" % (100.0 * v) for v in p))
        a("  %-18s" % "    区间下界" + " ".join("%+6.2f" % (100.0 * v) for v in lo))
        a("  %-18s" % "    区间上界" + " ".join("%+6.2f" % (100.0 * v) for v in hi))
        a("  %-18s" % "  RawBeam − DIGER" + " ".join("%+6.2f" % (100.0 * v) for v in pr))
    a("")
    for tab, pair in ((3, "field"), (4, "raw"), (5, "full")):
        head = PAIR_NAME[pair][0]
        a("表 %da  %s：槽位的去向和命中率" % (tab, head))
        a("%-12s %7s %7s %7s %8s   %-22s %-22s %s" % ("数据集", "换出/人", "换入/人", "不动/人", "没换的人", "换出命中率% [95%区间]", "换入命中率% [95%区间]", "不动命中率%"))
        for ds in dss:
            mv = R[ds]["moved"][pair]
            a("%-12s %7.2f %7.2f %7.2f %7.1f%%   %5.2f %-18s %5.2f %-18s %5.2f" % (
                DS_LABEL[ds], mv["slots_per_user"]["out"], mv["slots_per_user"]["in"], mv["slots_per_user"]["stay"],
                100.0 * mv["users_no_swap"], 100.0 * mv["out"]["hit"][0], ci_txt(100.0 * mv["out"]["hit"][1], 100.0 * mv["out"]["hit"][2]),
                100.0 * mv["in"]["hit"][0], ci_txt(100.0 * mv["in"]["hit"][1], 100.0 * mv["in"]["hit"][2]), 100.0 * mv["stay"]["hit"][0]))
        a("表 %db  %s：折扣命中率（NDCG@10 的贡献）、换动物品的构成、指标变化的分解" % (tab, head))
        a("%-12s %-22s %-22s %-22s %8s %8s %8s %8s   %9s %9s %9s" % (
            "数据集", "换出折扣% [区间]", "换入折扣% [区间]", "不动折扣% [区间]", "不动(旧名次)", "换出长尾%", "换入长尾%", "换出最热%", "HR变化", "NDCG变化", "其中不动项"))
        for ds in dss:
            mv = R[ds]["moved"][pair]
            a("%-12s %5.2f %-18s %5.2f %-18s %5.2f %-18s %8.2f %8.1f %8.1f %8.1f   %+9.4f %+9.4f %+9.4f" % (
                DS_LABEL[ds], 100.0 * mv["out"]["dc"][0], ci_txt(100.0 * mv["out"]["dc"][1], 100.0 * mv["out"]["dc"][2]),
                100.0 * mv["in"]["dc"][0], ci_txt(100.0 * mv["in"]["dc"][1], 100.0 * mv["in"]["dc"][2]),
                100.0 * mv["stay"]["dc"][0], ci_txt(100.0 * mv["stay"]["dc"][1], 100.0 * mv["stay"]["dc"][2]),
                100.0 * mv["stay"]["dc_a"][0], 100.0 * mv["out"]["tail"][0], 100.0 * mv["in"]["tail"][0], 100.0 * mv["out"]["top10"][0],
                mv["hr_decomp"]["total"], mv["ndcg_decomp"]["total"], mv["ndcg_decomp"]["stay_move"]))
        a("    （HR变化、NDCG变化是换之后减换之前，单位是每个用户的平均命中；“换出最热%%”是换出槽位里最热十分位物品的占比；"
          "换入槽位里最热十分位物品的占比：%s）"
          % "，".join("%s %.1f%%" % (DS_LABEL[ds], 100.0 * R[ds]["moved"][pair]["in"]["top10"][0]) for ds in dss))
        a("")
    tabs = (
        ("item", "HR10", "HR@10", "a"), ("item", "NDCG10", "NDCG@10", "b"),
        ("user", "HR10", "HR@10", "c"), ("user", "NDCG10", "NDCG@10", "d"),
    )
    glabel = {
        "item": "按目标物品流行度分组（十分位两两合并，1-2 最冷门）",
        "user": "按用户历史长度分组（件数，从短到长）",
    }
    for gname, key, metric, sub in tabs:
        a("表 6%s  %s：组内平均的 %s（%%），以及相对 DIGER 的增益（pp，方括号是 95%% 区间）" % (sub, glabel[gname], metric))
        a("%-11s %-8s %7s   %7s %7s %7s   %-24s %s" % ("数据集", "组", "用户数", "DIGER", "RawBeam", "Full", "Full − DIGER", "RawBeam − DIGER"))
        for ds in dss:
            G = R[ds]["groups"][gname][key]
            pf, lf, hf = G["gain_full"]
            pr, lr, hr = G["gain_raw"]
            for j in range(len(R[ds]["groups"][gname]["n"])):
                a("%-11s %-8s %7d   %7.2f %7.2f %7.2f   %+6.2f %-18s %+6.2f %s" % (
                    DS_LABEL[ds] if j == 0 else "", str(R[ds]["groups"][gname]["labels"][j]) or "-", R[ds]["groups"][gname]["n"][j],
                    100.0 * G["diger"][j], 100.0 * G["raw"][j], 100.0 * G["full"][j],
                    100.0 * pf[j], ci_txt(100.0 * lf[j], 100.0 * hf[j]), 100.0 * pr[j], ci_txt(100.0 * lr[j], 100.0 * hr[j])))
        a("")
    a("读图要点（从上面的数字里直接读出来的，写稿子之前要自己再对一遍）")
    for line in read_notes(R):
        a("  " + line)
    a("")
    a("图：%s" % "；".join(os.path.basename(p) for p in figs))
    path = os.path.join(root, "exposure_summary.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    return path


def selfcheck(opt) -> bool:
    t0 = time.perf_counter()
    state = {"pass": 0, "fail": 0}

    def chk(cond: bool, msg: str) -> bool:
        state["pass" if cond else "fail"] += 1
        log(("  PASS  " if cond else "  FAIL  ") + msg)
        return bool(cond)

    rng = np.random.default_rng(0)
    data = []
    for ds in opt.datasets:
        ids, tgt = load_diger(ds, opt.diger_dir)
        pop, hist_len = load_pop(ds)
        data.append((ds, ids, pad10(ids), tgt, pop, hist_len))
    ns = int(opt.check_users)

    log("[自检] 第 1/7 组：DIGER 缓存的前 10 复现主结果表的 DIGER 行（五列，保留四位小数）")
    for ds, ids, A, tgt, pop, hist_len in data:
        m = metrics_of(A, tgt, pop)
        diff = max(abs(m[k] - PAPER_DIGER[ds][j]) for j, k in enumerate(METRIC_KEYS))
        chk(diff <= 5e-5, "%s：最大差 %.1e（HR@10 %.4f，NDCG@10 %.4f，SNIPS %.4f，Coverage %.4f，Gini %.4f）" % (
            DS_LABEL[ds], diff, m["HR10"], m["NDCG10"], m["HR10_snips"], m["coverage"], m["gini"]))

    log("[自检] 第 2/7 组：逐用户的命中和折扣命中，均值就是 compute_slate_metrics 的 HR@10 和 NDCG@10")
    Lt = np.zeros((4, 10), dtype=np.int64)
    Lt[0, 0], Lt[1, 9], Lt[2, 3], Lt[3, 2] = 7, 7, 7, 8
    hh, vv = hit_ndcg(Lt, np.array([7, 7, 7, 7]))
    chk(np.array_equal(hh, [1.0, 1.0, 1.0, 0.0]) and np.array_equal(vv, [1.0, 1.0 / math.log2(11), 1.0 / math.log2(5), 0.0]),
        "手写的四个例子：目标在第 1、10、4 位，以及不在列表里")
    for ds, ids, A, tgt, pop, hist_len in data:
        h, v = hit_ndcg(A, tgt)
        m = metrics_of(A, tgt, pop)
        d1, d2 = abs(h.mean() - m["HR10"]), abs(v.mean() - m["NDCG10"])
        chk(d1 <= 1e-12 and d2 <= 1e-12, "%s：差 %.1e 和 %.1e" % (DS_LABEL[ds], d1, d2))

    log("[自检] 第 3/7 组：按物品流行度十分位数槽位")
    for ds, ids, A, tgt, pop, hist_len in data:
        E = slot_counts(A, pop.bucket, 10)
        ok = np.array_equal(E.sum(axis=1), (A > 0).sum(axis=1))
        for u in range(min(200, len(A))):
            ok = ok and np.array_equal(np.bincount(pop.bucket[A[u][A[u] > 0]], minlength=10), E[u])
        chk(ok, "%s：每个用户的槽位数对得上，前 200 个用户与逐个直接数的相同" % DS_LABEL[ds])

    log("[自检] 第 4/7 组：换出 / 换入 / 不动的分解满足恒等式")
    saved: Dict[str, tuple] = {}
    for ds, ids, A, tgt, pop, hist_len in data:
        As, ts = A[:ns], tgt[:ns]
        hA, vA = hit_ndcg(As, ts)
        s0 = swap_stats(As, As, ts, pop)
        chk(np.all(s0["cnt"]["out"] == 0) and np.all(s0["cnt"]["in"] == 0) and np.array_equal(s0["hit"]["stay"], hA)
            and np.array_equal(s0["dc"]["stay"], vA) and np.array_equal(s0["stay_dc_a"], vA),
            "%s：同一张列表对自己，没有换出换入，不动槽位的命中和折扣就是列表自己的" % DS_LABEL[ds])
        B = As[:, ::-1]
        s1 = swap_stats(As, B, ts, pop)
        hB, vB = hit_ndcg(B, ts)
        d = float(np.abs(s1["dc"]["stay"] - s1["stay_dc_a"] - (vB - vA)).max())
        chk(np.all(s1["cnt"]["out"] == 0) and np.all(s1["cnt"]["in"] == 0) and np.array_equal(s1["hit"]["stay"], hB) and d <= 1e-15,
            "%s：只把顺序倒过来，NDCG 的变化全部来自不动槽位的名次（最大差 %.1e）" % (DS_LABEL[ds], d))
        C_ = As.copy()
        pool = np.flatnonzero(pop.nz)
        for u in range(len(As)):
            pos = np.flatnonzero(As[u] > 0)
            if pos.size == 0:
                continue
            cur = set(As[u].tolist()) | {int(ts[u])}
            for jj in rng.choice(pos, size=min(2, pos.size), replace=False):
                new = int(pool[rng.integers(0, len(pool))])
                while new in cur:
                    new = int(pool[rng.integers(0, len(pool))])
                C_[u, jj] = new
                cur.add(new)
        s2 = swap_stats(As, C_, ts, pop)
        hC, vC = hit_ndcg(C_, ts)
        d = float(np.abs(s2["dc"]["in"] + s2["dc"]["stay"] - s2["dc"]["out"] - s2["stay_dc_a"] - (vC - vA)).max())
        chk(np.array_equal(s2["cnt"]["out"], s2["cnt"]["in"]) and np.array_equal(s2["cnt"]["out"] + s2["cnt"]["stay"], (As > 0).sum(axis=1))
            and np.array_equal(s2["hit"]["in"] - s2["hit"]["out"], hC - hA) and d <= 1e-15 and s2["dup"] == 0,
            "%s：每个用户换掉 1～2 个槽位：换出数 = 换入数；HR 的变化 = 换入命中 − 换出命中；"
            "NDCG 的变化 = 换入 − 换出 + 不动槽位的名次变化（最大差 %.1e）" % (DS_LABEL[ds], d))
        saved[ds] = (hA, hC)

    log("[自检] 第 5/7 组：分组")
    for ds, ids, A, tgt, pop, hist_len in data:
        As, ts, hl = A[:ns], tgt[:ns], hist_len[:ns]
        hA, vA = hit_ndcg(As, ts)
        gi = item_groups(ts, pop.bucket, 5)
        gu, lab = user_groups(hl, 5)
        sizes = np.bincount(gu)
        ok = bool(np.all(np.diff(gu[np.argsort(hl, kind="stable")]) >= 0))
        for arr in (hA, vA):
            for g in (gi, gu):
                ok = ok and abs(sum(arr[g == j].sum() for j in range(int(g.max()) + 1)) / len(arr) - arr.mean()) <= 1e-12
        chk(np.array_equal(gi, np.minimum(pop.bucket[ts] // 2, 4)), "%s：目标物品的分组就是十分位两两合并（各组用户数 %s）" % (
            DS_LABEL[ds], " / ".join("%d" % int((gi == j).sum()) for j in range(5))))
        chk(len(sizes) <= 5 and sizes.min() > 0 and sizes.sum() == len(gu) and all(lab) and ok,
            "%s：历史长度分成 %d 组（%s），都非空、随长度单调；各组均值按用户数加权等于整体指标" % (
                DS_LABEL[ds], len(sizes), " / ".join(lab)))

    log("[自检] 第 6/7 组：配对 bootstrap")
    for ds, ids, A, tgt, pop, hist_len in data:
        hA, hC = saved[ds]
        n = int(len(hA))
        cols = lambda: Cols(n)
        C = cols()
        C.add("ones", np.ones(n)), C.add("hA", hA), C.add("hC", hC), C.add("hI", hA.copy())
        C.run(PairedBoot(n, 400, 123, 100))
        C2 = cols()
        C2.add("ones", np.ones(n)), C2.add("hA", hA), C2.add("hC", hC), C2.add("hI", hA.copy())
        C2.run(PairedBoot(n, 400, 123, 250))
        chk(np.array_equal(C.S["hA"], C2.S["hA"]) and np.all(C.S["ones"] == float(n)),
            "%s：同一个种子两次重抽样逐位相同（分块大小不同也一样），每次都是 n 个用户" % DS_LABEL[ds])
        idx = np.random.default_rng(123).integers(0, n, size=(3, n))
        pt = float(hC.mean() - hA.mean())
        bb = C.boot_ratio("hC", "ones") - C.boot_ratio("hA", "ones")
        chk(np.allclose(hC[idx].mean(axis=1) - hA[idx].mean(axis=1), bb[:3], rtol=0.0, atol=1e-15)
            and abs(C.pt_ratio("hC", "ones") - C.pt_ratio("hA", "ones") - pt) <= 1e-15,
            "%s：前三次重抽样与按下标直接重算的结果相同，点估计相同" % DS_LABEL[ds])
        lo, hi = float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))
        se = float(bb.std(ddof=1)) / math.sqrt(len(bb))
        z = C.boot_ratio("hI", "ones") - C.boot_ratio("hA", "ones")
        chk(lo <= pt <= hi and hi > lo and abs(float(bb.mean()) - pt) <= 6.0 * se and np.all(z == 0.0),
            "%s：增益 %+.4f，区间 [%+.4f, %+.4f] 包住它，重抽样均值离它 %.2f 个标准误；两张列表相同时增益恒为 0" % (
                DS_LABEL[ds], pt, lo, hi, abs(float(bb.mean()) - pt) / max(se, 1e-15)))

    log("[自检] 第 7/7 组：列表与数组来回转换")
    for ds, ids, A, tgt, pop, hist_len in data:
        ref = [[int(x) for x in row[:10] if x > 0] for row in ids[:500]]
        chk(lists_of(A[:500]) == ref and all(len(set(r)) == len(r) for r in ref),
            "%s：前 500 个用户的前 10 去掉补位后与缓存一致，一个列表里没有重复物品" % DS_LABEL[ds])

    log("[exposure] 自检：%d 项通过，%d 项失败，用时 %d 秒" % (state["pass"], state["fail"], round(time.perf_counter() - t0)))
    return state["fail"] == 0


def smoke(opt) -> int:
    tmp = tempfile.mkdtemp(prefix="exposure_smoke_")
    try:
        root, export_dir = os.path.join(tmp, "out"), os.path.join(tmp, "export")
        os.makedirs(export_dir)
        n_use = min(int(opt.max_users), 10 ** 9) if opt.max_users else 3000
        rng = np.random.default_rng(7)
        for ds in opt.datasets:
            ids, tgt = load_diger(ds, opt.diger_dir)
            pop, hist_len = load_pop(ds)
            ids, tgt, hist_len = ids[:n_use], tgt[:n_use], hist_len[:n_use]
            A = pad10(ids)
            R, F = A.copy(), A.copy()
            pool = np.flatnonzero(pop.nz)
            pool_cold = np.flatnonzero(pop.nz & (pop.bucket <= 2))
            for u in range(len(A)):
                pos = np.flatnonzero(A[u] > 0)
                if pos.size < 3:
                    continue
                cur = set(A[u].tolist())
                for jj in rng.choice(pos, size=2, replace=False):
                    new = int(pool[rng.integers(0, len(pool))])
                    while new in cur:
                        new = int(pool[rng.integers(0, len(pool))])
                    R[u, jj] = new
                    cur.add(new)
                F[u] = np.roll(R[u], 1)
                new = int(pool_cold[rng.integers(0, len(pool_cold))])
                while new in cur:
                    new = int(pool_cold[rng.integers(0, len(pool_cold))])
                F[u, -1] = new
            np.savez(
                os.path.join(export_dir, "%s_e2e_test.npz" % ds), raw10=R.astype(np.int32), full10=F.astype(np.int32),
                gamma=rng.uniform(1.0, 2.0, len(A)).astype(np.float32), hist_len=hist_len, target_item_ids=tgt, fake=np.int64(1),
            )
        opt.export_dir, opt.out_root = export_dir, root
        opt.boot = 300 if int(opt.boot) == int(CFG["boot"]) else int(opt.boot)
        res_all: Dict[str, dict] = {}
        for ds in opt.datasets:
            res = analyze_dataset(ds, load_export(ds, opt), opt, opt.boot, int(opt.boot_seed), fake=True, max_users=n_use)
            write_tables(root, res)
            wr_json(os.path.join(root, "result_%s.json" % ds), {k: v for k, v in res.items() if not k.startswith("_")})
            res_all[ds] = res
        figs = fig_c(root, res_all) + fig_d(root, res_all)
        path = write_summary(root, res_all, figs)
        ok = True
        for ds, res in res_all.items():
            mv = res["moved"]["full"]
            p = np.asarray(res["expo"]["d_full"][0])
            ok = ok and np.isfinite(p).all() and abs(p.sum()) <= 1e-9
            ok = ok and abs(mv["hr_decomp"]["in"] - mv["hr_decomp"]["out"] - mv["hr_decomp"]["total"]) <= 1e-12
            ok = ok and abs(mv["ndcg_decomp"]["in"] - mv["ndcg_decomp"]["out"] + mv["ndcg_decomp"]["stay_move"] - mv["ndcg_decomp"]["total"]) <= 1e-12
            ok = ok and all(np.isfinite(res["overall"][k]).all() for k in res["overall"])
            ok = ok and all(os.path.isfile(f) for f in figs)
        with open(path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
        log("[exposure] 冒烟：分析、画图、汇总都跑完了（%s），恒等式核对 %s" % (
            "，".join("%s %d 个用户" % (DS_LABEL[ds], res["n"]) for ds, res in res_all.items()), "通过" if ok else "没通过"))
        for line in lines[:6]:
            log("    " + line)
        if opt.keep_smoke:
            log("[exposure] 冒烟的输出留在 %s" % tmp)
        return 0 if ok else 1
    finally:
        if tmp and not opt.keep_smoke:
            shutil.rmtree(tmp, ignore_errors=True)


def smoke_export(opt, device) -> int:
    import copy
    import torch
    import run_e2e_hparam as hp

    abl, base_e2e = hp.abl, hp.base_e2e
    tmp = tempfile.mkdtemp(prefix="exposure_export_smoke_")
    try:
        ck_dir, export_dir = os.path.join(tmp, "ckpt"), os.path.join(tmp, "export")
        os.makedirs(ck_dir)
        os.makedirs(export_dir)
        for ds in opt.datasets:
            gmin, gmax, ginit = (float(hp.default_value(ds, k, None)) for k in ("gamma_min", "gamma_max", "init_gamma"))
            torch.manual_seed(0)
            t5, token_embeddings, ctrl = abl.build_models(device, None, True, gmin, gmax, ginit)
            torch.save(
                {"dataset": ds, "epoch": 0, "in_field_stage": True, "t5_state": t5.state_dict(),
                 "token_emb_state": token_embeddings.state_dict(), "ctrl_state": ctrl.state_dict(),
                 "config": copy.deepcopy(base_e2e.CONFIG)},
                os.path.join(ck_dir, "best_e2e_poisson_%s.pt" % ds),
            )
            del t5, token_embeddings, ctrl
        opt.main_ckpt_dir, opt.export_dir, opt.force = ck_dir, export_dir, True
        opt.max_users = int(opt.max_users) or 16
        if stage_export(opt, device):
            log("[exposure] 导出冒烟：导出失败，见上面的报错")
            return 1
        ok = True
        for ds in opt.datasets:
            ex = load_export(ds, opt)
            res = analyze_dataset(ds, ex, opt, 100, int(opt.boot_seed), fake=True, max_users=opt.max_users)
            ok = ok and ex["fake"] and res["n"] == opt.max_users and np.isfinite(ex["gamma"]).all()
            ok = ok and (ex["full10"] > 0).sum(axis=1).tolist() == (ex["raw10"] > 0).sum(axis=1).tolist()
            ok = ok and 0.0 <= res["metrics"]["full"]["HR10"] <= 1.0
            ok = ok and 0.0 <= res["metrics"]["full"]["NDCG10"] <= 1.0
        log("[exposure] 导出冒烟：%s，%d 个用户；重排前后的槽位数逐个用户相同、gamma 都是有限值、导出带 partial 标记：%s" % (
            "，".join(DS_LABEL[ds] for ds in opt.datasets), opt.max_users, "通过" if ok else "没通过"))

        calls: List[list] = []
        orig_csm = base_e2e.compute_slate_metrics

        def _spy(slates, targets, pop_, K=10):
            calls.append([list(s) for s in slates])
            return orig_csm(slates, targets, pop_, K=K)

        for ds in opt.datasets:
            ck = torch.load(os.path.join(ck_dir, "best_e2e_poisson_%s.pt" % ds), map_location="cpu", weights_only=False)
            gmin, gmax, ginit = (float(hp.default_value(ds, k, None)) for k in ("gamma_min", "gamma_max", "init_gamma"))
            t5, token_embeddings, ctrl = abl.build_models(device, None, True, gmin, gmax, ginit)
            t5.load_state_dict(ck["t5_state"])
            token_embeddings.load_state_dict(ck["token_emb_state"])
            ctrl.load_state_dict(ck["ctrl_state"])
            with hp.tiny_root(None):
                d = abl._prepare(ds, device)
            calls.clear()
            base_e2e.compute_slate_metrics = _spy
            try:
                _, _, g_t = base_e2e._evaluate_model(
                    t5, token_embeddings, ctrl, d["item_code"], d["allowed_tables"], d["code_to_item"],
                    d["bench"].test[: opt.max_users], d["pop"], d["tau"], int(hp.default_value(ds, "eval_batch_size", None)),
                    device, False, use_field=True, desc="[%s] main-script check" % ds,
                )
            finally:
                base_e2e.compute_slate_metrics = orig_csm
            ex = load_export(ds, opt)
            fin = np.isfinite(ex["gamma"])
            same = (
                len(calls) >= 2 and calls[-2] == lists_of(ex["raw10"]) and calls[-1] == lists_of(ex["full10"])
                and np.array_equal(np.asarray(g_t, dtype=np.float64), ex["gamma"][fin])
            )
            ok = ok and bool(same)
            log("[exposure] 导出冒烟：%s 与主脚本 _evaluate_model 的结果逐位相同（RawBeam 前 10、树场重排后的前 10、gamma）：%s"
                % (DS_LABEL[ds], "是" if same else "否"))
            del t5, token_embeddings, ctrl, d, ck
        if not ok:
            return 1
        if opt.keep_smoke:
            log("[exposure] 导出冒烟的输出留在 %s" % tmp)
        return 0 if ok else 1
    finally:
        if tmp and not opt.keep_smoke:
            shutil.rmtree(tmp, ignore_errors=True)


def parse_args():
    ap = argparse.ArgumentParser(description="实验二：曝光去向与分组精度。不带参数 = 自检 → 导出 → 分析 + 画图 + 汇总。")
    ap.add_argument("--stage", default="all", choices=["all", "selfcheck", "export", "analysis"])
    ap.add_argument("--datasets", nargs="+", default=list(CFG["datasets"]), choices=list(CFG["datasets"]))
    ap.add_argument("--device", default=None, help="导出用的设备；默认有显卡就用显卡")
    ap.add_argument("--out_root", default=CFG["out_root"])
    ap.add_argument("--diger_dir", default=CFG["diger_dir"])
    ap.add_argument("--main_ckpt_dir", default=CFG["main_ckpt_dir"])
    ap.add_argument("--main_out_root", default=CFG["main_out_root"])
    ap.add_argument("--force", action="store_true", help="已经导出过的数据集也重新导出")
    ap.add_argument("--no_selfcheck", action="store_true", help="跳过自检")
    ap.add_argument("--selfcheck", action="store_true", help="只做自检（等价于 --stage selfcheck）")
    ap.add_argument("--boot", type=int, default=CFG["boot"], help="配对 bootstrap 的重抽样次数（默认 10000）")
    ap.add_argument("--eval_batch_size", type=int, default=0,
                    help="导出时解码的批大小；默认用主脚本的设置（32）。显存小的机器（例如 8 GB）可以调小，例如 8")
    ap.add_argument("--max_users", type=int, default=0, help="只导出前 N 个测试用户（调试用；这种导出带 partial 标记，不能用来出图）")
    ap.add_argument("--smoke", action="store_true", help="用假的前 10 走通分析、画图、汇总（不需要主模型）")
    ap.add_argument("--smoke_export", action="store_true", help="用随机权重的检查点走通导出（不需要主模型）")
    ap.add_argument("--keep_smoke", action="store_true", help="冒烟的输出不删，留在临时目录里")
    ap.add_argument("--check_users", type=int, default=3000, help="自检里逐用户核对用前多少个用户")
    opt = ap.parse_args()
    opt.export_dir = os.path.join(opt.out_root, "export")
    opt.n_deciles = int(CFG["n_deciles"])
    opt.n_item_groups = int(CFG["n_item_groups"])
    opt.n_user_groups = int(CFG["n_user_groups"])
    opt.boot_seed = int(CFG["boot_seed"])
    opt.boot_chunk = int(CFG["boot_chunk"])
    return opt


def main() -> int:
    opt = parse_args()
    if opt.selfcheck:
        opt.stage = "selfcheck"
    if opt.smoke:
        return smoke(opt)
    if opt.smoke_export:
        import torch
        device = torch.device(opt.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        return smoke_export(opt, device)
    if opt.stage in ("all", "selfcheck") and not opt.no_selfcheck:
        if not selfcheck(opt):
            log("[exposure] 自检没过，停在这里。把上面的 FAIL 行发给我。")
            return 1
        if opt.stage == "selfcheck":
            return 0
    if opt.stage in ("all", "export"):
        import torch
        import run_e2e_hparam as hp

        device = torch.device(opt.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        log("[exposure] 第 2 步：导出（设备 %s）" % device)
        failures = stage_export(opt, device)
        if failures:
            log("[exposure] 这些数据集没导出成功：%s。停在这里。" % "、".join(DS_LABEL[ds] for ds in failures))
            log("  检查点在 %s 下吗？第 2 步要在有主模型检查点的那台机器上跑；解决后在同一个目录重敲同一条命令，已经导出的数据集会自动跳过。"
                % opt.main_ckpt_dir)
            return 2
    log("[exposure] 第 3 步：分析 + 画图 + 汇总")
    stage_analysis(opt)
    log("[exposure] 全部完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())