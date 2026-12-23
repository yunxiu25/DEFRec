from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, ROOT_DIR)

from gr.data import build_benchmark
from gr.measure import compute_slate_metrics
from gr.popularity import PopStats
from gr.poisson import solve_field
from tree_field_layer import TreeFieldFunction, _aggregate_internal_s, _two_pass_solve, build_tree_topology

CFG = {
    "datasets": ["beauty", "instruments", "yelp"],
    "cache_dir": os.path.join(ROOT_DIR, "assets", "diger_ckpt"),
    "out_root": os.path.join(ROOT_DIR, "output", "operator_analysis"),
    "e2e_dir": os.path.join(ROOT_DIR, "output", "exposure_analysis", "export"),
    "out_root_e2e": os.path.join(ROOT_DIR, "output", "operator_analysis_e2e"),
    "codebook_dir": os.path.join(ROOT_DIR, "assets", "static_codebooks"),
    "C": 200,
    "sem_levels": 3,
    "tau_q": 0.5,
    "kernel_gammas": (0.3, 1.0, 3.0),
    "gamma_grid": tuple(np.geomspace(0.2, 5.0, 23)),
    "sibling_gammas": tuple(np.geomspace(0.2, 5.0, 13)),
    "n_kernel_users": 1000,
    "n_self_users": 5000,
    "n_sibling_users": 5000,
    "n_jacobi_users": 300,
    "jacobi_sweeps": 80,
    "n_time_users": 200,
    "synthetic_C": (300, 500, 1000, 2000, 5000, 10000),
    "dense_cap_nodes": 7000,
    "seed": 20261213,
}
PAPER_PLUG_G1 = {"beauty": (0.0695, 0.0369, 0.0356, 0.4014, 0.9067),
                 "instruments": (0.1103, 0.0799, 0.0265, 0.3443, 0.9417),
                 "yelp": (0.0395, 0.0210, 0.0184, 0.4500, 0.9028)}
PAPER_SIBLING = {"beauty": 4.839e-11, "instruments": 1.041e-10, "yelp": 2.675e-11}
CODE_MAP = {"beauty": "80", "instruments": "95", "yelp": "194"}
SOURCE = "diger"
SRC_NAME = {"diger": "冻结的 DIGER", "e2e": "端到端模型"}
DS_NAME = {"beauty": "Beauty", "instruments": "Instruments", "yelp": "Yelp"}
DS_COLOR = {"beauty": "#56B4E9", "instruments": "#0072B2", "yelp": "#16385B"}


def log(msg: str) -> None:
    print("[operator] %s" % msg, flush=True)


def wr_csv(path: str, rows: Sequence[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else (json.dumps(r[k]) if isinstance(r[k], (list, tuple, dict)) else r[k]))
                        for k in keys})
    os.replace(tmp, path)


def rd_csv(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cache_file(ds: str, cache_dir: str) -> str:
    if SOURCE == "e2e":
        return os.path.join(cache_dir, "%s_e2e_test.npz" % ds)
    return os.path.join(cache_dir, "%s_cand_c%d.npz" % (ds, CFG["C"]))


def load_ds(ds: str, cache_dir: str) -> dict:
    bench = build_benchmark(data_dir=os.path.join(ROOT_DIR, "dataset", ds), name=ds)
    pop = PopStats(bench.train, item_size=bench.n_items)
    p = cache_file(ds, cache_dir)
    if SOURCE == "e2e" and not os.path.isfile(p):
        raise FileNotFoundError(
            "没有找到端到端模型的候选导出 %s。它由 run_exposure_analysis.py 的第 2 步生成（要有主模型的检查点、用显卡），"
            "跑完后把 output/exposure_analysis/export/ 下的三个文件拷到这台机器的同一个位置。" % p)
    with np.load(p) as z:
        if SOURCE == "e2e":
            if "fake" in z.files and int(z["fake"]) != 0:
                raise ValueError("%s 只是部分导出（--max_users），不能用来做分析，去掉 --max_users 重新导出。" % p)
            if "n_beams" in z.files and int(z["n_beams"]) != int(CFG["C"]):
                raise ValueError("%s 的候选数是 %d，这个脚本按 C=%d 读。" % (p, int(z["n_beams"]), CFG["C"]))
        d = {"ds": ds, "pop": pop, "n_items": int(bench.n_items),
             "tau": float(pop.tau(CFG["tau_q"])),
             "ids": z["cand_item_ids"].astype(np.int64),
             "codes": z["cand_codes"].astype(np.int64),
             "lp": z["cand_total_logp"].astype(np.float64),
             "targets": z["target_item_ids"].astype(np.int64)}
    d["n_users"] = int(len(d["targets"]))
    return d


def user_arrays(d: dict, u: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = d["ids"][u] > 0
    return d["ids"][u][m], d["codes"][u][m], d["lp"][u][m]


def standardize(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    if s.size > 1 and float(s.std()) > 1e-8:
        s = (s - float(s.mean())) / float(s.std())
    return s


def relations(c3: np.ndarray) -> np.ndarray:
    same1 = c3[:, None, 0] == c3[None, :, 0]
    same2 = same1 & (c3[:, None, 1] == c3[None, :, 1])
    same3 = same2 & (c3[:, None, 2] == c3[None, :, 2])
    rel = np.full(c3.shape[:1] * 2, 4, dtype=np.int8)
    rel[same1] = 3
    rel[same2] = 2
    rel[same3] = 1
    np.fill_diagonal(rel, 0)
    return rel


def prefix_tree(cp: np.ndarray) -> Tuple[np.ndarray, int]:
    idx = {(): 0}
    parent = [0]
    for row in cp:
        for lv in range(1, cp.shape[1] + 1):
            pre = tuple(int(x) for x in row[:lv])
            if pre not in idx:
                idx[pre] = len(parent)
                parent.append(idx[pre[:-1]])
    n_int = len(parent)
    parent.extend(idx[tuple(int(x) for x in row)] for row in cp)
    return np.asarray(parent, dtype=np.int64), n_int


def laplacian(parent: np.ndarray) -> np.ndarray:
    n = len(parent)
    v = np.arange(1, n)
    p = parent[1:]
    L = np.zeros((n, n), dtype=np.float64)
    L[v, v] = 1.0
    np.add.at(L, (p, p), 1.0)
    L[v, p] -= 1.0
    L[p, v] -= 1.0
    return L


def leaf_gii(Q: np.ndarray, lam: np.ndarray, n_int: int, g: float) -> np.ndarray:
    Ql = Q[n_int:, :]
    return g * ((Ql * (1.0 / (lam + g))[None, :]) * Ql).sum(1)


def leaf_resolvent(Q: np.ndarray, lam: np.ndarray, n_int: int, g: float) -> np.ndarray:
    Ql = Q[n_int:, :]
    return g * (Ql * (1.0 / (lam + g))[None, :]) @ Ql.T


def tree_stats(codes: np.ndarray) -> dict:
    rel = relations(codes[:, :3])
    fam = (rel == 1).sum(1) + 1
    n_top = len(np.unique(codes[:, 0]))
    n_deepest = len(np.unique(codes[:, :3], axis=0))
    top_size = np.bincount(np.unique(codes[:, 0], return_inverse=True)[1])
    return {"leaves": int(len(codes)), "top_branches": int(n_top), "deepest_prefixes": int(n_deepest),
            "singleton_frac": float((fam == 1).mean()), "max_family": int(fam.max()),
            "leaves_in_families": int((fam >= 2).sum()), "max_top_branch": int(top_size.max())}


def select_request(datasets: Sequence[str], cache_dir: str) -> dict:
    best = None
    t0 = time.time()
    for ds in datasets:
        d = load_ds(ds, cache_dir)
        codes = d["codes"]
        score = np.zeros(d["n_users"])
        info: List[Optional[dict]] = [None] * d["n_users"]
        for u in range(d["n_users"]):
            m = d["ids"][u] > 0
            if m.sum() < 2:
                continue
            st = tree_stats(codes[u][m])
            info[u] = st
            score[u] = st["leaves_in_families"] + 0.3 * st["max_top_branch"]
        u = int(np.argmax(score))
        if best is None or score[u] > best["score"]:
            best = {"ds": ds, "user": u, "score": float(score[u]), "stats": info[u]}
        log("%s：挑请求完成（%d 个用户，%.0f 秒）" % (ds, d["n_users"], time.time() - t0))
    return best


def panel_kernel(req: dict, cache_dir: str) -> dict:
    d = load_ds(req["ds"], cache_dir)
    items, codes, lp = user_arrays(d, req["user"])
    parent, n_int = prefix_tree(codes[:, : CFG["sem_levels"]])
    lam, Q = np.linalg.eigh(laplacian(parent))
    order = np.lexsort((codes[:, 2], codes[:, 1], codes[:, 0]))
    mats = []
    for g in CFG["kernel_gammas"]:
        G = leaf_resolvent(Q, lam, n_int, float(g))
        mats.append((G / np.diag(G)[:, None])[np.ix_(order, order)].astype(np.float32))
    rel = relations(codes[:, :3])
    return {"mats": np.stack(mats), "order": order, "codes": codes[order], "items": items[order],
            "top_of_leaf": codes[order, 0], "stats": tree_stats(codes), "n_nodes": int(len(parent)),
            "gamma": list(CFG["kernel_gammas"]), "ds": req["ds"], "user": int(req["user"]),
            "n_pairs_same_top": int(((rel == 2) | (rel == 3)).sum() // 2)}


def panel_response(ds: str, d: dict, n_users: int, seed: int) -> List[dict]:
    rng = np.random.default_rng(seed)
    users = rng.choice(d["n_users"], size=min(n_users, d["n_users"]), replace=False)
    acc = np.zeros((len(CFG["gamma_grid"]), 6))
    n_ok, n_rel = 0, np.zeros(4)
    for u in users:
        items, codes, lp = user_arrays(d, int(u))
        if len(items) < 2:
            continue
        rel = relations(codes[:, : CFG["sem_levels"]])
        masks = np.stack([(rel == r) for r in (1, 2, 3, 4)])
        n_rel += masks.sum(axis=(1, 2)) / len(items)
        parent, n_int = prefix_tree(codes[:, : CFG["sem_levels"]])
        lam, Q = np.linalg.eigh(laplacian(parent))
        for gi, g in enumerate(CFG["gamma_grid"]):
            G = leaf_resolvent(Q, lam, n_int, float(g))
            acc[gi, 0] += np.trace(G) / len(items)
            acc[gi, 1:5] += (G[None, :, :] * masks).sum(2).mean(1)
            acc[gi, 5] += 1.0 - G.sum(1).mean()
        n_ok += 1
    acc /= max(n_ok, 1)
    n_rel /= max(n_ok, 1)
    rows = []
    for gi, g in enumerate(CFG["gamma_grid"]):
        rows.append({"dataset": ds, "gamma": float(g), "self": acc[gi, 0], "same_deepest": acc[gi, 1],
                     "same_l2": acc[gi, 2], "same_top": acc[gi, 3], "other_top": acc[gi, 4],
                     "ancestors": acc[gi, 5], "n_users": n_ok,
                     "n_same_deepest": float(n_rel[0]), "n_same_l2": float(n_rel[1]), "n_same_top": float(n_rel[2]),
                     "n_other_top": float(n_rel[3])})
    info = {"n_users": n_ok, "rel_per_leaf": {"same_deepest": float(n_rel[0]), "same_l2": float(n_rel[1]),
                                              "same_top": float(n_rel[2]), "other_top": float(n_rel[3])}}
    return [{"_info": json.dumps(info)}] + rows


def panel_self(ds: str, d: dict, n_users: int, seed: int) -> Tuple[List[dict], dict]:
    rng = np.random.default_rng(seed + 1)
    users = rng.choice(d["n_users"], size=min(n_users, d["n_users"]), replace=False)
    pool: Dict[int, List[np.ndarray]] = {}
    for u in users:
        items, codes, lp = user_arrays(d, int(u))
        if len(items) < 2:
            continue
        rel = relations(codes[:, : CFG["sem_levels"]])
        fam = (rel == 1).sum(1) + 1
        parent, n_int = prefix_tree(codes[:, : CFG["sem_levels"]])
        lam, Q = np.linalg.eigh(laplacian(parent))
        gii = leaf_gii(Q, lam, n_int, 1.0)
        for f in np.unique(fam):
            pool.setdefault(int(f), []).append(gii[fam == f])
    rows, raw = [], {}
    for f in sorted(pool):
        v = np.concatenate(pool[f])
        raw[int(f)] = v.astype(np.float32)
        q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
        rows.append({"dataset": ds, "family_size": int(f), "n_leaves": int(v.size), "median": float(q[2]),
                     "q25": float(q[1]), "q75": float(q[3]), "p05": float(q[0]), "p95": float(q[4]),
                     "min": float(v.min()), "max": float(v.max())})
    return rows, raw


def panel_sibling(ds: str, d: dict, n_users: int, seed: int) -> List[dict]:
    rng = np.random.default_rng(seed + 2)
    users = rng.choice(d["n_users"], size=min(n_users, d["n_users"]), replace=False)
    out = {g: [0.0, 0, 0.0] for g in CFG["sibling_gammas"]}
    n_ok = 0
    for u in users:
        items, codes, lp = user_arrays(d, int(u))
        if len(items) < 2:
            continue
        s = standardize(lp)
        paths = [tuple(int(x) for x in row) for row in codes]
        topo = build_tree_topology(paths, sem_levels=CFG["sem_levels"])
        rho = np.array([float(d["pop"].z[it]) - d["tau"] for it in items], dtype=np.float64)
        s_full = _aggregate_internal_s(topo, s)
        rho_full = np.zeros(topo.n_nodes, dtype=np.float64)
        rho_full[topo.leaf_vids] = rho
        ii, jj = np.nonzero(np.triu(relations(codes[:, : CFG["sem_levels"]]) == 1, k=1))
        if ii.size == 0:
            continue
        n_ok += 1
        for g in CFG["sibling_gammas"]:
            g = float(g)
            phi = _two_pass_solve(topo, g * s_full - 0.5 * rho_full, g)[topo.leaf_vids]
            x = s - rho / (2.0 * g)
            ratio = (phi[ii] - phi[jj]) / (x[ii] - x[jj])
            c = g / (g + 1.0)
            e_abs = float(np.abs(ratio - c).max())
            out[g][0] = max(out[g][0], e_abs)
            out[g][2] = max(out[g][2], float(np.abs(ratio / c - 1.0).max()))
            out[g][1] += int(ii.size)
    rows = [{"dataset": ds, "gamma": float(g), "max_ratio_err": out[g][0], "max_rel_err": out[g][2], "n_pairs": out[g][1],
             "n_users": n_ok} for g in CFG["sibling_gammas"]]
    rows[0]["_info"] = json.dumps({"n_users": n_ok, "paper_table_vi": PAPER_SIBLING.get(ds)})
    return rows


def panel_jacobi(ds: str, d: dict, n_users: int, sweeps: int, seed: int) -> List[dict]:
    rng = np.random.default_rng(seed + 3)
    users = rng.choice(d["n_users"], size=min(n_users, d["n_users"]), replace=False)
    acc = {D: [] for D in (1, 2, 3, 4)}
    first = {D: [] for D in (1, 2, 3, 4)}
    for u in users:
        items, codes, lp = user_arrays(d, int(u))
        if len(items) < 2 or len(np.unique(codes[:, 0])) < 2:
            continue
        top = codes[:, 0]
        far = np.flatnonzero(top != top[0])
        if far.size == 0:
            continue
        for D in acc:
            parent, n_int = prefix_tree(codes[:, :D])
            n = len(parent)
            A = laplacian(parent) + np.eye(n)
            dg = np.diag(A).copy()
            b = np.zeros(n)
            b[n_int] = 1.0
            x = np.zeros(n)
            xstar = np.linalg.solve(A, b)
            off = A - np.diag(dg)
            scale = abs(float(xstar[n_int]))
            errs = np.empty(sweeps + 1)
            first_k = -1
            for k in range(sweeps + 1):
                errs[k] = float(np.median(np.abs(x[n_int + far] - xstar[n_int + far])) / scale)
                if first_k < 0 and np.any(x[n_int + far] != 0.0):
                    first_k = k
                x = (b - off @ x) / dg
            acc[D].append(errs)
            first[D].append(first_k)
    rows = []
    for D in acc:
        if not acc[D]:
            continue
        arr = np.stack(acc[D])
        fz = np.array(first[D])
        info = {"n_users": int(arr.shape[0]), "first_sweep_min": int(fz.min()), "first_sweep_median": float(np.median(fz)),
                "expected_first_sweep": 2 * D + 3}
        for k in range(arr.shape[1]):
            rows.append({"dataset": ds, "D": D, "sweep": k, "err_median": float(np.median(arr[:, k])),
                         "err_mean": float(arr[:, k].mean()), "n_users": int(arr.shape[0]),
                         "_info": json.dumps(info) if k == 0 else None})
    return rows


def time_call(fn, reps: int) -> float:
    import gc

    best = float("inf")
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def time_tree(items: np.ndarray, codes: np.ndarray, pop, tau: float, g: float, rng, dense_cap: int) -> Optional[dict]:
    paths = [tuple(int(x) for x in row) for row in codes]
    s = rng.normal(size=len(items))
    rho = np.array([float(pop.z[it]) - tau for it in items], dtype=np.float64)
    s_leaf = {int(it): float(sv) for it, sv in zip(items, s)}
    fwd = lambda: solve_field(items.tolist(), s_leaf, paths, pop, gamma=g, tau=tau, sem_levels=CFG["sem_levels"],
                              use_charge=True, normalize_s=False)
    t_fwd = time_call(fwd, 5)
    ranked, _, phi = fwd()
    grad = rng.normal(size=len(items))
    bwd = lambda: solve_field(items.tolist(), {int(it): float(gv / g) for it, gv in zip(items, grad)}, paths, pop, gamma=g,
                              tau=tau, sem_levels=CFG["sem_levels"], use_charge=False, normalize_s=False)
    t_bwd = time_call(bwd, 5)
    parent, n_int = prefix_tree(codes[:, : CFG["sem_levels"]])
    n = len(parent)
    out = {"n_nodes": n, "t_fwd_ms": t_fwd * 1e3, "t_bwd_ms": t_bwd * 1e3, "t_dense_ms": None, "rel_err": None}
    if n <= dense_cap:
        L = laplacian(parent)
        s_full = np.zeros(n)
        cnt = np.zeros(n)
        s_full[n_int:] = s
        cnt[n_int:] = 1.0
        for v in range(n - 1, 0, -1):
            s_full[parent[v]] += s_full[v]
            cnt[parent[v]] += cnt[v]
        s_full[:n_int] = np.where(cnt[:n_int] > 0, s_full[:n_int] / np.maximum(cnt[:n_int], 1.0), 0.0)
        rhs = g * s_full
        rhs[n_int:] -= 0.5 * rho
        t_dense = time_call(lambda: np.linalg.solve(L + g * np.eye(n), rhs), 3)
        phi_dense = np.linalg.solve(L + g * np.eye(n), rhs)[n_int:]
        out["t_dense_ms"] = t_dense * 1e3
        out["rel_err"] = float(np.abs(np.array([phi[int(it)] for it in items]) - phi_dense).max()
                               / max(np.abs(phi_dense).max(), 1e-300))
    return out


def panel_timing(ds: str, d: dict, n_users: int, seed: int) -> Tuple[List[dict], dict]:
    rng = np.random.default_rng(seed + 4)
    rows = []
    real = []
    for u in range(min(n_users, d["n_users"])):
        items, codes, lp = user_arrays(d, u)
        if len(items) < 2:
            continue
        r = time_tree(items, codes, d["pop"], d["tau"], 1.0, rng, CFG["dense_cap_nodes"])
        if r is not None:
            real.append([r["n_nodes"], r["t_fwd_ms"], r["t_bwd_ms"], r["t_dense_ms"] or np.nan, r["rel_err"] or np.nan])
    real = np.array(real)
    rows.append({"dataset": ds, "source": "real", "C": int(CFG["C"]), "n_nodes": float(real[:, 0].mean()),
                 "t_fwd_ms": float(np.median(real[:, 1])), "t_bwd_ms": float(np.median(real[:, 2])),
                 "t_dense_ms": float(np.nanmedian(real[:, 3])), "rel_err": float(np.nanmax(real[:, 4])),
                 "n_trees": int(len(real))})
    cb = (os.path.join(CFG["codebook_dir"], "%s.static_code.json" % ds) if SOURCE == "e2e"
          else os.path.join(CFG["cache_dir"], "%s.code.json" % CODE_MAP[ds]))
    with open(cb, encoding="utf-8") as f:
        table = np.asarray(json.load(f), dtype=np.int64)[1: d["n_items"]]
    for C in CFG["synthetic_C"]:
        pick = rng.choice(len(table), size=min(int(C), len(table)), replace=False)
        items = pick + 1
        r = time_tree(items, table[pick], d["pop"], d["tau"], 1.0, rng, CFG["dense_cap_nodes"])
        r["dataset"], r["source"], r["C"] = ds, "synthetic", int(C)
        rows.append({k: v for k, v in r.items() if k != "n_nodes"} | {"dataset": ds, "source": "synthetic", "C": int(C),
                                                                      "n_nodes": float(r["n_nodes"]), "n_trees": 1})
    return rows, {"n_items": int(len(table))}


def paper_check(ds: str, d: dict) -> dict:
    t0 = time.time()
    slates = []
    for u in range(d["n_users"]):
        items, codes, lp = user_arrays(d, u)
        if len(items) == 0:
            slates.append([])
            continue
        s = standardize(lp)
        ranked = solve_field(items.tolist(), {int(it): float(sv) for it, sv in zip(items, s)},
                             [tuple(int(x) for x in row) for row in codes], d["pop"], gamma=1.0, tau=d["tau"],
                             sem_levels=CFG["sem_levels"], use_charge=True, normalize_s=False)[0]
        slates.append(ranked[:10])
    m = compute_slate_metrics(slates, d["targets"].tolist(), d["pop"], K=10)
    got = (m["HR10"], m["NDCG10"], m["HR10_snips"], m["coverage"], m["gini"])
    ref = PAPER_PLUG_G1[ds]
    return {"dataset": ds, "HR10": got[0], "NDCG10": got[1], "SNIPS": got[2], "Coverage": got[3], "Gini": got[4],
            "max_abs_diff": float(max(abs(a - b) for a, b in zip(got, ref))), "ref": ref,
            "minutes": (time.time() - t0) / 60.0, "n_users": int(d["n_users"])}

def _split_info(rows: List[dict]) -> Tuple[List[dict], List[dict]]:
    infos = []
    out = []
    for r in rows:
        r = dict(r)
        if r.get("_info"):
            infos.append(json.loads(r.pop("_info")))
        if r:
            out.append(r)
    return out, infos


def compute(opt) -> dict:
    root = opt.out_root
    os.makedirs(root, exist_ok=True)
    datasets = opt.datasets
    res: dict = {"datasets": datasets}

    def fresh(name: str) -> bool:
        return bool(opt.force) or not os.path.isfile(os.path.join(root, name))

    t_done = 0.0
    req_path = os.path.join(root, "request.json")
    if fresh("request.json"):
        t_req = time.time()
        req = select_request(datasets, opt.cache_dir)
        with open(req_path, "w", encoding="utf-8") as f:
            json.dump(req, f, indent=1)
        log("图 A(a) 选中的请求：%s 的第 %d 个用户，%s" % (req["ds"], req["user"], json.dumps(req["stats"])))
        t_done += time.time() - t_req
    else:
        with open(req_path, encoding="utf-8") as f:
            req = json.load(f)
        log("图 A(a) 沿用已选的请求（%s 第 %d 个用户）" % (req["ds"], req["user"]))
    res["request"] = req
    if fresh("kernel_request.npz"):
        t_k = time.time()
        k = panel_kernel(req, opt.cache_dir)
        np.savez_compressed(os.path.join(root, "kernel_request.npz"), mats=k["mats"], codes=k["codes"],
                            top_of_leaf=k["top_of_leaf"], gamma=np.asarray(k["gamma"], dtype=np.float64))
        with open(os.path.join(root, "kernel_request.json"), "w", encoding="utf-8") as f:
            json.dump({kk: k[kk] for kk in ("stats", "n_nodes", "ds", "user", "n_pairs_same_top")}, f, indent=1)
        log("图 A(a) 完成：%d 个候选、%d 个节点、同一条顶层枝的候选对 %d 个" % (
            k["stats"]["leaves"], k["n_nodes"], k["n_pairs_same_top"]))
        t_done += time.time() - t_k

    for ds in datasets:
        panels = [("response", "csv"), ("self", "csv"), ("sibling", "csv"), ("jacobi", "csv"), ("timing", "csv")]
        if SOURCE == "diger":
            panels.append(("paper_check", "json"))
        need = [fresh("%s_%s.%s" % (nm, ds, ext)) for nm, ext in panels]
        if not any(need):
            log("%s：各面板都已有结果，跳过（要重算加 --force）" % ds)
            continue
        t0 = time.time()
        d = load_ds(ds, opt.cache_dir)
        res.setdefault("info", {}).setdefault(ds, {})
        if fresh("response_%s.csv" % ds):
            rows, infos = _split_info(panel_response(ds, d, opt.n_kernel_users, CFG["seed"]))
            wr_csv(os.path.join(root, "response_%s.csv" % ds), rows)
            res["info"][ds]["response"] = infos[0] if infos else {}
            log("%s：图 A(b) 完成（%d 个用户 × %d 个 gamma）" % (ds, len(rows) and rows[0]["n_users"], len(rows)))
        if fresh("self_%s.csv" % ds):
            rows, raw = panel_self(ds, d, opt.n_self_users, CFG["seed"])
            wr_csv(os.path.join(root, "self_%s.csv" % ds), rows)
            log("%s：图 A(c) 完成（%d 个族大小）" % (ds, len(rows)))
        if fresh("sibling_%s.csv" % ds):
            rows, infos = _split_info(panel_sibling(ds, d, opt.n_sibling_users, CFG["seed"]))
            wr_csv(os.path.join(root, "sibling_%s.csv" % ds), rows)
            with open(os.path.join(root, "sibling_%s.json" % ds), "w", encoding="utf-8") as f:
                json.dump(infos[0] if infos else {}, f)
            log("%s：图 B(a) 完成（%s）" % (ds, json.dumps(infos[0]) if infos else ""))
        if fresh("jacobi_%s.csv" % ds):
            rows, infos = _split_info(panel_jacobi(ds, d, opt.n_jacobi_users, opt.jacobi_sweeps, CFG["seed"]))
            wr_csv(os.path.join(root, "jacobi_%s.csv" % ds), rows)
            with open(os.path.join(root, "jacobi_%s.json" % ds), "w", encoding="utf-8") as f:
                json.dump(infos, f)
            log("%s：图 B(b) 完成（%s）" % (ds, "; ".join(
                "D=%d %d 个用户、另一条枝首次有响应在第 %g 轮" % (int((i["expected_first_sweep"] - 3) // 2), i["n_users"], i["first_sweep_median"])
                for i in infos)))
        if fresh("timing_%s.csv" % ds):
            rows, info = panel_timing(ds, d, opt.n_time_users, CFG["seed"])
            wr_csv(os.path.join(root, "timing_%s.csv" % ds), rows)
            res["info"][ds]["timing"] = info
            log("%s：图 B(c) 完成（真实 %d 棵树 + 合成 %d 棵）" % (ds, rows[0]["n_trees"], len(rows) - 1))
        if SOURCE == "e2e":
            res["info"][ds]["paper_check"] = {"skipped": "端到端模型的候选没有可对照的那一行，不做表 IV 核对"}
        elif not opt.quick and fresh("paper_check_%s.json" % ds):
            pc = paper_check(ds, d)
            with open(os.path.join(root, "paper_check_%s.json" % ds), "w", encoding="utf-8") as f:
                json.dump(pc, f, indent=1)
            log("%s：管线核对完成，与早先那一行的最大差 %.1e（%.1f 分钟）" % (ds, pc["max_abs_diff"], pc["minutes"]))
        elif opt.quick:
            res["info"][ds]["paper_check"] = {"skipped": "quick 模式不做全量核对"}
        log("%s：用时 %.1f 分钟" % (ds, (time.time() - t0) / 60.0))
        t_done += time.time() - t0
        del d
    if t_done > 0.0:
        _add_elapsed(root, t_done)
    return res


def _add_elapsed(root: str, sec: float) -> None:
    p = os.path.join(root, "elapsed.json")
    old = 0.0
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            old = float(json.load(f)["minutes"])
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"minutes": old + sec / 60.0}, f)


def load_results(opt) -> dict:
    root = opt.out_root
    res: dict = {"datasets": opt.datasets, "info": {}}
    with open(os.path.join(root, "request.json"), encoding="utf-8") as f:
        res["request"] = json.load(f)
    with open(os.path.join(root, "kernel_request.json"), encoding="utf-8") as f:
        res["kernel"] = json.load(f)
    for ds in opt.datasets:
        r = {}
        for nm in ("response", "self", "sibling", "jacobi", "timing"):
            p = os.path.join(root, "%s_%s.csv" % (nm, ds))
            r[nm] = rd_csv(p) if os.path.isfile(p) else []
        for nm in ("sibling", "jacobi"):
            p = os.path.join(root, "%s_%s.json" % (nm, ds))
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as f:
                    r[nm + "_info"] = json.load(f)
        p = os.path.join(root, "paper_check_%s.json" % ds)
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                r["paper_check"] = json.load(f)
        res[ds] = r
    return res


plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
})
GREY, VERM = "#8C8C8C", "#D55E00"


def frame(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def title(fig, x: float, text: str, center: bool = False, y: float = 0.955) -> None:
    fig.text(x, y, text, ha="center" if center else "left", va="bottom", fontsize=7.6, fontweight="bold")


def gamma_axis(ax, lo: float, hi: float) -> None:
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [0.2, 0.5, 1, 2, 5]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["%g" % t for t in ticks])
    ax.minorticks_off()
    ax.tick_params(width=0.5, length=2.5)


def fnum(r: dict, k: str) -> float:
    return float(r[k])


RESP_CATS = [("same_deepest", "n_same_deepest", "-", "same deepest prefix"),
             ("same_l2", "n_same_l2", (0, (5, 2)), "same level-2 prefix"),
             ("same_top", "n_same_top", (0, (2, 1.5)), "same top branch"),
             ("other_top", "n_other_top", (0, (1, 1.2)), "another top branch")]


def jacobi_pooled(res: dict) -> Tuple[Optional[np.ndarray], Dict[int, np.ndarray], Dict[int, List[float]], Dict[int, Dict[str, np.ndarray]]]:
    sweeps, ys, firsts, per_ds = None, {}, {}, {}
    for D in (1, 2, 3, 4):
        per: Dict[str, np.ndarray] = {}
        for ds in res["datasets"]:
            rows = [r for r in res[ds]["jacobi"] if int(r["D"]) == D]
            if rows:
                per[ds] = np.array([fnum(r, "err_median") for r in rows])
            for i in res[ds].get("jacobi_info", []):
                if (int(i.get("expected_first_sweep", 0)) - 3) // 2 == D:
                    firsts.setdefault(D, []).append(i["first_sweep_median"])
        if not per:
            continue
        m = min(len(p) for p in per.values())
        ys[D] = np.median(np.stack([p[:m] for p in per.values()]), axis=0)
        per_ds[D] = per
        sweeps = np.arange(m)
    return sweeps, ys, firsts, per_ds


def timing_points(res: dict) -> Tuple[Dict[Tuple[str, int], np.ndarray], float, float]:
    table: Dict[Tuple[str, int], List[np.ndarray]] = {}
    for ds in res["datasets"]:
        for r in res[ds]["timing"]:
            vals = [fnum(r, "n_nodes"), fnum(r, "t_fwd_ms") * 1e3 / fnum(r, "n_nodes"),
                    fnum(r, "t_bwd_ms") * 1e3 / fnum(r, "n_nodes"),
                    (fnum(r, "t_dense_ms") * 1e3 / fnum(r, "n_nodes")) if r.get("t_dense_ms") not in (None, "", "None") else np.nan]
            table.setdefault((r["source"], int(r["C"])), []).append(np.array(vals))
    pts = {k: np.median(np.stack(v), axis=0) for k, v in table.items()}
    syn = np.stack([pts[k] for k in sorted(pts) if k[0] == "synthetic"])
    ok = np.isfinite(syn[:, 1]) & (syn[:, 0] > 0)
    slope_fwd = float(np.polyfit(np.log(syn[ok, 0]), np.log(syn[ok, 1]), 1)[0]) if ok.sum() >= 2 else float("nan")
    okd = np.isfinite(syn[:, 3])
    slope_dense = float(np.polyfit(np.log(syn[okd, 0]), np.log(syn[okd, 3]), 1)[0]) if okd.sum() >= 2 else float("nan")
    return pts, slope_fwd, slope_dense


def fig_a(root: str, res: dict) -> List[str]:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D

    notes = []
    z = np.load(os.path.join(root, "kernel_request.npz"))
    mats, gam, kinfo = z["mats"], z["gamma"], res["kernel"]
    fig = plt.figure(figsize=(7.1, 2.8))
    gs = GridSpec(1, 3, width_ratios=[1.25, 1.0, 1.05], wspace=0.52, left=0.058, right=0.982, top=0.80, bottom=0.335)
    sub = gs[0].subgridspec(2, 3, height_ratios=[1.0, 0.065], hspace=0.14, wspace=0.07)
    im = None
    for k in range(mats.shape[0]):
        ax = fig.add_subplot(sub[0, k])
        if k == 0:
            ax.set_ylabel("candidates, sorted by SID", fontsize=6.8)
        im = ax.imshow(mats[k], cmap="magma", norm=LogNorm(vmin=1e-4, vmax=1.0), interpolation="nearest")
        ax.set_title(r"$\gamma=%g$" % float(gam[k]), fontsize=8, pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    cax = fig.add_subplot(sub[1, :])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("response between two candidates, $K_{ij}/K_{ii}$", fontsize=6.6, labelpad=1.5)
    cb.ax.tick_params(labelsize=6.2, width=0.5, length=2, pad=1)
    cb.outline.set_linewidth(0.5)
    off = (mats < 1e-4).mean(axis=(1, 2))
    notes.append("图 A(a)：热图里低于 1e-4 的候选对占 %s（gamma = %s）" % (
        "/".join("%.1f%%" % (100 * x) for x in off), "/".join("%g" % float(g) for g in gam)))

    ax = fig.add_subplot(gs[1])
    cats = RESP_CATS
    y_min = np.inf
    for ds in res["datasets"]:
        rows = res[ds]["response"]
        if not rows:
            continue
        g = np.array([fnum(r, "gamma") for r in rows])
        ax.plot(g, [fnum(r, "self") for r in rows], color=GREY, ls=(0, (4, 2)), lw=0.9)
        per = []
        for tot, cnt, ls, _ in cats:
            y = np.array([fnum(r, tot) / fnum(r, cnt) if fnum(r, cnt) > 0 else np.nan for r in rows])
            per.append(y)
            ax.plot(g, y, color=DS_COLOR[ds], ls=ls, lw=1.15)
            y_min = min(y_min, float(np.nanmin(y)))
        j = int(np.argmin(np.abs(g - 1.0)))
        notes.append("图 A(b) %s gamma=1：自身 G_ii %.3f、落在祖先上 %.3f；平均每个候选的响应 G_ij：同最深前缀 %.4f、"
                     "同二层前缀 %.5f、同顶层枝 %.5f、别的枝 %.2e；每个候选平均有同最深前缀的候选 %.2f 个、别的枝的 %.1f 个" % (
                         DS_NAME[ds], fnum(rows[j], "self"), fnum(rows[j], "ancestors"), per[0][j], per[1][j], per[2][j],
                         per[3][j], fnum(rows[j], "n_same_deepest"), fnum(rows[j], "n_other_top")))
    ax.set_yscale("log")
    lo = 10.0 ** np.floor(np.log10(y_min))
    ax.set_ylim(lo, 1.5)
    ticks = [10.0 ** e for e in range(int(np.log10(lo)), 1)]
    ax.set_yticks(ticks)
    ax.set_yticklabels(["$10^{%d}$" % int(np.log10(t)) for t in ticks])
    ax.minorticks_off()
    gamma_axis(ax, 0.2, 5.0)
    ax.set_xlabel(r"coupling $\gamma$")
    ax.set_ylabel("mean response per candidate\n$G_{ij}$ by distance in the tree")
    handles = [Line2D([], [], color=GREY, ls=(0, (4, 2)), lw=0.9, label="on the candidate itself ($G_{ii}$)")]
    handles += [Line2D([], [], color="#444444", ls=ls, lw=1.15, label=lab) for _, _, ls, lab in cats]
    handles += [Line2D([], [], color=DS_COLOR[ds], lw=1.4, label=DS_NAME[ds]) for ds in res["datasets"]]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.235), ncol=3, frameon=False, fontsize=6.0,
              handlelength=2.0, columnspacing=0.7, handletextpad=0.35, labelspacing=0.3, borderaxespad=0.0)
    frame(ax)

    ax = fig.add_subplot(gs[2])
    for ds in res["datasets"]:
        rows = [r for r in res[ds]["self"] if int(r["family_size"]) <= 9]
        if not rows:
            continue
        x = np.array([int(r["family_size"]) for r in rows])
        med = np.array([fnum(r, "median") for r in rows])
        ax.fill_between(x, [fnum(r, "q25") for r in rows], [fnum(r, "q75") for r in rows], color=DS_COLOR[ds],
                        alpha=0.16, linewidth=0)
        ax.plot(x, med, color=DS_COLOR[ds], lw=1.2, marker="o", ms=3.0, mfc="white", mew=0.9, label=DS_NAME[ds])
        r1 = rows[0]
        notes.append("图 A(c) %s：同族候选数为 %d 时 G_ii 中位数 %.4f（四分位 %.4f–%.4f，%d 个叶子）；最大的族 %d" % (
            DS_NAME[ds], int(r1["family_size"]), fnum(r1, "median"), fnum(r1, "q25"), fnum(r1, "q75"),
            int(r1["n_leaves"]), int(res[ds]["self"][-1]["family_size"])))
    ax.axhline(0.5, color=VERM, lw=0.9, ls="--")
    ax.axhline(2.0 / 3.0, color=VERM, lw=0.9, ls="--")
    ax.axhline(1.0, color=GREY, lw=0.8, ls=":")
    ax.text(9.7, 1.0 + 0.008, "pointwise adjustment: no damping", ha="right", va="bottom", fontsize=6.4, color=GREY)
    ax.text(0.6, 2.0 / 3.0 + 0.008, r"$(\gamma+1)/(\gamma+2)$: isolated candidate", ha="left", va="bottom",
            fontsize=6.4, color=VERM)
    ax.text(0.6, 0.5 - 0.008, r"$\gamma/(\gamma+1)$: large family", ha="left", va="top", fontsize=6.4, color=VERM)
    ax.set_xlim(0.4, 9.9)
    ax.set_ylim(0.3, 1.1)
    ax.set_xticks(range(1, 10))
    ax.set_yticks([0.3, 0.5, 0.667, 0.8, 1.0])
    ax.set_yticklabels(["0.3", "0.5", "0.667", "0.8", "1.0"])
    ax.minorticks_off()
    ax.set_xlabel("candidates under the\nsame deepest prefix")
    ax.set_ylabel(r"median self-response $G_{ii}$ ($\gamma=1$)")
    ax.tick_params(width=0.5, length=2.5)
    frame(ax)
    ax.legend(loc="lower left", ncol=3, frameon=False, fontsize=6.2, handlelength=1.1, handletextpad=0.25,
              columnspacing=0.6, borderaxespad=0.25)

    box = [gs[i].get_position(fig) for i in range(3)]
    title(fig, (box[0].x0 + box[0].x1) / 2, "(a) charge-response kernel (%s, one request)" % DS_NAME[kinfo["ds"]],
          center=True, y=0.945)
    title(fig, (box[1].x0 + box[1].x1) / 2, "(b) where a charge response goes", center=True, y=0.945)
    title(fig, (box[2].x0 + box[2].x1) / 2, "(c) self-response vs. family size", center=True, y=0.945)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(root, "figA_response_structure.%s" % ext), dpi=220)
    plt.close(fig)
    return notes


def fig_b(root: str, res: dict) -> List[str]:
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D

    notes = []
    fig = plt.figure(figsize=(7.1, 2.4))
    gs = GridSpec(1, 3, wspace=0.48, left=0.107, right=0.985, top=0.80, bottom=0.235)

    ax = fig.add_subplot(gs[0])
    worst_all, low_all = 0.0, np.inf
    for ds in res["datasets"]:
        rows = res[ds]["sibling"]
        if not rows:
            continue
        g = np.array([fnum(r, "gamma") for r in rows])
        e = np.array([fnum(r, "max_ratio_err") for r in rows])
        e_rel = np.array([fnum(r, "max_rel_err") for r in rows])
        ax.semilogy(g, np.maximum(e, 1e-17), color=DS_COLOR[ds], marker="o", ms=2.8, lw=1.0, mfc="white", mew=0.8)
        worst_all = max(worst_all, float(e.max()))
        low_all = min(low_all, float(e.min()))
        ref = "；run 里板块 2 的数 %.3g" % PAPER_SIBLING.get(ds, float("nan")) if SOURCE == "diger" else ""
        notes.append("图 B(a) %s：兄弟间隔之比对 gamma/(gamma+1) 的最大误差 %.2e（相对误差 %.2e；%s 个兄弟对，抽样 %s 个用户%s）" % (
            DS_NAME[ds], e.max(), e_rel.max(), rows[0]["n_pairs"], rows[0]["n_users"], ref))
    if SOURCE == "diger":
        ax.axhline(1.1e-10, color=GREY, lw=0.8, ls="--")
        ax.text(5.0, 2.3e-10, "1.17 M sibling pairs, earlier check:\n$<1.1\\times10^{-10}$", ha="right", va="bottom",
                fontsize=6.3, color=GREY)
    gamma_axis(ax, 0.2, 5.0)
    e_lo = 10.0 ** np.floor(np.log10(max(low_all, 1e-17)))
    e_hi = 10.0 ** np.ceil(np.log10(max(worst_all, 1.1e-10)))
    ticks_e = [10.0 ** k for k in range(int(round(np.log10(e_lo))), int(round(np.log10(e_hi))) + 1)]
    ax.set_ylim(ticks_e[0] / 3.0, ticks_e[-1] * 300.0)
    ax.set_yticks(ticks_e)
    ax.set_yticklabels(["$10^{%d}$" % int(round(np.log10(t))) for t in ticks_e])
    ax.set_xlabel(r"coupling $\gamma$")
    ax.set_ylabel("max. error of the sibling\ngap ratio")
    ax.legend(handles=[Line2D([], [], color=DS_COLOR[ds], lw=1.0, marker="o", ms=2.8, mfc="white", label=DS_NAME[ds])
                       for ds in res["datasets"]], loc="lower left", frameon=False, fontsize=6.3, ncol=3,
              handlelength=1.4, handletextpad=0.3, columnspacing=0.7, borderaxespad=0.0)
    ax.tick_params(width=0.5, length=2.5)
    frame(ax)

    ax = fig.add_subplot(gs[1])
    cols = {1: "#56B4E9", 2: "#009F73", 3: "#E69F00", 4: "#16385B"}
    sweeps, ys, firsts, per_ds = jacobi_pooled(res)
    for D in (1, 2, 3, 4):
        if D not in ys:
            continue
        y = ys[D]
        ax.semilogy(sweeps, np.maximum(y, 1e-17), color=cols[D], lw=1.1, label="$D=%d$" % D)
        if D in firsts:
            fz = int(round(float(np.median(firsts[D]))))
            if fz >= 0:
                ax.plot([fz], [1.0], marker="v", color=cols[D], ms=3.5, ls="")
        notes.append("图 B(b) D=%d：另一条顶层枝第一次有响应是在第 %s 轮（理论 %d 轮）；误差中位数 20 轮 %.2e、%d 轮 %.2e" % (
            D, ("/".join("%g" % x for x in firsts[D]) if D in firsts else "?"), 2 * D + 3,
            float(y[min(20, len(y) - 1)]), len(y) - 1, float(y[-1])))
    tp = max((fnum(r, "rel_err") for ds in res["datasets"] for r in res[ds]["timing"] if r["source"] == "real"),
             default=1e-16)
    ax.axhline(max(tp, 1e-17), color="#0072B2", lw=0.9, ls="--")
    ax.text(0.99, 0.04, "two-pass solver: max. rel. error %.1e" % tp, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.5, color="#0072B2")
    if sweeps is not None:
        ax.set_xlim(0, sweeps[-1])
    ax.set_ylim(1e-17, 3.0)
    ax.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1])
    ax.minorticks_off()
    ax.set_xlabel("Jacobi sweeps")
    ax.set_ylabel("relative error of the potential\nin another top branch")
    ax.legend(loc="upper right", frameon=False, fontsize=6.6, handlelength=1.4, borderaxespad=0.25, labelspacing=0.25)
    ax.tick_params(width=0.5, length=2.5)
    frame(ax)

    ax = fig.add_subplot(gs[2])
    pts, slope_fwd, slope_dense = timing_points(res)
    for src, mk, lab in (("real", "o", "real candidate trees"), ("synthetic", None, "sampled from the code table")):
        xs = sorted(k[1] for k in pts if k[0] == src)
        if not xs:
            continue
        arr = np.stack([pts[(src, c)] for c in xs])
        if src == "synthetic":
            for col, ls, name in ((1, "-", "two-pass, forward"), (2, (0, (4, 2)), "two-pass, backward"), (3, "-", "dense solve")):
                ok = np.isfinite(arr[:, col])
                ax.plot(arr[ok, 0], arr[ok, col], color={1: "#0072B2", 2: "#56B4E9", 3: "#E69F00"}[col], ls=ls, lw=1.1,
                        label=name)
        for row in arr:
            for col in (1, 2, 3):
                if np.isfinite(row[col]):
                    ax.plot([row[0]], [row[col]], marker="o", mfc={1: "#0072B2", 2: "#56B4E9", 3: "#E69F00"}[col] if src == "real" else "white",
                            mec={1: "#0072B2", 2: "#56B4E9", 3: "#E69F00"}[col], ms=3.0, ls="")
    ax.set_xscale("log")
    ax.set_yscale("log")
    vals = [float(x) for k in pts for x in pts[k][1:] if np.isfinite(x)]
    ax.set_ylim(max(1e-2, 10.0 ** np.floor(np.log10(min(vals)))), 10.0 ** np.ceil(np.log10(max(vals)) + 0.6))
    ax.set_xlabel(r"tree size $|V|$")
    ax.set_ylabel(r"time per node ($\mu$s)")
    ax.text(0.97, 0.27, "two-pass: slope %.2f\ndense: slope %.2f" % (slope_fwd, slope_dense), transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.5, color="#444444")
    ax.legend(loc="upper left", frameon=False, fontsize=6.5, handlelength=1.6, borderaxespad=0.0, labelspacing=0.25)
    ax.minorticks_off()
    ax.tick_params(width=0.5, length=2.5)
    frame(ax)
    real = [pts[k] for k in sorted(pts) if k[0] == "real"]
    if real:
        r0 = np.median(np.stack(real), axis=0)
        notes.append("图 B(c)：真实候选树平均 %.0f 个节点，两遍扫树每节点 %.1f µs（反向 %.1f µs），稠密解每节点 %.2f µs；合成大树上两遍扫树的斜率 %.2f、稠密解的斜率 %.2f" % (
            r0[0], r0[1], r0[2], r0[3], slope_fwd, slope_dense))

    box = [gs[i].get_position(fig) for i in range(3)]
    title(fig, box[0].x0, "(a) sibling order (Thm. 3)", y=0.875)
    title(fig, box[1].x0, "(b) exactness vs. iteration (Thm. 2)", y=0.875)
    title(fig, box[2].x0, "(c) cost (Thm. 2, 5)", y=0.875)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(root, "figB_guarantees_cost.%s" % ext), dpi=220)
    plt.close(fig)
    return notes


def write_plot_data(root: str, res: dict) -> str:
    out = os.path.join(root, "plot_data")
    os.makedirs(out, exist_ok=True)
    dss = list(res["datasets"])
    L: List[str] = []

    def same_grid(rows_by: Dict[str, list]) -> List[float]:
        items = list(rows_by.items())
        g0 = [fnum(r, "gamma") for r in items[0][1]]
        for ds, rows in items[1:]:
            if len(rows) != len(g0) or not np.allclose([fnum(r, "gamma") for r in rows], g0):
                raise RuntimeError("画图用的数据：%s 和 %s 的 gamma 网格不一样" % (items[0][0], ds))
        return g0

    z = np.load(os.path.join(root, "kernel_request.npz"))
    mats, gam, kinfo = z["mats"], z["gamma"], res["kernel"]
    ker = ["figA_a_kernel_gamma%g.csv" % float(g) for g in gam]
    for nm, m in zip(ker, mats):
        np.savetxt(os.path.join(out, nm), m, fmt="%.6g", delimiter=",")

    resp = {ds: res[ds]["response"] for ds in dss if res[ds]["response"]}
    n_g = 0
    if resp:
        g0 = same_grid(resp)
        n_g = len(g0)
        rows = []
        for i, g in enumerate(g0):
            row: Dict[str, object] = {"gamma": g}
            for ds, rs in resp.items():
                r = rs[i]
                p = DS_NAME[ds]
                row[p + "_self_Gii"] = r["self"]
                row[p + "_ancestors"] = r["ancestors"]
                for tot, cnt, _ls, _lab in RESP_CATS:
                    c = fnum(r, cnt)
                    row["%s_%s_per_candidate" % (p, tot)] = fnum(r, tot) / c if c > 0 else None
                    row["%s_n_%s" % (p, tot)] = c
            rows.append(row)
        wr_csv(os.path.join(out, "figA_b_response.csv"), rows)

    by: Dict[int, Dict[str, dict]] = {}
    for ds in dss:
        for r in res[ds]["self"]:
            fs = int(r["family_size"])
            if fs <= 9:
                by.setdefault(fs, {})[ds] = r
    if by:
        rows = []
        for fs in sorted(by):
            row = {"family_size": fs, "bound_large_family": 0.5, "bound_isolated": 2.0 / 3.0, "pointwise_no_damping": 1.0}
            for ds, r in by[fs].items():
                p = DS_NAME[ds]
                row[p + "_n_leaves"] = int(r["n_leaves"])
                for k in ("median", "q25", "q75", "min", "max"):
                    row["%s_%s" % (p, k)] = r[k]
            rows.append(row)
        wr_csv(os.path.join(out, "figA_c_self_response.csv"), rows)

    sib = {ds: res[ds]["sibling"] for ds in dss if res[ds]["sibling"]}
    if sib:
        rows = []
        for i, g in enumerate(same_grid(sib)):
            row = {"gamma": g}
            for ds, rs in sib.items():
                r = rs[i]
                p = DS_NAME[ds]
                row[p + "_max_gap_ratio_error"] = r["max_ratio_err"]
                row[p + "_max_relative_error"] = r["max_rel_err"]
                row[p + "_n_sibling_pairs"] = r["n_pairs"]
                row[p + "_n_users"] = r["n_users"]
            rows.append(row)
        wr_csv(os.path.join(out, "figB_a_sibling_order.csv"), rows)

    sweeps, ys, firsts, per_ds = jacobi_pooled(res)
    if sweeps is not None:
        rows = []
        for i, sw in enumerate(sweeps):
            row: Dict[str, object] = {"jacobi_sweep": int(sw)}
            for D in sorted(ys):
                row["D%d_error_median" % D] = ys[D][i]
                for ds, arr in per_ds[D].items():
                    row["%s_D%d_error_median" % (DS_NAME[ds], D)] = arr[i]
            rows.append(row)
        wr_csv(os.path.join(out, "figB_b_jacobi.csv"), rows)

    pts, slope_fwd, slope_dense = timing_points(res)
    syn_c = sorted(k[1] for k in pts if k[0] == "synthetic")
    real_c = sorted(k[1] for k in pts if k[0] == "real")
    rows = []
    for i in range(max(len(syn_c), len(real_c))):
        row = {}
        if i < len(real_c):
            a = pts[("real", real_c[i])]
            row.update({"real_C": real_c[i], "real_n_nodes": a[0], "real_two_pass_forward_us": a[1],
                        "real_two_pass_backward_us": a[2], "real_dense_solve_us": a[3] if np.isfinite(a[3]) else None})
        if i < len(syn_c):
            a = pts[("synthetic", syn_c[i])]
            row.update({"sampled_C": syn_c[i], "sampled_n_nodes": a[0], "sampled_two_pass_forward_us": a[1],
                        "sampled_two_pass_backward_us": a[2], "sampled_dense_solve_us": a[3] if np.isfinite(a[3]) else None})
        rows.append(row)
    if rows:
        wr_csv(os.path.join(out, "figB_c_time_per_node.csv"), rows)

    tp = max((fnum(r, "rel_err") for ds in dss for r in res[ds]["timing"] if r["source"] == "real"), default=1e-16)
    ann = [{"panel": "B(b)", "name": "two_pass_solver_max_rel_error", "value": tp, "note": "两遍扫树对稠密解的最大相对误差；图 B(b) 里 y=这个值的蓝色虚线"}]
    for D in sorted(firsts):
        ann.append({"panel": "B(b)", "name": "first_response_sweep_D%d" % D, "value": int(round(float(np.median(firsts[D])))),
                    "note": "D=%d 时另一条顶层枝第一次有响应的轮数（理论 %d）；图上是 y=1 处的倒三角" % (D, 2 * D + 3)})
    ann.append({"panel": "B(c)", "name": "slope_two_pass_loglog", "value": slope_fwd, "note": "抽样的树上两遍扫树的耗时对节点数的双对数斜率"})
    ann.append({"panel": "B(c)", "name": "slope_dense_loglog", "value": slope_dense, "note": "抽样的树上稠密解的耗时对节点数的双对数斜率"})
    wr_csv(os.path.join(out, "figB_annotations.csv"), ann)

    c = DS_COLOR
    L.append("图 A、图 B 各面板画的数据    （候选来自%s；和 figA_response_structure、figB_guarantees_cost 出自同一份结果）" % SRC_NAME[SOURCE])
    L.append("颜色：Beauty %s，Instruments %s，Yelp %s。表里缺的值留空。每个 csv 第一行是列名，数据集的名字是列名的前缀。" % (c["beauty"], c["instruments"], c["yelp"]))
    L.append("重新生成：python -u run_operator_analysis.py --stage figures --source %s（不到 1 分钟）。" % SOURCE)
    L.append("")
    L.append("[图 A(a)] " + "、".join(ker))
    L.append("  %s 的第 %d 个测试用户，%d 个候选的响应核。第 i 行第 j 列 = 候选 j 的电荷在候选 i 上引起的电位，除以候选 i 自己的电荷在它上面引起的电位（K_ij / K_ii）；"
             "行、列都按 SID 排过序；文件没有表头，可以直接当矩阵导入。" % (DS_NAME[kinfo["ds"]], int(kinfo["user"]), int(kinfo["stats"]["leaves"])))
    L.append("  画法：三张热图并排，标题分别是 gamma = %s；颜色 = log10(数值)，色标从 1e-4 到 1，小于 1e-4 的按 1e-4 画；三张下面一条共用的横向色条。"
             % ("、".join("%g" % float(g) for g in gam)))
    L.append("")
    L.append("[图 A(b)] figA_b_response.csv")
    L.append("  一行一个 gamma（共 %d 个，0.2 到 5），横轴 gamma 取对数。" % n_g)
    L.append("  每个数据集画四条线：<数据集>_same_deepest_per_candidate（实线）、_same_l2_per_candidate（长虚线）、_same_top_per_candidate（短划线）、"
             "_other_top_per_candidate（点线）；纵轴是“平均每个候选的响应 G_ij”，取对数。")
    L.append("  另有一条灰色虚线：<数据集>_self_Gii（三个数据集各画一条，几乎重合，所以都是灰色），纵轴同样是取对数。")
    L.append("  <数据集>_ancestors 是落在祖先节点上的份额，<数据集>_n_* 是每个候选平均有几处这种关系的候选，这两类图上没画。")
    L.append("")
    if by:
        L.append("[图 A(c)] figA_c_self_response.csv")
        L.append("  一行一个同族候选数（1 到 %d）。每个数据集一条线加空心圆点：<数据集>_median；它两侧的浅色带画在 <数据集>_q25 和 <数据集>_q75 之间。" % max(by))
        L.append("  三条水平参考线：bound_large_family = 0.5（红色虚线）、bound_isolated = 0.667（红色虚线）、pointwise_no_damping = 1（灰色点线）。")
        L.append("  横轴 0.4 到 9.9（刻度 1 到 9），纵轴 0.3 到 1.1（刻度 0.3、0.5、0.667、0.8、1）。")
        L.append("")
    if sib:
        L.append("[图 B(a)] figB_a_sibling_order.csv")
        L.append("  一行一个 gamma（共 %d 个）。每个数据集一条线加空心圆点：<数据集>_max_gap_ratio_error 对 gamma，横纵两轴都取对数。" % len(next(iter(sib.values()))))
        L.append("  <数据集>_max_relative_error、_n_sibling_pairs、_n_users 图上没画。")
        L.append("")
    if sweeps is not None:
        L.append("[图 B(b)] figB_b_jacobi.csv")
        L.append("  一行一轮（共 %d 轮）。四条线 D1_error_median、D2_error_median、D3_error_median、D4_error_median，颜色依次是 #56B4E9、#009F73、#E69F00、#16385B；纵轴取对数，范围 1e-17 到 3。" % len(sweeps))
        L.append("  带“Beauty_”等前缀的列是各数据集自己的中位数，图上没画（图上画的是三个数据集合并后的）。")
        L.append("  蓝色虚线和四个倒三角的数值在 figB_annotations.csv 里。")
        L.append("")
    if rows:
        L.append("[图 B(c)] figB_c_time_per_node.csv")
        L.append("  sampled_ 开头的列：从码表里随机抽候选拼成的大树，一行一个候选数 C。画三条经过各点的线：sampled_two_pass_forward_us（实线）、"
                 "sampled_two_pass_backward_us（虚线）、sampled_dense_solve_us（实线），颜色依次是 #0072B2、#56B4E9、#E69F00；每个点上画一个空心圆；"
                 "sampled_dense_solve_us 缺的两行（5000、10000 个候选）不画。")
        L.append("  real_ 开头的列：真实候选树（在第一行）。三个实心圆：real_two_pass_forward_us、real_two_pass_backward_us、real_dense_solve_us，对 real_n_nodes。")
        L.append("  横轴是节点数（sampled_n_nodes 或 real_n_nodes），纵轴是每个节点的微秒数，两轴都取对数。")
        L.append("")
    L.append("[figB_annotations.csv] 图上几条参考线、几个记号的数值：name 是名字，value 是数值，note 说明画在哪里。")
    with open(os.path.join(out, "README.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    log("画图用的数据写在 %s（每个面板一个表，说明见 README.txt）" % out)
    return out


def write_summary(root: str, res: dict, notes: List[str], elapsed: float) -> str:
    L: List[str] = []

    def line(cells: Sequence[str], widths: Sequence[int]) -> None:
        L.append("  ".join(str(c).ljust(w) for c, w in zip(cells, widths)).rstrip())

    def rule(n: int = 124) -> None:
        L.append("=" * n)

    rule()
    p = os.path.join(root, "elapsed.json")
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            elapsed = 60.0 * float(json.load(f)["minutes"])
    L.append("实验一：算子分析 汇总（只用 CPU；候选来自%s，C=%d；耗时 %.1f 分钟）" % (SRC_NAME[SOURCE], CFG["C"], elapsed / 60.0))
    rule()
    k = res["kernel"]
    L.append("图 A(a) 的请求：%s 的第 %d 个用户；%d 个候选、%d 个节点、%d 条顶层枝、同最深前缀的候选占 %.1f%%、最大的族 %d、最大的顶层枝 %d" % (
        DS_NAME[k["ds"]], int(k["user"]), k["stats"]["leaves"], k["n_nodes"], k["stats"]["top_branches"],
        100.0 * (1.0 - k["stats"]["singleton_frac"]), k["stats"]["max_family"], k["stats"]["max_top_branch"]))
    L.append("")
    for ds in res["datasets"]:
        rows = res[ds]["response"]
        if not rows:
            continue
        L.append("--- 图 A(b) 电荷响应的去向（%s；抽样 %s 个用户）---" % (DS_NAME[ds], rows[0]["n_users"]))
        line(["gamma", "自身", "祖先", "同最深前缀", "同二层前缀", "同顶层枝", "别的顶层枝"], [6, 8, 8, 12, 12, 12, 12])
        L.append("-" * 84)
        for r in rows:
            g = fnum(r, "gamma")
            if min(abs(g - t) for t in (0.2, 0.3, 0.5, 1.0, 2.0, 5.0)) > 0.06:
                continue
            line(["%.2f" % g, "%.4f" % fnum(r, "self"), "%.4f" % fnum(r, "ancestors"), "%.4f" % fnum(r, "same_deepest"),
                  "%.4f" % fnum(r, "same_l2"), "%.4f" % fnum(r, "same_top"), "%.4f" % fnum(r, "other_top")],
                 [6, 8, 8, 12, 12, 12, 12])
        L.append("")
    for ds in res["datasets"]:
        rows = res[ds]["self"]
        if not rows:
            continue
        L.append("--- 图 A(c) 自响应 G_ii（gamma=1；下界 0.5000、上界 0.6667）%s ---" % DS_NAME[ds])
        line(["同族候选数", "叶子数", "中位数", "四分位", "最小", "最大"], [12, 10, 10, 16, 10, 10])
        L.append("-" * 72)
        for r in rows[:12]:
            line([r["family_size"], r["n_leaves"], "%.4f" % fnum(r, "median"), "%.4f–%.4f" % (fnum(r, "q25"), fnum(r, "q75")),
                  "%.4f" % fnum(r, "min"), "%.4f" % fnum(r, "max")], [12, 10, 10, 16, 10, 10])
        if len(rows) > 12:
            L.append("（还有 %d 个更大的族，未列出）" % (len(rows) - 12))
        L.append("")
    L.append("--- 图 B(a) 兄弟保序恒等式（定理 3）：间隔之比 (phi_i-phi_j)/(x_i-x_j) 对 gamma/(gamma+1) 的误差 ---")
    ref_col = SOURCE == "diger"
    line(["数据集", "用户数", "兄弟对", "最大比值误差", "gamma", "最大相对误差"] + (["run 板块 2"] if ref_col else []),
         [12, 8, 10, 16, 8, 16] + ([14] if ref_col else []))
    L.append("-" * (90 if ref_col else 74))
    for ds in res["datasets"]:
        rows = res[ds]["sibling"]
        if not rows:
            continue
        worst = max(rows, key=lambda r: fnum(r, "max_ratio_err"))
        worst_rel = max(fnum(r, "max_rel_err") for r in rows)
        cells = [DS_NAME[ds], worst["n_users"], worst["n_pairs"], "%.3e" % fnum(worst, "max_ratio_err"), "%.4f" % fnum(worst, "gamma"),
                 "%.3e" % worst_rel]
        widths = [12, 8, 10, 16, 8, 16]
        if ref_col:
            cells.append("%.3e" % PAPER_SIBLING.get(ds, float("nan")))
            widths.append(14)
        line(cells, widths)
    L.append("")
    L.append("--- 图 B(b) Jacobi 迭代：另一条顶层枝的电位误差（三个数据集合并的中位数）---")
    line(["轮数"] + ["D=%d" % D for D in (1, 2, 3, 4)], [8, 16, 16, 16, 16])
    L.append("-" * 72)
    per = {D: [] for D in (1, 2, 3, 4)}
    for ds in res["datasets"]:
        for D in per:
            rows = [r for r in res[ds]["jacobi"] if int(r["D"]) == D]
            if rows:
                per[D].append(np.array([fnum(r, "err_median") for r in rows]))
    lens = {D: min((len(p) for p in per[D]), default=0) for D in per}
    for k in (0, 2, 4, 8, 16, 24, 40, 60, 80):
        if all(lens[D] > k for D in per if per[D]) and any(per[D] for D in per):
            cells = ["%d" % k]
            for D in per:
                cells.append("%.2e" % np.median([p[k] for p in per[D]]) if lens[D] > k else "-")
            line(cells, [8, 16, 16, 16, 16])
    for ds in res["datasets"]:
        for i in res[ds].get("jacobi_info", []):
            D = int((i["expected_first_sweep"] - 3) // 2)
            L.append("%s D=%d：%d 个用户，另一条枝第一次有响应的轮数中位数 %g（理论 %d）" % (
                DS_NAME[ds], D, i["n_users"], i["first_sweep_median"], i["expected_first_sweep"]))
    L.append("")
    L.append("--- 图 B(c) 每节点耗时（微秒；real = 真实候选树，synthetic = 从码表随机抽候选）---")
    line(["数据集", "来源", "C", "节点数", "两遍扫树", "反向一趟", "稠密解", "与稠密解的差"], [12, 10, 7, 9, 10, 10, 10, 14])
    L.append("-" * 96)
    for ds in res["datasets"]:
        for r in res[ds]["timing"]:
            td = r.get("t_dense_ms")
            line([DS_NAME[ds], r["source"], r["C"], "%.0f" % fnum(r, "n_nodes"),
                  "%.1f" % (fnum(r, "t_fwd_ms") * 1e3 / fnum(r, "n_nodes")), "%.1f" % (fnum(r, "t_bwd_ms") * 1e3 / fnum(r, "n_nodes")),
                  ("%.2f" % (fnum(r, "t_dense_ms") * 1e3 / fnum(r, "n_nodes"))) if td not in (None, "", "None") else "未算",
                  ("%.1e" % fnum(r, "rel_err")) if r.get("rel_err") not in (None, "", "None") else "-"],
                 [12, 10, 7, 9, 10, 10, 10, 14])
    L.append("")
    if SOURCE == "e2e":
        L.append("--- 管线核对：端到端模型的候选没有可对照的那一行，这一项不做 ---")
        L.append("")
    else:
        L.append("--- 管线核对：树场（gamma=1）在全量测试集上重排，与早先用同一批 DIGER 缓存算出的那一行比 ---")
        line(["数据集", "用户数", "HR@10", "NDCG@10", "SNIPS", "Coverage", "Gini", "与早先的最大差"], [12, 8, 8, 9, 8, 10, 8, 14])
        L.append("-" * 84)
        for ds in res["datasets"]:
            pc = res[ds].get("paper_check")
            if isinstance(pc, dict) and "HR10" in pc:
                line([DS_NAME[ds], pc["n_users"]] + ["%.4f" % pc[k] for k in ("HR10", "NDCG10", "SNIPS", "Coverage", "Gini")]
                     + ["%.1e" % pc["max_abs_diff"]], [12, 8, 8, 9, 8, 10, 8, 14])
                line(["  早先的数", ""] + ["%.4f" % x for x in pc["ref"]] + [""], [12, 8, 8, 9, 8, 10, 8, 14])
            else:
                L.append("%s：未做（%s）" % (DS_NAME[ds], pc.get("skipped", "quick 模式") if isinstance(pc, dict) else "quick 模式"))
        L.append("")
    L.append("--- 读图要点 ---")
    for n in notes:
        L.append("· " + n)
    rule()
    text = "\n".join(L) + "\n"
    with open(os.path.join(root, "operator_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text, end="", flush=True)
    return text


def selfcheck(opt) -> bool:
    import torch

    fails: List[str] = []
    n_pass = [0]

    def chk(cond: bool, msg: str) -> None:
        if cond:
            n_pass[0] += 1
            print("  PASS  %s" % msg, flush=True)
        else:
            fails.append(msg)
            print("  FAIL  %s" % msg, flush=True)

    t0 = time.time()
    ds = opt.datasets[0]
    try:
        d = load_ds(ds, opt.cache_dir)
    except (FileNotFoundError, ValueError) as e:
        log("[自检] 读不到候选：%s" % e)
        return False
    users = [u for u in range(min(d["n_users"], 400)) if (d["ids"][u] > 0).sum() >= 2][: int(opt.n_kernel_users)]
    users = users[:40 if not opt.quick else 8]
    print("[自检] 第 1/9 组：定理 1（预解算子对称、列和为 1、特征值在 (0,1]）", flush=True)
    e_sym = e_col = e_hi = 0.0
    e_lo = float("inf")
    for u in users:
        items, codes, lp = user_arrays(d, u)
        parent, n_int = prefix_tree(codes[:, : CFG["sem_levels"]])
        lam, Q = np.linalg.eigh(laplacian(parent))
        for g in (0.3, 1.0, 3.0):
            G = g * (Q * (1.0 / (lam + g))[None, :]) @ Q.T
            ev = np.linalg.eigvalsh(G)
            e_sym = max(e_sym, float(np.abs(G - G.T).max()))
            e_col = max(e_col, float(np.abs(G.sum(0) - 1.0).max()))
            e_lo = min(e_lo, float(ev.min()))
            e_hi = max(e_hi, float(ev.max()))
    chk(e_sym < 1e-12 and e_col < 1e-10 and e_lo > 0.0 and e_hi <= 1.0 + 1e-12,
        "对称误差 %.1e，列和误差 %.1e，特征值范围 [%.3f, %.6f]" % (e_sym, e_col, e_lo, e_hi))

    print("[自检] 第 2/9 组：定理 2（两遍扫树与稠密解一致，tree_field_layer 与本脚本的建树相同）", flush=True)
    e_tp = e_par = 0.0
    for u in users:
        items, codes, lp = user_arrays(d, u)
        parent, n_int = prefix_tree(codes[:, : CFG["sem_levels"]])
        topo = build_tree_topology([tuple(int(x) for x in row) for row in codes], sem_levels=CFG["sem_levels"])
        e_par = max(e_par, float(np.abs(topo.parent - parent).max())) if len(topo.parent) == len(parent) else 1.0
        L = laplacian(parent)
        for g in (0.3, 1.0, 3.0):
            rhs = np.random.default_rng(int(u) * 7 + int(g * 10)).normal(size=len(parent))
            sol = _two_pass_solve(topo, rhs, g)
            ref = np.linalg.solve(L + g * np.eye(len(parent)), rhs)
            e_tp = max(e_tp, float(np.abs(sol - ref).max() / np.abs(ref).max()))
    chk(e_par == 0.0, "两种建树方式的父节点数组完全相同（最大差 %g）" % e_par)
    chk(e_tp < 1e-10, "两遍扫树对稠密解的最大相对误差 %.2e" % e_tp)

    print("[自检] 第 3/9 组：gr.poisson.solve_field（论文表 IV、VII 用的求解器）与稠密解一致", flush=True)
    e_sf = 0.0
    n_order = 0
    for u in users:
        items, codes, lp = user_arrays(d, u)
        s = standardize(lp)
        parent, n_int = prefix_tree(codes[:, : CFG["sem_levels"]])
        n = len(parent)
        rho = np.array([float(d["pop"].z[it]) - d["tau"] for it in items])
        for g in (0.3, 1.0):
            ranked, _, phi = solve_field(items.tolist(), {int(it): float(sv) for it, sv in zip(items, s)},
                                         [tuple(int(x) for x in row) for row in codes], d["pop"], gamma=g, tau=d["tau"],
                                         sem_levels=CFG["sem_levels"], use_charge=True, normalize_s=False)
            s_full = np.zeros(n)
            cnt = np.zeros(n)
            s_full[n_int:] = s
            cnt[n_int:] = 1.0
            for v in range(n - 1, 0, -1):
                s_full[parent[v]] += s_full[v]
                cnt[parent[v]] += cnt[v]
            s_full[:n_int] = s_full[:n_int] / np.maximum(cnt[:n_int], 1.0)
            rhs = g * s_full
            rhs[n_int:] -= 0.5 * rho
            ref = np.linalg.solve(laplacian(parent) + g * np.eye(n), rhs)
            e_sf = max(e_sf, float(max(abs(phi[int(it)] - ref[n_int + i]) for i, it in enumerate(items))
                                    / np.abs(ref).max()))
            n_order += int([items[i] for i in np.argsort(-ref[n_int:], kind="stable")] == list(ranked))
    chk(e_sf < 1e-9, "电位最大相对误差 %.2e" % e_sf)
    chk(n_order == 2 * len(users), "排序与稠密解一致的用户数 %d / %d" % (n_order, 2 * len(users)))

    print("[自检] 第 4/9 组：定理 3（兄弟保序恒等式）", flush=True)
    e_sib, n_pairs = 0.0, 0
    for u in users:
        items, codes, lp = user_arrays(d, u)
        s = standardize(lp)
        topo = build_tree_topology([tuple(int(x) for x in row) for row in codes], sem_levels=CFG["sem_levels"])
        rho = np.array([float(d["pop"].z[it]) - d["tau"] for it in items])
        ii, jj = np.nonzero(np.triu(relations(codes[:, : CFG["sem_levels"]]) == 1, k=1))
        if ii.size == 0:
            continue
        n_pairs += int(ii.size)
        rho_full = np.zeros(topo.n_nodes)
        rho_full[topo.leaf_vids] = rho
        for g in (0.2, 0.5, 1.0, 3.0):
            phi = _two_pass_solve(topo, g * _aggregate_internal_s(topo, s) - 0.5 * rho_full, g)[topo.leaf_vids]
            x = s - rho / (2.0 * g)
            ratio = (phi[ii] - phi[jj]) / (x[ii] - x[jj])
            e_sib = max(e_sib, float(np.abs(ratio / (g / (g + 1.0)) - 1.0).max()))
    chk(n_pairs > 0 and e_sib < 1e-8, "%d 个兄弟对上的最大相对误差 %.2e" % (n_pairs, e_sib))

    print("[自检] 第 5/9 组：定理 4（自响应 G_ii 落在上下界之间）", flush=True)
    e_b = 0.0
    for u in users:
        items, codes, lp = user_arrays(d, u)
        parent, n_int = prefix_tree(codes[:, : CFG["sem_levels"]])
        lam, Q = np.linalg.eigh(laplacian(parent))
        for g in (0.3, 1.0, 3.0):
            gii = leaf_gii(Q, lam, n_int, g)
            e_b = max(e_b, float(max((g / (g + 1.0) - gii).max(), (gii - (g + 1.0) / (g + 2.0)).max())))
    chk(e_b < 1e-12, "越界的最大量 %.2e" % e_b)

    print("[自检] 第 6/9 组：定理 5（隐式梯度与稠密解的伴随方程一致）", flush=True)
    e_grad = 0.0
    for u in users[:12]:
        items, codes, lp = user_arrays(d, u)
        s = standardize(lp)
        topo = build_tree_topology([tuple(int(x) for x in row) for row in codes], sem_levels=CFG["sem_levels"])
        rho = np.array([float(d["pop"].z[it]) - d["tau"] for it in items])
        g = 1.0
        s64 = torch.tensor(s, dtype=torch.float64, requires_grad=True)
        r64 = torch.tensor(rho, dtype=torch.float64, requires_grad=True)
        g64 = torch.tensor(g, dtype=torch.float64, requires_grad=True)
        phi = TreeFieldFunction.apply(s64, r64, g64, topo)
        gv = torch.tensor(np.linspace(-1.0, 1.0, len(items)), dtype=torch.float64)
        (phi * gv).sum().backward()
        n = topo.n_nodes
        Egv = np.zeros(n)
        Egv[topo.leaf_vids] = gv.numpy()
        L = laplacian(topo.parent)
        lam = np.linalg.solve(L + g * np.eye(n), Egv)
        mt = lam[topo.leaf_vids].copy()
        for i, v in enumerate(topo.leaf_vids):
            a = topo.parent[v]
            while True:
                if topo.subtree_cnt[a] > 0:
                    mt[i] += lam[a] / topo.subtree_cnt[a]
                if a == 0:
                    break
                a = topo.parent[a]
        ref_s = g * mt
        ref_rho = -0.5 * lam[topo.leaf_vids]
        s_full = _aggregate_internal_s(topo, s)
        rho_full = np.zeros(n)
        rho_full[topo.leaf_vids] = rho
        phi_full = _two_pass_solve(topo, g * s_full - 0.5 * rho_full, g)
        ref_g = float(lam @ (s_full - phi_full))
        e_grad = max(e_grad, float(np.abs(s64.grad.numpy() - ref_s).max() / max(np.abs(ref_s).max(), 1e-300)),
                     float(np.abs(r64.grad.numpy() - ref_rho).max() / max(np.abs(ref_rho).max(), 1e-300)),
                     float(abs(float(g64.grad) - ref_g) / max(abs(ref_g), 1e-300)))
    chk(e_grad < 1e-9, "对 s、rho、gamma 三者梯度的最大相对误差 %.2e" % e_grad)

    print("[自检] 第 7/9 组：Jacobi 迭代收敛，且另一条顶层枝要到第 2D+3 轮的迭代值才非零", flush=True)
    e_j, first_bad = 0.0, 0
    for u in users[:6]:
        items, codes, lp = user_arrays(d, u)
        if len(np.unique(codes[:, 0])) < 2:
            continue
        far = np.flatnonzero(codes[:, 0] != codes[0, 0])
        for D in (1, 2, 3):
            parent, n_int = prefix_tree(codes[:, :D])
            n = len(parent)
            A = laplacian(parent) + np.eye(n)
            dg = np.diag(A).copy()
            b = np.zeros(n)
            b[n_int] = 1.0
            x = np.zeros(n)
            xstar = np.linalg.solve(A, b)
            off = A - np.diag(dg)
            scale = abs(float(xstar[n_int]))
            e0 = float(np.median(np.abs(xstar[n_int + far]))) / scale
            first = -1
            for k in range(3000):
                e = float(np.median(np.abs(x[n_int + far] - xstar[n_int + far])) / scale)
                if first < 0 and np.any(x[n_int + far] != 0.0):
                    first = k
                x = (b - off @ x) / dg
            if first < 0:
                first = 10 ** 6
            e_j = max(e_j, float(np.abs(x[n_int + far] - xstar[n_int + far]).max() / scale))
            first_bad += int(first != 2 * D + 3)
    chk(first_bad == 0, "首次非零的迭代值在 %d 棵树上全部是第 2D+3 轮（不符 %d 个）" % (len(users[:6]) * 3, first_bad))
    chk(e_j < 1e-8, "3000 轮之后的最大误差 %.2e" % e_j)

    print("[自检] 第 8/9 组：图 A(b) 的分类之和为 1，两次计算逐位相同", flush=True)
    a_rows, _ = _split_info(panel_response(ds, d, 12, CFG["seed"]))
    b_rows, _ = _split_info(panel_response(ds, d, 12, CFG["seed"]))
    e_sum = max(abs(sum(fnum(r, k) for k in ("self", "same_deepest", "same_l2", "same_top", "other_top", "ancestors")) - 1.0)
                for r in a_rows)
    same = all(fnum(x, k) == fnum(y, k) for x, y in zip(a_rows, b_rows)
               for k in ("self", "same_deepest", "same_l2", "same_top", "other_top", "ancestors"))
    chk(e_sum < 1e-9 and same and a_rows == b_rows, "分类之和与 1 的最大差 %.1e；两次结果%s" % (e_sum, "相同" if same else "不同"))

    print("[自检] 第 9/9 组：关系矩阵与树统计", flush=True)
    items, codes, lp = user_arrays(d, users[0])
    rel = relations(codes[:, :3])
    st = tree_stats(codes)
    chk(rel.shape == (len(items), len(items)) and int(np.triu(rel, 1).max()) <= 4 and 0.0 <= st["singleton_frac"] <= 1.0
        and st["max_family"] == int(((rel == 1).sum(1) + 1).max()),
        "关系矩阵 %s，同族候选最多的族 %d，孤立候选占 %.1f%%" % (rel.shape, st["max_family"], 100 * st["singleton_frac"]))

    log("自检：%d 项通过，%d 项失败，用时 %.0f 秒" % (n_pass[0], len(fails), time.time() - t0))
    if fails:
        for f in fails:
            log("没有通过：" + f)
    return not fails


def parse_args():
    global SOURCE
    ap = argparse.ArgumentParser(description="实验一：算子分析（只用 CPU）。不带参数就从头跑到尾。")
    ap.add_argument("--source", default="diger", choices=["diger", "e2e"],
                    help="候选来自哪里。diger（默认）= 冻结的 DIGER 的 200 束候选缓存，本机就能跑；"
                         "e2e = 端到端模型自己的候选，要先有 run_exposure_analysis.py 的导出")
    ap.add_argument("--datasets", nargs="+", default=list(CFG["datasets"]), choices=list(CFG["datasets"]))
    ap.add_argument("--out_root", default=None, help="默认 output/operator_analysis；--source e2e 时是 output/operator_analysis_e2e")
    ap.add_argument("--cache_dir", default=None, help="候选缓存所在的目录；默认见 --source 的说明")
    ap.add_argument("--quick", action="store_true", help="很小的抽样走一遍流程（结果不能用）")
    ap.add_argument("--force", action="store_true", help="已有结果的面板也重算")
    ap.add_argument("--no_selfcheck", action="store_true", help="跳过自检")
    ap.add_argument("--selfcheck", action="store_true", help="只做自检")
    ap.add_argument("--stage", default="all", choices=["all", "compute", "figures"])
    ap.add_argument("--n_kernel_users", type=int, default=CFG["n_kernel_users"])
    ap.add_argument("--n_self_users", type=int, default=CFG["n_self_users"])
    ap.add_argument("--n_sibling_users", type=int, default=CFG["n_sibling_users"])
    ap.add_argument("--n_jacobi_users", type=int, default=CFG["n_jacobi_users"])
    ap.add_argument("--jacobi_sweeps", type=int, default=CFG["jacobi_sweeps"])
    ap.add_argument("--n_time_users", type=int, default=CFG["n_time_users"])
    opt = ap.parse_args()
    SOURCE = opt.source
    e2e = SOURCE == "e2e"
    opt.out_root = os.path.abspath(opt.out_root or (CFG["out_root_e2e"] if e2e else CFG["out_root"]))
    opt.cache_dir = os.path.abspath(opt.cache_dir or (CFG["e2e_dir"] if e2e else CFG["cache_dir"]))
    log("候选来自%s（%s），结果写到 %s" % (SRC_NAME[SOURCE], opt.cache_dir, opt.out_root))
    if opt.quick:
        opt.out_root = os.path.join(opt.out_root + "_quick")
        opt.n_kernel_users, opt.n_self_users, opt.n_sibling_users = 30, 120, 120
        opt.n_jacobi_users, opt.jacobi_sweeps, opt.n_time_users = 20, 30, 8
    return opt


def main() -> None:
    opt = parse_args()
    t0 = time.time()
    if not opt.no_selfcheck:
        ok = selfcheck(opt)
        if opt.selfcheck:
            sys.exit(0 if ok else 1)
        if not ok:
            log("自检没有通过，没有开始计算。先看上面的 FAIL 行。")
            sys.exit(1)
    if opt.stage in ("all", "compute"):
        compute(opt)
    if opt.stage in ("all", "figures"):
        res = load_results(opt)
        notes = fig_a(opt.out_root, res) + fig_b(opt.out_root, res)
        write_plot_data(opt.out_root, res)
        write_summary(opt.out_root, res, notes, time.time() - t0)
        log("图和汇总已写到 %s" % opt.out_root)
    log("全部完成，用时 %.1f 分钟" % ((time.time() - t0) / 60.0))


if __name__ == "__main__":
    main()