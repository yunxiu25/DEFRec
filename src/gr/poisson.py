from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm

from .measure import compute_slate_metrics, validate_metrics
from .trie import BeamConfig, decon_beam

def solve_field(
    items: Sequence[int],
    s_leaf: Dict[int, float],
    paths: Sequence[Tuple[int, ...]],
    pop,
    gamma: float,
    tau: float = 0.0,
    M: Optional[int] = None,
    sem_levels: Optional[int] = None,
    edge_weights: Optional[Sequence[float]] = None,
    use_charge: bool = True,
    normalize_s: bool = False,
) -> Tuple[List[int], float, Dict[int, float]]:
    if gamma <= 0.0 or not math.isfinite(gamma):
        raise ValueError(f"gamma 必须为有限正数，当前为: {gamma}")
    if not items:
        return [], 0.0, {}

    t0 = time.perf_counter()
    raw_len = len(paths[0])
    d_sem = sem_levels if sem_levels is not None else (M if M is not None else raw_len)
    d_sem = max(1, min(d_sem, raw_len))

    s_vals = np.array([float(s_leaf[it]) for it in items], dtype=np.float64)
    if normalize_s and s_vals.size > 1:
        std = float(s_vals.std())
        if std > 1e-8:
            s_vals = (s_vals - float(s_vals.mean())) / std

    if edge_weights is None:
        w_by_depth = [1.0] * (d_sem + 2)
    else:
        w_list = [float(w) for w in edge_weights]
        if any(w <= 0.0 or not math.isfinite(w) for w in w_list):
            raise ValueError(f"edge_weights 必须全为有限正数，当前为: {w_list}")
        if len(w_list) == d_sem:
            w_by_depth = [1.0] + w_list + [w_list[-1]]
        elif len(w_list) == d_sem + 1:
            w_by_depth = [1.0] + w_list
        else:
            raise ValueError(
                f"edge_weights 长度应为 {d_sem} 或 {d_sem + 1}，实际为 {len(w_list)}"
            )

    idx_of: Dict[Tuple[int, ...], int] = {(): 0}
    parent: List[int] = [0]
    edge_w: List[float] = [0.0]

    for p in paths:
        sem_p = p[:d_sem]
        for level in range(1, d_sem + 1):
            pre = sem_p[:level]
            if pre not in idx_of:
                idx_of[pre] = len(idx_of)
                parent.append(idx_of[sem_p[: level - 1]])
                edge_w.append(w_by_depth[level])

    leaf_nodes: List[Tuple[int, int, float]] = []
    seen_items: set[int] = set()
    leaf_edge_weight = w_by_depth[d_sem + 1]
    for it, p, sv in zip(items, paths, s_vals):
        it_int = int(it)
        if it_int in seen_items:
            continue
        seen_items.add(it_int)
        sem_p = p[:d_sem]
        vid = len(parent)
        parent.append(idx_of[sem_p])
        edge_w.append(leaf_edge_weight)
        leaf_nodes.append((vid, it_int, float(sv)))

    n = len(parent)

    s = np.zeros(n, dtype=np.float64)
    subtree_sum = np.zeros(n, dtype=np.float64)
    subtree_cnt = np.zeros(n, dtype=np.int64)
    rho = np.zeros(n, dtype=np.float64)

    for vid, it_int, sv in leaf_nodes:
        s[vid] = sv
        subtree_sum[vid] = sv
        subtree_cnt[vid] = 1
        if use_charge:
            rho[vid] = float(pop.z[it_int]) - float(tau)

    for v in range(n - 1, 0, -1):
        p_idx = parent[v]
        subtree_sum[p_idx] += subtree_sum[v]
        subtree_cnt[p_idx] += subtree_cnt[v]

    n_internal = n - len(leaf_nodes)
    for v in range(n_internal):
        if subtree_cnt[v] > 0:
            s[v] = subtree_sum[v] / subtree_cnt[v]

    deg = np.zeros(n, dtype=np.float64)
    for v in range(1, n):
        w = edge_w[v]
        deg[v] += w
        deg[parent[v]] += w

    b = gamma * s - 0.5 * rho
    a = deg + gamma

    for v in range(n - 1, 0, -1):
        p_idx = parent[v]
        w = edge_w[v]
        factor = w / a[v]
        a[p_idx] -= factor * w
        b[p_idx] += factor * b[v]

    phi = np.zeros(n, dtype=np.float64)
    phi[0] = b[0] / a[0]
    for v in range(1, n):
        phi[v] = (b[v] + edge_w[v] * phi[parent[v]]) / a[v]

    phi_leaf = {it_int: float(phi[vid]) for vid, it_int, _ in leaf_nodes}
    ranked = sorted(leaf_nodes, key=lambda row: -phi[row[0]])
    return [row[1] for row in ranked], time.perf_counter() - t0, phi_leaf

@torch.no_grad()
def poisdec_decode(
    model,
    trie,
    pop,
    hist_sid: torch.Tensor,
    amateur=None,
    beta: float = 0.0,
    gamma: float = 1.0,
    tau: float = 0.0,
    C: int = 200,
    K: int = 10,
    sem_levels: Optional[int] = None,
    edge_weights: Optional[Sequence[float]] = None,
    use_charge: bool = True,
    normalize_s: bool = False,
) -> Tuple[List[int], float, float]:
    t0 = time.perf_counter()
    got = decon_beam(
        model,
        hist_sid,
        trie,
        pop,
        amateur=amateur,
        cfg=BeamConfig(K=C, B=C, beta=beta),
    )
    t_gpu = time.perf_counter() - t0
    if not got:
        return [], t_gpu, 0.0
    items = [g[0] for g in got]
    s_leaf = {g[0]: g[2] for g in got}
    paths = [g[3] for g in got]
    slate, t_cpu, _ = solve_field(
        items,
        s_leaf,
        paths,
        pop,
        gamma=gamma,
        tau=tau,
        M=trie.M,
        sem_levels=sem_levels,
        edge_weights=edge_weights,
        use_charge=use_charge,
        normalize_s=normalize_s,
    )
    return slate[:K], t_gpu, t_cpu

def evaluate_from_cache(
    cache,
    pop,
    gamma: float,
    tau: float = 0.0,
    K: int = 10,
    C: Optional[int] = None,
    sem_levels: int = 3,
    edge_weights: Optional[Sequence[float]] = None,
    use_charge: bool = True,
    normalize_s: bool = True,
    batch_size: int = 256,
    max_users: Optional[int] = None,
    desc: Optional[str] = None,
) -> Dict[str, float]:
    n_total = len(cache) if max_users is None else min(len(cache), max_users)
    n_batches = math.ceil(n_total / batch_size)

    all_slates: List[List[int]] = []
    all_targets: List[int] = []
    cpu_times: List[float] = []

    mode_tag = "Field(rho=0)" if not use_charge else f"PoissonDecon(gamma={gamma:g})"
    pbar = tqdm(
        range(n_batches),
        desc=desc or mode_tag,
        ncols=115,
        leave=True,
    )

    for b_idx in pbar:
        start = b_idx * batch_size
        end = min(start + batch_size, n_total)
        batch_slates: List[List[int]] = []
        batch_targets: List[int] = []

        for u_idx in range(start, end):
            items, codes, scores, tgt_i = cache.get_user(u_idx, limit=C)
            if not items:
                batch_slates.append([])
                batch_targets.append(tgt_i)
                continue
            s_leaf = {it: sc for it, sc in zip(items, scores)}
            paths = [tuple(int(x) for x in row) for row in codes]
            slate, t_cpu, _ = solve_field(
                items,
                s_leaf,
                paths,
                pop,
                gamma=gamma,
                tau=tau,
                sem_levels=sem_levels,
                edge_weights=edge_weights,
                use_charge=use_charge,
                normalize_s=normalize_s,
            )
            batch_slates.append(slate[:K])
            batch_targets.append(tgt_i)
            cpu_times.append(t_cpu)

        all_slates.extend(batch_slates)
        all_targets.extend(batch_targets)

        running = compute_slate_metrics(all_slates, all_targets, pop, K=K)
        validate_metrics(running, step_label=f"{mode_tag} batch {b_idx + 1}/{n_batches}")
        pbar.set_postfix(
            HR10=f"{running['HR10']:.4f}",
            N10=f"{running['NDCG10']:.4f}",
            SNIPS=f"{running['HR10_snips']:.4f}",
            Cov=f"{running['coverage']:.3f}",
            ms=f"{(np.mean(cpu_times) * 1000.0 if cpu_times else 0.0):.2f}",
        )

    final_metrics = compute_slate_metrics(all_slates, all_targets, pop, K=K)
    final_metrics["avg_cpu_ms"] = float(np.mean(cpu_times) * 1000.0) if cpu_times else 0.0
    validate_metrics(final_metrics, step_label=f"{mode_tag} FINAL")
    return final_metrics