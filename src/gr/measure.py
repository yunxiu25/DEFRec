from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm

from .data import ARSIDSeqDataset, pad_collate
from .trie import BeamConfig, decon_beam

EVAL_COLS = [
    "HR5",
    "HR10",
    "NDCG5",
    "NDCG10",
    "HR10_ips",
    "HR10_snips",
    "tail_hit10",
    "avg_logpop",
    "coverage",
    "gini",
    "tail_frac_recs",
    "n_users",
]

def cod(x, y) -> float:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.std() < 1e-9 or y_arr.std() < 1e-9:
        return 0.0
    slope = np.cov(x_arr, y_arr)[0, 1] / (y_arr.var() + 1e-12)
    intercept = x_arr.mean() - slope * y_arr.mean()
    ss_res = float(((x_arr - (intercept + slope * y_arr)) ** 2).sum())
    ss_tot = float(((x_arr - x_arr.mean()) ** 2).sum())
    return 1.0 - ss_res / max(ss_tot, 1e-12)

@torch.no_grad()
def score_paths(model, hist_sid: torch.Tensor, paths, device) -> np.ndarray:
    k_count, code_len = len(paths), len(paths[0])
    tot = np.zeros(k_count, dtype=np.float64)
    for level in range(code_len):
        codes = torch.zeros(k_count, level, dtype=torch.long, device=device)
        if level > 0:
            for row_idx, path in enumerate(paths):
                codes[row_idx] = torch.tensor(path[:level], device=device)
        lp = torch.log_softmax(model.logits_at(hist_sid, codes), -1).float().cpu().numpy()
        for row_idx, path in enumerate(paths):
            tot[row_idx] += lp[row_idx, path[level]]
    return tot

def _gini(counts: np.ndarray) -> float:
    p = np.sort(np.asarray(counts, dtype=np.float64))
    n = len(p)
    if n == 0 or p.sum() <= 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(p) / (n * p.sum()))

def compute_slate_metrics(
    slates: Sequence[Sequence[int]],
    targets: Sequence[int],
    pop,
    K: int = 10,
    p_min: float = 0.01,
) -> Dict[str, float]:
    n_users = len(targets)
    if n_users == 0:
        raise ValueError("评测样本为空，无法计算指标")

    phat = np.clip(pop.count / max(pop.count.max(), 1), p_min, 1.0)
    hits_5: List[float] = []
    hits_10: List[float] = []
    ndcg_5: List[float] = []
    ndcg_10: List[float] = []
    ips_num: List[float] = []
    ips_den: List[float] = []
    tail_hit10: List[float] = []
    rec_pops: List[float] = []
    rec_items: List[int] = []

    for recs, tgt_i in zip(slates, targets):
        top_recs = list(recs)[:K]
        rank = top_recs.index(tgt_i) if tgt_i in top_recs else -1
        h5 = 1.0 if 0 <= rank < 5 else 0.0
        h10 = 1.0 if 0 <= rank < 10 else 0.0
        hits_5.append(h5)
        hits_10.append(h10)
        ndcg_5.append(1.0 / math.log2(rank + 2) if 0 <= rank < 5 else 0.0)
        ndcg_10.append(1.0 / math.log2(rank + 2) if 0 <= rank < 10 else 0.0)

        inv_p = 1.0 / float(phat[tgt_i])
        ips_num.append(inv_p if h10 > 0.0 else 0.0)
        ips_den.append(inv_p)
        tail_hit10.append(1.0 if (h10 > 0.0 and bool(pop.is_tail[tgt_i])) else 0.0)
        rec_pops.extend(float(pop.z[i]) for i in top_recs)
        rec_items.extend(top_recs)

    if rec_items:
        rec_arr = np.asarray(rec_items, dtype=np.int64)
        cnt = np.bincount(rec_arr, minlength=pop.count.size)[1:]
        coverage = len(np.unique(rec_arr)) / float(max(pop.nz.sum(), 1))
        gini = _gini(cnt)
        tail_frac = float(pop.is_tail[rec_arr].mean())
        avg_logpop = float(np.mean(rec_pops))
    else:
        coverage, gini, tail_frac, avg_logpop = 0.0, 0.0, 0.0, 0.0

    return {
        "HR5": float(np.mean(hits_5)),
        "HR10": float(np.mean(hits_10)),
        "NDCG5": float(np.mean(ndcg_5)),
        "NDCG10": float(np.mean(ndcg_10)),
        "HR10_ips": float(np.mean(ips_num)),
        "HR10_snips": float(np.sum(ips_num) / max(float(np.sum(ips_den)), 1e-9)),
        "tail_hit10": float(np.mean(tail_hit10)),
        "avg_logpop": avg_logpop,
        "coverage": float(coverage),
        "gini": float(gini),
        "tail_frac_recs": tail_frac,
        "n_users": float(n_users),
    }

def validate_metrics(metrics: Dict[str, float], step_label: str = "") -> None:
    prefix = f"[{step_label}] " if step_label else ""
    for key, val in metrics.items():
        if not math.isfinite(float(val)):
            raise ValueError(f"{prefix}指标 {key} 出现非有限值 (NaN/Inf): {val}")

    bounded_01 = ("HR5", "HR10", "NDCG5", "NDCG10", "HR10_snips", "tail_hit10", "coverage", "gini", "tail_frac_recs")
    for key in bounded_01:
        if key in metrics:
            v = float(metrics[key])
            if not (-1e-9 <= v <= 1.0 + 1e-9):
                raise ValueError(f"{prefix}指标 {key}={v:.6f} 超出合法区间 [0, 1]")

    if "HR5" in metrics and "HR10" in metrics:
        if metrics["HR5"] > metrics["HR10"] + 1e-9:
            raise ValueError(
                f"{prefix}单调性异常: HR5 ({metrics['HR5']:.6f}) > HR10 ({metrics['HR10']:.6f})"
            )
    if "NDCG5" in metrics and "NDCG10" in metrics:
        if metrics["NDCG5"] > metrics["NDCG10"] + 1e-9:
            raise ValueError(
                f"{prefix}单调性异常: NDCG5 ({metrics['NDCG5']:.6f}) > NDCG10 ({metrics['NDCG10']:.6f})"
            )

@torch.no_grad()
def evaluate(
    model,
    trie,
    pop,
    seqs,
    sid: np.ndarray,
    device,
    cfg: BeamConfig,
    amateur=None,
    max_users: Optional[int] = None,
    split: str = "test",
    seed: int = 0,
    batch_size: int = 32,
    desc: str = "Evaluate",
) -> Dict[str, float]:
    from torch.utils.data import DataLoader

    ds = ARSIDSeqDataset(seqs, split=split)
    if max_users and len(ds) > max_users:
        idx = np.random.default_rng(seed).permutation(len(ds))[:max_users].tolist()
        ds = torch.utils.data.Subset(ds, idx)

    loader = DataLoader(ds, batch_size=batch_size, collate_fn=lambda b: pad_collate(b))
    all_slates: List[List[int]] = []
    all_targets: List[int] = []

    pbar = tqdm(loader, total=len(loader), desc=desc, ncols=115)
    for b_idx, (hist_batch, tgt_batch) in enumerate(pbar):
        hist_np = hist_batch.numpy()
        tgt_list = tgt_batch.tolist()
        for row_idx in range(hist_batch.size(0)):
            hist_sid = torch.from_numpy(sid[hist_np[row_idx : row_idx + 1]]).long().to(device)
            got = decon_beam(model, hist_sid, trie, pop, amateur=amateur, cfg=cfg)
            all_slates.append([g[0] for g in got][: cfg.K])
            all_targets.append(int(tgt_list[row_idx]))

        running = compute_slate_metrics(all_slates, all_targets, pop, K=cfg.K)
        validate_metrics(running, step_label=f"{desc} batch {b_idx + 1}/{len(loader)}")
        pbar.set_postfix(
            HR10=f"{running['HR10']:.4f}",
            N10=f"{running['NDCG10']:.4f}",
            SNIPS=f"{running['HR10_snips']:.4f}",
            Cov=f"{running['coverage']:.3f}",
        )

    final_metrics = compute_slate_metrics(all_slates, all_targets, pop, K=cfg.K)
    validate_metrics(final_metrics, step_label=f"{desc} FINAL")
    return final_metrics

@torch.no_grad()
def e0_measure(
    model,
    amateurs,
    trie,
    pop,
    seqs,
    sid: np.ndarray,
    device,
    K: int = 20,
    B: int = 20,
    max_users: int = 200,
    split: str = "test",
    seed: int = 0,
    batch_size: int = 32,
):
    from torch.utils.data import DataLoader
    from .amateur import AugAmateurOnline, MarginalNGram

    ds = ARSIDSeqDataset(seqs, split=split)
    idx = (
        np.random.default_rng(seed).permutation(len(ds))[:max_users].tolist()
        if len(ds) > max_users
        else np.arange(len(ds)).tolist()
    )
    loader = DataLoader(
        torch.utils.data.Subset(ds, idx),
        batch_size=batch_size,
        collate_fn=lambda b: pad_collate(b),
    )
    res: Dict[str, List[float]] = {k: [] for k in amateurs}
    pbar = tqdm(loader, total=len(loader), desc="E0 Measure", ncols=115)
    for b_idx, (hist_batch, _) in enumerate(pbar):
        hist_np = hist_batch.numpy()
        for row_idx in range(hist_batch.size(0)):
            items_np = hist_np[row_idx]
            hist_sid = torch.from_numpy(sid[hist_np[row_idx : row_idx + 1]]).long().to(device)
            got = decon_beam(model, hist_sid, trie, pop, cfg=BeamConfig(K=K, B=B))
            if len(got) < 3:
                continue
            paths = [g[3] for g in got]
            x = np.array([g[1] for g in got])
            for name, am in amateurs.items():
                if isinstance(am, MarginalNGram):
                    y = np.array([am.path_logp(p) for p in paths])
                elif isinstance(am, AugAmateurOnline):
                    am.bind(items_np[items_np > 0])
                    y = score_paths(am, hist_sid, paths, device)
                else:
                    y = score_paths(am.model, hist_sid, paths, device)
                r2 = cod(x, y)
                if not math.isfinite(r2):
                    raise ValueError(f"[E0 batch {b_idx + 1}] {name} 出现非有限 R^2: {r2}")
                res[name].append(r2)

        postfix = {k: f"{np.mean(v):.3f}" for k, v in res.items() if v}
        pbar.set_postfix(**postfix)

    summary = {
        k: dict(
            mean=float(np.mean(v)),
            median=float(np.median(v)),
            q25=float(np.quantile(v, 0.25)),
            q75=float(np.quantile(v, 0.75)),
            frac_gt03=float((np.array(v) > 0.3).mean()),
            n=len(v),
        )
        for k, v in res.items()
        if v
    }
    return res, summary

@torch.no_grad()
def oracle_decompose(
    model,
    trie,
    pop,
    seqs,
    sid: np.ndarray,
    device,
    cfg: BeamConfig,
    amateur=None,
    max_users: int = 300,
    split: str = "test",
    seed: int = 0,
    beam_hi: int = 512,
    batch_size: int = 32,
):
    from torch.utils.data import DataLoader

    ds = ARSIDSeqDataset(seqs, split=split)
    if len(ds) > max_users:
        ds = torch.utils.data.Subset(
            ds, np.random.default_rng(seed).permutation(len(ds))[:max_users].tolist()
        )
    loader = DataLoader(ds, batch_size=batch_size, collate_fn=lambda b: pad_collate(b))
    u_hits: List[float] = []
    h0_hits: List[float] = []
    hb_hits: List[float] = []
    base_cfg = BeamConfig(K=cfg.K, B=cfg.B)
    hi_cfg = BeamConfig(K=cfg.K, B=beam_hi)

    pbar = tqdm(loader, total=len(loader), desc="Oracle Decompose", ncols=115)
    for hist_batch, tgt_batch in pbar:
        hist_np = hist_batch.numpy()
        tgt_list = tgt_batch.tolist()
        for row_idx in range(hist_batch.size(0)):
            tgt_i = int(tgt_list[row_idx])
            hist_sid = torch.from_numpy(sid[hist_np[row_idx : row_idx + 1]]).long().to(device)
            recs_hi = [g[0] for g in decon_beam(model, hist_sid, trie, pop, cfg=hi_cfg)][: cfg.K]
            u_hits.append(1.0 if tgt_i in recs_hi else 0.0)
            for hits, c, am in ((h0_hits, base_cfg, None), (hb_hits, cfg, amateur)):
                recs = [
                    g[0]
                    for g in decon_beam(
                        model,
                        hist_sid,
                        trie,
                        pop,
                        amateur=am if cfg.beta != 0 else None,
                        cfg=c,
                    )
                ][: cfg.K]
                hits.append(1.0 if tgt_i in recs else 0.0)
        pbar.set_postfix(
            U=f"{np.mean(u_hits):.4f}",
            H0=f"{np.mean(h0_hits):.4f}",
            Hb=f"{np.mean(hb_hits):.4f}",
        )

    u_val, h0_val, hb_val = float(np.mean(u_hits)), float(np.mean(h0_hits)), float(np.mean(hb_hits))
    eps_total = u_val - h0_val
    eps_pop = max(0.0, hb_val - h0_val)
    return dict(
        U=u_val,
        H0=h0_val,
        Hb=hb_val,
        eps_total=eps_total,
        eps_pop=eps_pop,
        eps_struct=max(0.0, u_val - max(h0_val, hb_val)),
        pop_share=eps_pop / max(eps_total, 1e-9),
        n=len(u_hits),
    )