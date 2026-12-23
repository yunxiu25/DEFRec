from __future__ import annotations

import gc
import glob
import json
import math
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
for _p in (ROOT_DIR, SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gr.data import build_benchmark

CONFIG = {
    "datasets": ["beauty", "instruments", "yelp"],
    "out_dir": os.path.join(ROOT_DIR, "assets", "static_codebooks"),
    "d_cf": 128,
    "n_layers": 2,
    "n_heads": 4,
    "dropout": 0.3,
    "max_his_len": 50,
    "sasrec_epochs": 40,
    "sasrec_batch_size": 256,
    "sasrec_lr": 1e-3,
    "sasrec_wd": 1e-2,
    "sasrec_early_stop": 6,
    "valid_max_users": 5000,
    "d_sem": 128,
    "alpha_cf_max": 0.55,
    "cf_conf_thresh": 5,
    "sem_levels": 3,
    "code_num": 256,
    "kmeans_iters": 30,
    "arq_rounds": 2,
    "arq_kmeans_iters": 10,
    "sinkhorn_eps": 0.01,
    "sinkhorn_iters": 50,
    "device": "cuda",
    "seed": 2020,
}


class _SeqDataset(Dataset):
    def __init__(self, samples: List[Tuple[List[int], int]], max_len: int) -> None:
        self.samples = [(h[-max_len:], int(t)) for h, t in samples]
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, int]:
        hist, tgt = self.samples[idx]
        arr = np.zeros(self.max_len, dtype=np.int64)
        arr[-len(hist) :] = hist
        return arr, tgt


class _LightSASRec(nn.Module):
    def __init__(self, n_items: int, d_model: int, max_len: int, n_layers: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.item_emb = nn.Embedding(n_items + 1, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_drop = nn.Dropout(dropout)
        self.emb_ln = nn.LayerNorm(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.final_ln = nn.LayerNorm(d_model)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def encode_user(self, seq_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = seq_ids.shape
        pos = torch.arange(seq_len, device=seq_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.emb_drop(self.emb_ln(self.item_emb(seq_ids) + self.pos_emb(pos)))
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=seq_ids.device, dtype=torch.bool), diagonal=1)
        pad_mask = seq_ids.eq(0)
        h = self.encoder(x, mask=causal_mask, src_key_padding_mask=pad_mask)
        return self.final_ln(h[:, -1, :])


@torch.inference_mode()
def _eval_sasrec(
    model: _LightSASRec,
    valid_samples: List[Tuple[List[int], int]],
    device: torch.device,
    max_len: int,
    batch_size: int,
) -> Tuple[float, float]:
    model.eval()
    loader = DataLoader(_SeqDataset(valid_samples, max_len=max_len), batch_size=batch_size, shuffle=False)
    item_w = model.item_emb.weight[1:]
    hit_sum, ndcg_sum, total = 0.0, 0.0, 0
    for seq_ids, targets in loader:
        seq_ids = seq_ids.to(device)
        u_vec = model.encode_user(seq_ids)
        top10 = torch.topk(torch.matmul(u_vec, item_w.t()), k=10, dim=1).indices.cpu().numpy() + 1
        tgts = targets.numpy()
        for row, tgt in zip(top10, tgts):
            if tgt in row:
                rank = int(np.where(row == tgt)[0][0])
                hit_sum += 1.0
                ndcg_sum += 1.0 / math.log2(rank + 2)
        total += len(tgts)
    return hit_sum / max(total, 1), ndcg_sum / max(total, 1)


def _train_sasrec_embeddings(
    dataset_name: str,
    train_samples: List[Tuple[List[int], int]],
    valid_samples: List[Tuple[List[int], int]],
    n_items: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    max_len = int(CONFIG["max_his_len"])
    bsz = int(CONFIG["sasrec_batch_size"])
    epochs = int(CONFIG["sasrec_epochs"])

    item_counts = np.zeros(n_items + 1, dtype=np.int64)
    for hist, tgt in train_samples:
        for it in hist:
            if 0 < it <= n_items:
                item_counts[it] += 1
        if 0 < tgt <= n_items:
            item_counts[tgt] += 1

    tr_loader = DataLoader(_SeqDataset(train_samples, max_len=max_len), batch_size=bsz, shuffle=True)
    val_sub = valid_samples[: CONFIG["valid_max_users"]] if CONFIG["valid_max_users"] else valid_samples

    model = _LightSASRec(
        n_items=n_items,
        d_model=int(CONFIG["d_cf"]),
        max_len=max_len,
        n_layers=int(CONFIG["n_layers"]),
        n_heads=int(CONFIG["n_heads"]),
        dropout=float(CONFIG["dropout"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(CONFIG["sasrec_lr"]), weight_decay=float(CONFIG["sasrec_wd"])
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_ndcg, best_hr, best_emb, no_imp = -1.0, 0.0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        pbar = tqdm(tr_loader, total=len(tr_loader), desc=f"[{dataset_name}] SASRec Ep {ep}/{epochs}", ncols=110)
        for step, (seq_ids, targets) in enumerate(pbar):
            seq_ids = seq_ids.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)

            u_vec = model.encode_user(seq_ids)
            item_w = model.item_emb.weight[1:]
            loss = F.cross_entropy(torch.matmul(u_vec, item_w.t()), targets - 1)
            if not torch.isfinite(loss):
                raise RuntimeError(f"[{dataset_name}] SASRec 非有限损失: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.item())
            pbar.set_postfix(loss=f"{loss_sum / (step + 1):.3f}")
        scheduler.step()

        hr10, ndcg10 = _eval_sasrec(model, val_sub, device, max_len, bsz)
        if ndcg10 > best_ndcg:
            best_ndcg, best_hr, no_imp = ndcg10, hr10, 0
            best_emb = model.item_emb.weight.detach().cpu().numpy().astype(np.float32).copy()
            print(f"[{dataset_name} SASRec Best] Ep {ep} | Valid HR@10={hr10:.4f}, NDCG@10={ndcg10:.4f}")
        else:
            no_imp += 1
            if no_imp >= int(CONFIG["sasrec_early_stop"]):
                print(f"[{dataset_name} SASRec EarlyStop] Best Valid HR@10={best_hr:.4f}, NDCG@10={best_ndcg:.4f}")
                break

    assert best_emb is not None
    del model, optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_emb, item_counts


def _fuse_semantic_and_collab(
    sem_raw: np.ndarray,
    cf_emb: np.ndarray,
    item_counts: np.ndarray,
    n_items: int,
    d_sem: int,
    alpha_cf_max: float,
    conf_thresh: int,
) -> np.ndarray:
    if sem_raw.shape[0] == n_items:
        sem_full = np.zeros((n_items + 1, sem_raw.shape[1]), dtype=np.float32)
        sem_full[1:] = sem_raw.astype(np.float32)
    elif sem_raw.shape[0] >= n_items + 1:
        sem_full = sem_raw[: n_items + 1].astype(np.float32)
    else:
        raise ValueError(f"语义嵌入行数 {sem_raw.shape[0]} 小于物品数 {n_items}")

    x_sem = sem_full[1:].astype(np.float64)
    x_sem = x_sem - x_sem.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(x_sem, full_matrices=False)
    k = min(d_sem, u.shape[1])
    sem_proj = np.zeros((n_items, d_sem), dtype=np.float64)
    sem_proj[:, :k] = u[:, :k] * s[:k]
    sem_norm = sem_proj / np.maximum(np.linalg.norm(sem_proj, axis=1, keepdims=True), 1e-12)

    cf_sub = cf_emb[1 : n_items + 1].astype(np.float64)
    cf_norm = cf_sub / np.maximum(np.linalg.norm(cf_sub, axis=1, keepdims=True), 1e-12)

    cnts = item_counts[1 : n_items + 1].astype(np.float64)
    conf = np.minimum(1.0, np.log1p(cnts) / max(math.log1p(conf_thresh), 1e-6))
    alpha_vec = alpha_cf_max * conf
    w_sem = np.sqrt(np.clip(1.0 - alpha_vec, 0.0, 1.0))[:, None]
    w_cf = np.sqrt(np.clip(alpha_vec, 0.0, 1.0))[:, None]

    fused_items = np.concatenate([w_sem * sem_norm, w_cf * cf_norm], axis=1)
    fused_items = fused_items / np.maximum(np.linalg.norm(fused_items, axis=1, keepdims=True), 1e-12)

    fused_full = np.zeros((n_items + 1, fused_items.shape[1]), dtype=np.float32)
    fused_full[1:] = fused_items.astype(np.float32)
    return fused_full


@torch.no_grad()
def _sinkhorn_assign_and_update(
    x: torch.Tensor,
    centroids: torch.Tensor,
    n_iters: int,
    sk_eps: float,
    sk_iters: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n_clusters = centroids.size(0)
    for _ in range(n_iters):
        dists = torch.cdist(x, centroids).pow(2)
        assign = dists.argmin(dim=1)
        for k in range(n_clusters):
            mask = assign.eq(k)
            if mask.any():
                centroids[k] = x[mask].mean(dim=0)
            else:
                far_idx = int(dists.min(dim=1).values.argmax().item())
                centroids[k] = x[far_idx]

    dists = torch.cdist(x, centroids).pow(2)
    d_std = dists.std().clamp_min(1e-6)
    cost = (dists - dists.min(dim=1, keepdim=True).values) / d_std
    q = torch.exp(-cost / max(sk_eps, 1e-4)).clamp_min(1e-12)
    for _ in range(sk_iters):
        q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-12)
        q = q / q.sum(dim=0, keepdim=True).clamp_min(1e-12)
    codes = q.argmax(dim=1)

    for k in range(n_clusters):
        mask = codes.eq(k)
        if mask.any():
            centroids[k] = x[mask].mean(dim=0)
    return codes, centroids


@torch.no_grad()
def _init_kmeans_pp(x: torch.Tensor, n_clusters: int, rng: np.random.Generator) -> torch.Tensor:
    n_samples, dim = x.shape
    centroids = torch.empty((n_clusters, dim), device=x.device, dtype=x.dtype)
    centroids[0] = x[int(rng.integers(0, n_samples))]
    min_dist = torch.cdist(x, centroids[0:1]).squeeze(1).pow(2)
    for k in range(1, n_clusters):
        probs = (min_dist / min_dist.sum().clamp_min(1e-12)).cpu().numpy()
        centroids[k] = x[int(rng.choice(n_samples, p=probs))]
        d_new = torch.cdist(x, centroids[k : k + 1]).squeeze(1).pow(2)
        min_dist = torch.minimum(min_dist, d_new)
    return centroids


@torch.no_grad()
def _build_hierarchical_static_codes(
    fused_full: np.ndarray,
    sem_levels: int,
    code_num: int,
    device: torch.device,
    seed: int,
) -> Tuple[List[List[int]], Dict[str, object]]:
    n_items = fused_full.shape[0] - 1
    rng = np.random.default_rng(seed)
    x_orig = torch.from_numpy(fused_full[1:]).float().to(device)
    sk_eps = float(CONFIG["sinkhorn_eps"])
    sk_iters = int(CONFIG["sinkhorn_iters"])

    codes_list: List[torch.Tensor] = []
    centroids_list: List[torch.Tensor] = []
    residual = x_orig.clone()
    for lv in range(sem_levels):
        c_init = _init_kmeans_pp(residual, code_num, rng)
        c_codes, c_cents = _sinkhorn_assign_and_update(
            residual, c_init, n_iters=int(CONFIG["kmeans_iters"]), sk_eps=sk_eps, sk_iters=sk_iters
        )
        codes_list.append(c_codes)
        centroids_list.append(c_cents)
        residual = residual - c_cents[c_codes]
    init_mse = float(residual.pow(2).mean().item())

    for _ in range(int(CONFIG["arq_rounds"])):
        for lv in range(sem_levels):
            other_recon = sum(
                centroids_list[m][codes_list[m]] for m in range(sem_levels) if m != lv
            )
            target_res = x_orig - other_recon
            c_codes, c_cents = _sinkhorn_assign_and_update(
                target_res,
                centroids_list[lv].clone(),
                n_iters=int(CONFIG["arq_kmeans_iters"]),
                sk_eps=sk_eps,
                sk_iters=sk_iters,
            )
            codes_list[lv] = c_codes
            centroids_list[lv] = c_cents

    final_recon = sum(centroids_list[m][codes_list[m]] for m in range(sem_levels))
    final_mse = float((x_orig - final_recon).pow(2).mean().item())

    level_codes = np.stack([c.cpu().numpy() for c in codes_list], axis=1)
    active_counts = [int(np.unique(level_codes[:, lv]).size) for lv in range(sem_levels)]

    prefix_counter: Dict[Tuple[int, ...], int] = {}
    full_codes: List[List[int]] = [[-1] * (sem_levels + 1)]
    max_collision = 0
    for idx in range(n_items):
        pref = tuple(int(c) for c in level_codes[idx])
        suffix = prefix_counter.get(pref, 0)
        if suffix >= code_num:
            raise RuntimeError(f"前缀 {pref} 冲突数超过 {code_num}")
        prefix_counter[pref] = suffix + 1
        max_collision = max(max_collision, suffix + 1)
        full_codes.append([*pref, suffix])

    stats = {
        "n_items": n_items,
        "active_per_level": active_counts,
        "init_mse": round(init_mse, 6),
        "post_arq_mse": round(final_mse, 6),
        "unique_3level_prefixes": len(prefix_counter),
        "max_collision_bucket": max_collision,
    }
    return full_codes, stats


def build_one_dataset(dataset_name: str, device: torch.device) -> None:
    torch.manual_seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])

    data_dir = os.path.join(ROOT_DIR, "dataset", dataset_name)
    npy_list = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
    if not npy_list:
        raise FileNotFoundError(f"在 {data_dir} 中未找到静态文本嵌入 *.npy")
    emb_npy_path = npy_list[0]

    print(
        f"\n########################################################################\n"
        f"# [Static Collab+Sem ARQ-SID] dataset={dataset_name} | sem_emb={emb_npy_path}\n"
        f"########################################################################"
    )
    bench = build_benchmark(data_dir=data_dir, name=dataset_name)
    n_items = bench.n_items - 1

    cf_emb, item_counts = _train_sasrec_embeddings(dataset_name, bench.train, bench.valid, n_items, device)
    sem_raw = np.load(emb_npy_path)
    fused_full = _fuse_semantic_and_collab(
        sem_raw=sem_raw,
        cf_emb=cf_emb,
        item_counts=item_counts,
        n_items=n_items,
        d_sem=int(CONFIG["d_sem"]),
        alpha_cf_max=float(CONFIG["alpha_cf_max"]),
        conf_thresh=int(CONFIG["cf_conf_thresh"]),
    )

    full_codes, stats = _build_hierarchical_static_codes(
        fused_full=fused_full,
        sem_levels=int(CONFIG["sem_levels"]),
        code_num=int(CONFIG["code_num"]),
        device=device,
        seed=int(CONFIG["seed"]),
    )

    os.makedirs(CONFIG["out_dir"], exist_ok=True)
    code_out = os.path.join(CONFIG["out_dir"], f"{dataset_name}.static_code.json")
    emb_out = os.path.join(CONFIG["out_dir"], f"{dataset_name}_fused_emb.npy")
    with open(code_out, "w", encoding="utf-8") as f:
        json.dump(full_codes, f)
    np.save(emb_out, fused_full)

    print(f"[Done] {dataset_name} 纯静态 ARQ 码表: {code_out}")
    print(f"[Done] {dataset_name} 融合嵌入: {emb_out} (shape={fused_full.shape})")
    print(f"[Stats] {stats}")


def main() -> None:
    device = torch.device(CONFIG["device"] if torch.cuda.is_available() else "cpu")
    for dataset_name in CONFIG["datasets"]:
        build_one_dataset(dataset_name, device)
    print("\n[All Done] 全部数据集的离线静态 ARQ 层级码表已构建完成。")


if __name__ == "__main__":
    main()