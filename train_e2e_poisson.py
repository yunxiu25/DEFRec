from __future__ import annotations

import csv
import gc
import glob
import json
import math
import os
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import T5Config, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
for _p in (ROOT_DIR, SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gr.data import build_benchmark
from gr.measure import compute_slate_metrics, validate_metrics
from gr.popularity import PopStats

try:
    from gr.tree_field_layer import TreeFieldFunction, build_tree_topology
except ImportError:
    from tree_field_layer import TreeFieldFunction, build_tree_topology

CONFIG = {
    "datasets": ["instruments"],
    "use_static_collab_codebook": True,
    "static_codebook_dir": os.path.join(ROOT_DIR, "assets", "static_codebooks"),
    "code_search_dir": os.path.join(ROOT_DIR, "assets", "diger_ckpt"),
    "ckpt_save_dir": os.path.join(ROOT_DIR, "assets", "checkpoints"),
    "out_root": os.path.join(ROOT_DIR, "output"),
    "code_map": {
        "beauty": "80.code.json",
        "instruments": "95.code.json",
        "yelp": "194.code.json",
    },
    "dataset_configs": {
        "beauty": {
            "epochs": 120,
            "field_warmup_epochs": 90,
            "green_anneal_epoch": 45,
            "train_batch_size": 256,
            "eval_batch_size": 32,
            "lr": 1e-3,
            "weight_decay": 0.05,
            "warmup_steps": 500,
            "early_stop": 15,
        },
        "instruments": {
            "epochs": 112,
            "field_warmup_epochs": 100,
            "green_anneal_epoch": 30,
            "min_warmup_save_epoch": 60,
            "train_batch_size": 256,
            "eval_batch_size": 32,
            "lr": 1e-3,
            "weight_decay": 0.05,
            "warmup_steps": 500,
            "field_lr": 1.5e-5,
            "alpha_field": 0.04,
            "ips_power": 0.10,
            "gamma_min": 0.90,
            "gamma_max": 2.40,
            "init_gamma": 1.50,
            "gamma_reg": 0.03,
            "val_ndcg_weight": 1.5,
            "val_snips_weight": 0.25,
            "min_field_epochs": 6,
            "early_stop": 6,
        },
        "yelp": {
            "epochs": 215,
            "field_warmup_epochs": 185,
            "green_anneal_epoch": 90,
            "train_batch_size": 256,
            "eval_batch_size": 32,
            "lr": 1e-3,
            "weight_decay": 0.05,
            "warmup_steps": 500,
            "early_stop": 20,
        },
    },
    "use_semantic_init": True,
    "use_green_soft_label": True,
    "codebook_knn_k": 8,
    "codebook_sim_temp": 0.10,
    "codebook_kappa": 30.0,
    "field_batch_size": 64,
    "field_max_samples": 32000,
    "k_train_cands": 32,
    "field_lr": 1e-4,
    "lr_ctrl": 8e-4,
    "alpha_field": 0.10,
    "temperature": 0.30,
    "ips_power": 0.15,
    "gamma_min": 0.65,
    "gamma_max": 2.20,
    "init_gamma": 1.35,
    "gamma_reg": 0.02,
    "val_snips_weight": 0.15,
    "eval_every_warmup": 5,
    "min_field_epochs": 10,
    "sem_levels": 3,
    "edge_weights": None,
    "normalize_s": True,
    "tau_quantile": 0.5,
    "num_beams": 200,
    "valid_max_users": 5000,
    "test_max_users": None,
    "max_his_len": 50,
    "use_bf16": False,
    "device": "cuda",
    "seed": 2020,
    "code_length": 4,
    "code_num": 256,
    "d_model": 128,
    "d_ff": 512,
    "encoder_layers": 6,
    "decoder_layers": 6,
    "num_heads": 4,
    "d_kv": 64,
    "dropout_rate": 0.1,
    "max_length": 210,
}


class BoundedNormGammaController(nn.Module):

    def __init__(
        self,
        in_dim: int = 8,
        hidden_dim: int = 32,
        gamma_min: float = 0.65,
        gamma_max: float = 2.20,
        init_gamma: float = 1.35,
    ) -> None:
        super().__init__()
        self.gamma_min = float(gamma_min)
        self.gamma_span = float(gamma_max - gamma_min)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        p0 = max(1e-3, min(1.0 - 1e-3, (init_gamma - self.gamma_min) / max(self.gamma_span, 1e-6)))
        init_bias = math.log(p0 / (1.0 - p0))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, init_bias)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.gamma_min + self.gamma_span * torch.sigmoid(self.net(feat).squeeze(-1))


def _resolve_code_json(dataset_name: str) -> str:
    if CONFIG.get("use_static_collab_codebook", False):
        path = os.path.join(CONFIG["static_codebook_dir"], f"{dataset_name}.static_code.json")
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"未找到纯静态融合码表: {path}，请先运行 `python build_collab_static_sid.py`"
            )
        return path
    fname = CONFIG["code_map"].get(dataset_name)
    if not fname:
        raise KeyError(f"CONFIG['code_map'] 中未配置数据集 {dataset_name}")
    path = os.path.join(CONFIG["code_search_dir"], fname)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"未找到 {dataset_name} 对应的静态码表: {path}")
    return path


def _resolve_emb_npy(dataset_name: str, data_dir: str) -> Optional[str]:
    if CONFIG.get("use_static_collab_codebook", False):
        fused_path = os.path.join(CONFIG["static_codebook_dir"], f"{dataset_name}_fused_emb.npy")
        if os.path.isfile(fused_path):
            return fused_path
    found = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
    return found[0] if found else None


def _compute_codebook_centroids(
    item_emb_raw: np.ndarray,
    codes_np: np.ndarray,
    sem_levels: int,
    vocab_size: int,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    n_items = codes_np.shape[0]
    dim = item_emb_raw.shape[1]
    if item_emb_raw.shape[0] == n_items - 1:
        item_emb = np.zeros((n_items, dim), dtype=np.float32)
        item_emb[1:] = item_emb_raw.astype(np.float32)
    elif item_emb_raw.shape[0] >= n_items:
        item_emb = item_emb_raw[:n_items].astype(np.float32)
    else:
        raise ValueError(f"语义嵌入行数 {item_emb_raw.shape[0]} 与物品数 {n_items} 不匹配")

    centroids_list: List[np.ndarray] = []
    active_masks: List[np.ndarray] = []
    for lv in range(sem_levels):
        sums = np.zeros((vocab_size, dim), dtype=np.float64)
        cnts = np.zeros(vocab_size, dtype=np.int64)
        for item_id in range(1, n_items):
            c = int(codes_np[item_id, lv])
            if 0 <= c < vocab_size:
                sums[c] += item_emb[item_id]
                cnts[c] += 1
        active = cnts > 0
        cents = np.zeros((vocab_size, dim), dtype=np.float64)
        cents[active] = sums[active] / cnts[active, None]
        centroids_list.append(cents)
        active_masks.append(active)
    return centroids_list, active_masks


def _compute_svd_init(
    centroids: np.ndarray,
    active: np.ndarray,
    d_model: int,
    target_std: float,
    seed: int = 2020,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vocab_size = centroids.shape[0]
    out = rng.normal(0.0, target_std, size=(vocab_size, d_model)).astype(np.float32)
    act_idx = np.flatnonzero(active)
    if act_idx.size < 2:
        return out

    x = centroids[act_idx]
    x = x - x.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    k = min(d_model, u.shape[1])
    proj = np.zeros((act_idx.size, d_model), dtype=np.float64)
    proj[:, :k] = u[:, :k] * s[:k]
    std = float(proj.std())
    if std > 1e-8:
        proj = proj * (target_std / std)
    out[act_idx] = proj.astype(np.float32)
    return out


def _build_codebook_green_targets(
    centroids_list: List[np.ndarray],
    active_masks: List[np.ndarray],
    code_len: int,
    vocab_size: int,
    knn_k: int = 8,
    sim_temp: float = 0.10,
    kappa: float = 30.0,
) -> List[np.ndarray]:
    green_mats: List[np.ndarray] = []
    sem_levels = len(centroids_list)

    for lv in range(code_len):
        if lv >= sem_levels:
            green_mats.append(np.eye(vocab_size, dtype=np.float32))
            continue

        cents = centroids_list[lv]
        active = active_masks[lv]
        norms = np.linalg.norm(cents, axis=1, keepdims=True)
        unit = np.divide(cents, np.maximum(norms, 1e-12))
        sim = unit @ unit.T

        w_mat = np.zeros((vocab_size, vocab_size), dtype=np.float64)
        act_idx = np.flatnonzero(active)
        for i in act_idx:
            row_sim = sim[i].copy()
            row_sim[~active] = -1e9
            row_sim[i] = -1e9
            k_eff = min(knn_k, max(0, act_idx.size - 1))
            if k_eff == 0:
                continue
            nbrs = np.argpartition(row_sim, -k_eff)[-k_eff:]
            vals = np.exp((row_sim[nbrs] - row_sim[nbrs].max()) / max(sim_temp, 1e-4))
            vals = vals / max(float(vals.sum()), 1e-12)
            w_mat[i, nbrs] = vals

        w_sym = 0.5 * (w_mat + w_mat.T)
        deg = w_sym.sum(axis=1)
        lap = np.diag(deg) - w_sym

        a_mat = np.eye(vocab_size, dtype=np.float64) + (1.0 / max(kappa, 1e-6)) * lap
        g_mat = np.linalg.inv(a_mat)
        g_mat = np.clip(g_mat, 0.0, None)
        g_mat /= np.maximum(g_mat.sum(axis=1, keepdims=True), 1e-12)
        green_mats.append(g_mat.astype(np.float32))

    return green_mats


def _atomic_save_best(payload: dict, path: str) -> None:
    abs_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=os.path.basename(abs_path) + ".",
            suffix=".tmp",
            dir=os.path.dirname(abs_path),
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
        torch.save(payload, tmp_path)
        os.replace(tmp_path, abs_path)
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _reorder_past_kv(t5_model, past_kv, beam_idx: torch.Tensor):
    if past_kv is None:
        return None
    if hasattr(past_kv, "batch_select_indices"):
        past_kv.batch_select_indices(beam_idx)
        return past_kv
    if hasattr(past_kv, "reorder_cache"):
        past_kv.reorder_cache(beam_idx)
        return past_kv
    if hasattr(t5_model, "_reorder_cache"):
        return t5_model._reorder_cache(past_kv, beam_idx)
    return tuple(
        tuple(tensor.index_select(0, beam_idx) for tensor in layer_past)
        for layer_past in past_kv
    )


def _build_trie_and_pools(codes_raw: List[List[int]], code_len: int, vocab_size: int):
    allowed: List[Dict[Tuple[int, ...], set[int]]] = [{} for _ in range(code_len)]
    code_to_item: Dict[Tuple[int, ...], int] = {}
    l1_pool: Dict[int, List[int]] = {}
    l2_pool: Dict[Tuple[int, int], List[int]] = {}
    valid_items: List[int] = []

    for item_id, row in enumerate(codes_raw):
        if item_id == 0:
            continue
        if any(int(c) < 0 or int(c) >= vocab_size for c in row[:code_len]):
            continue
        tup = tuple(int(c) for c in row[:code_len])
        code_to_item[tup] = item_id
        valid_items.append(item_id)
        l1_pool.setdefault(tup[0], []).append(item_id)
        l2_pool.setdefault((tup[0], tup[1]), []).append(item_id)
        for lv in range(code_len):
            allowed[lv].setdefault(tup[:lv], set()).add(tup[lv])

    allowed_arrays = [
        {prefix: np.array(sorted(toks), dtype=np.int64) for prefix, toks in lv_map.items()}
        for lv_map in allowed
    ]
    return allowed_arrays, code_to_item, l1_pool, l2_pool, np.asarray(valid_items, dtype=np.int64)


def _extract_user_features(hist: List[int], s_norm: np.ndarray, items: List[int], pop: PopStats) -> np.ndarray:
    valid_hist = [it for it in hist if 0 < it < pop.z.size]
    hist_len = math.log1p(len(valid_hist))
    if valid_hist:
        hz = pop.z[valid_hist]
        h_pop_mean, h_pop_std = float(hz.mean()), float(hz.std())
        h_tail_frac = float(pop.is_tail[valid_hist].mean())
    else:
        h_pop_mean, h_pop_std, h_tail_frac = 0.0, 0.0, 0.5

    s_sorted = np.sort(s_norm)[::-1]
    margin_1_10 = float(s_sorted[0] - s_sorted[min(9, len(s_sorted) - 1)])
    margin_10_20 = float(s_sorted[min(9, len(s_sorted) - 1)] - s_sorted[min(19, len(s_sorted) - 1)])
    probs = np.exp(s_norm - s_norm.max())
    probs = probs / max(float(probs.sum()), 1e-12)
    cand_entropy = float(-(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum()) / math.log(max(len(s_norm), 2))
    top10_pop = float(np.mean([float(pop.z[it]) for it in items[:10]])) if items else 0.0

    return np.array(
        [hist_len, h_pop_mean, h_pop_std, h_tail_frac, margin_1_10, margin_10_20, cand_entropy, top10_pop],
        dtype=np.float32,
    )


class _SampleDataset(Dataset):
    def __init__(self, samples: List[Tuple[List[int], int]], max_his_len: int) -> None:
        self.samples = [(h[-max_his_len:], int(t)) for h, t in samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[List[int], int]:
        return self.samples[idx]


def _right_pad_collate(batch: List[Tuple[List[int], int]]):
    hists, tgts = zip(*batch)
    tensors = [torch.tensor(h, dtype=torch.long) for h in hists]
    padded = pad_sequence(tensors, batch_first=True, padding_value=0)
    return padded, torch.tensor(tgts, dtype=torch.long), list(hists)


def _sample_train_candidates(
    tgt_id: int,
    codes_np: np.ndarray,
    l1_pool: Dict[int, List[int]],
    l2_pool: Dict[Tuple[int, int], List[int]],
    valid_items: np.ndarray,
    k_cands: int,
    rng: np.random.Generator,
) -> List[int]:
    chosen: List[int] = [tgt_id]
    seen = {tgt_id}
    c0, c1 = int(codes_np[tgt_id, 0]), int(codes_np[tgt_id, 1])

    hard_quota = k_cands // 2
    for pool in (l2_pool.get((c0, c1), []), l1_pool.get(c0, [])):
        if len(chosen) >= hard_quota:
            break
        if len(pool) > 1:
            picks = rng.choice(pool, size=min(len(pool), hard_quota), replace=False)
            for it in picks:
                it_i = int(it)
                if it_i not in seen:
                    chosen.append(it_i)
                    seen.add(it_i)
                    if len(chosen) >= hard_quota:
                        break

    while len(chosen) < k_cands:
        draws = rng.choice(valid_items, size=(k_cands - len(chosen)) * 2, replace=True)
        for it in draws:
            it_i = int(it)
            if it_i not in seen:
                chosen.append(it_i)
                seen.add(it_i)
                if len(chosen) >= k_cands:
                    break
    return chosen


def _encode_inputs(
    t5: T5ForConditionalGeneration,
    token_embeddings: nn.ModuleList,
    item_code: torch.Tensor,
    hist_ids: torch.Tensor,
    code_len: int,
    d_model: int,
):
    bsz = hist_ids.size(0)
    flat_codes = item_code[hist_ids].reshape(bsz, -1)
    enc_mask = flat_codes.ne(-1)
    safe_codes = flat_codes.clamp_min(0)
    inputs_embeds = torch.zeros(bsz, flat_codes.size(1), d_model, device=hist_ids.device)
    for lv in range(code_len):
        inputs_embeds[:, lv::code_len] = token_embeddings[lv](safe_codes[:, lv::code_len])
    start_emb = t5.shared.weight[0].view(1, 1, -1)
    inputs_embeds = torch.where(enc_mask.unsqueeze(-1), inputs_embeds, start_emb)
    return inputs_embeds, enc_mask.long()


def _score_candidates_diff(
    t5: T5ForConditionalGeneration,
    token_embeddings: nn.ModuleList,
    enc_hidden: torch.Tensor,
    enc_mask: torch.Tensor,
    cand_codes: torch.Tensor,
    code_len: int,
    d_model: int,
    use_amp: bool,
) -> torch.Tensor:
    bsz, k_cands, _ = cand_codes.shape
    flat_cands = cand_codes.reshape(bsz * k_cands, code_len)
    enc_h_exp = enc_hidden.repeat_interleave(k_cands, dim=0)
    enc_m_exp = enc_mask.repeat_interleave(k_cands, dim=0)

    dec_embeds = torch.empty(bsz * k_cands, code_len, d_model, device=cand_codes.device)
    dec_embeds[:, 0] = t5.shared.weight[0]
    for lv in range(1, code_len):
        dec_embeds[:, lv] = token_embeddings[lv - 1](flat_cands[:, lv - 1])

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        out = t5(
            encoder_outputs=BaseModelOutput(last_hidden_state=enc_h_exp),
            attention_mask=enc_m_exp,
            decoder_inputs_embeds=dec_embeds,
            use_cache=False,
            output_hidden_states=True,
        )
    dec_h = out.decoder_hidden_states[-1].float()
    joint_logp = torch.zeros(bsz * k_cands, device=cand_codes.device, dtype=torch.float32)
    for lv in range(code_len):
        logits_lv = torch.matmul(dec_h[:, lv], token_embeddings[lv].weight.float().t())
        logp_lv = F.log_softmax(logits_lv, dim=-1)
        joint_logp = joint_logp + logp_lv.gather(1, flat_cands[:, lv : lv + 1]).squeeze(1)
    return joint_logp.view(bsz, k_cands)


@torch.inference_mode()
def _evaluate_model(
    t5: T5ForConditionalGeneration,
    token_embeddings: nn.ModuleList,
    ctrl: BoundedNormGammaController,
    item_code: torch.Tensor,
    allowed_tables,
    code_to_item: Dict[Tuple[int, ...], int],
    samples: List[Tuple[List[int], int]],
    pop: PopStats,
    tau: float,
    eval_batch_size: int,
    device: torch.device,
    use_amp: bool,
    use_field: bool,
    desc: str,
) -> Tuple[Dict[str, float], Dict[str, float], np.ndarray]:
    t5.eval()
    token_embeddings.eval()
    ctrl.eval()

    code_len = int(CONFIG["code_length"])
    vocab_size = int(CONFIG["code_num"])
    num_beams = int(CONFIG["num_beams"]) if use_field else 20
    d_model = int(CONFIG["d_model"])

    ds = _SampleDataset(samples, max_his_len=CONFIG["max_his_len"])
    loader = DataLoader(ds, batch_size=eval_batch_size, shuffle=False, collate_fn=_right_pad_collate)

    mask_lv0 = torch.full((vocab_size,), -1e9, dtype=torch.float32, device=device)
    mask_lv0[torch.from_numpy(allowed_tables[0][()]).to(device)] = 0.0
    token_w = [emb.weight.float() for emb in token_embeddings]
    start_vec = t5.shared.weight[0].float()

    raw_slates: List[List[int]] = []
    field_slates: List[List[int]] = []
    all_targets: List[int] = []
    all_gammas: List[float] = []

    pbar = tqdm(loader, total=len(loader), desc=desc, ncols=115)
    for b_idx, (hist_ids, targets, raw_hists) in enumerate(pbar):
        bsz = hist_ids.size(0)
        hist_ids = hist_ids.to(device)
        inputs_embeds, enc_mask = _encode_inputs(t5, token_embeddings, item_code, hist_ids, code_len, d_model)

        start_embeds = start_vec.view(1, 1, -1).expand(bsz, 1, -1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            enc_out = t5.get_encoder()(inputs_embeds=inputs_embeds, attention_mask=enc_mask, return_dict=True)
            out0 = t5(
                encoder_outputs=enc_out,
                attention_mask=enc_mask,
                decoder_inputs_embeds=start_embeds,
                use_cache=True,
                output_hidden_states=True,
            )

        dec_h0 = out0.decoder_hidden_states[-1][:, 0].float()
        logp0 = F.log_softmax(torch.matmul(dec_h0, token_w[0].t()), dim=-1) + mask_lv0.unsqueeze(0)
        top_s0, top_t0 = torch.topk(logp0, k=num_beams, dim=1, largest=True, sorted=True)
        dec_tokens = top_t0.reshape(-1, 1)
        beam_scores = top_s0.reshape(-1)

        expand_idx = torch.arange(bsz, device=device).repeat_interleave(num_beams)
        past_kv = _reorder_past_kv(t5, out0.past_key_values, expand_idx)
        enc_mask_exp = enc_mask.index_select(0, expand_idx)
        enc_hidden_exp = BaseModelOutput(last_hidden_state=enc_out.last_hidden_state.index_select(0, expand_idx))
        beam_offset = expand_idx * num_beams

        for step in range(1, code_len):
            step_embed = F.embedding(dec_tokens[:, -1], token_w[step - 1]).unsqueeze(1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = t5(
                    encoder_outputs=enc_hidden_exp,
                    attention_mask=enc_mask_exp,
                    decoder_inputs_embeds=step_embed,
                    past_key_values=past_kv,
                    use_cache=True,
                    output_hidden_states=True,
                )
            dec_h = out.decoder_hidden_states[-1][:, 0].float()
            logp = F.log_softmax(torch.matmul(dec_h, token_w[step].t()), dim=-1)

            prefixes_cpu = dec_tokens.cpu().numpy()
            alive_cpu = (beam_scores > -1e8).cpu().numpy()
            trie_mask_np = np.full((bsz * num_beams, vocab_size), -1e9, dtype=np.float32)
            lvl_map = allowed_tables[step]
            for row_idx in np.flatnonzero(alive_cpu):
                valid_toks = lvl_map.get(tuple(prefixes_cpu[row_idx].tolist()))
                if valid_toks is not None:
                    trie_mask_np[row_idx, valid_toks] = 0.0
            logp = logp + torch.from_numpy(trie_mask_np).to(device, non_blocking=True)

            cand_scores = (logp + beam_scores.unsqueeze(1)).view(bsz, num_beams * vocab_size)
            top_s, top_idx = torch.topk(cand_scores, k=num_beams, dim=1, largest=True, sorted=True)
            parent_beam = torch.div(top_idx, vocab_size, rounding_mode="floor").reshape(-1)
            next_tok = (top_idx % vocab_size).reshape(-1)
            gather_idx = parent_beam + beam_offset
            dec_tokens = torch.cat([dec_tokens[gather_idx], next_tok.unsqueeze(1)], dim=1)
            beam_scores = top_s.reshape(-1)
            if step < code_len - 1:
                past_kv = _reorder_past_kv(t5, out.past_key_values, gather_idx)

        batch_codes = dec_tokens.view(bsz, num_beams, code_len).cpu().numpy()
        batch_scores = beam_scores.view(bsz, num_beams).cpu().numpy()
        batch_tgts = targets.numpy()

        for i in range(bsz):
            items_u: List[int] = []
            paths_u: List[Tuple[int, ...]] = []
            scores_u: List[float] = []
            for k in range(num_beams):
                tup = tuple(int(x) for x in batch_codes[i, k])
                it_id = code_to_item.get(tup, 0)
                if it_id > 0:
                    items_u.append(it_id)
                    paths_u.append(tup)
                    scores_u.append(float(batch_scores[i, k]))

            raw_slates.append(items_u[:10])
            all_targets.append(int(batch_tgts[i]))
            if not use_field or not items_u:
                field_slates.append(items_u[:10])
                continue

            s_arr = np.asarray(scores_u, dtype=np.float64)
            if CONFIG["normalize_s"] and s_arr.size > 1 and float(s_arr.std()) > 1e-8:
                s_arr = (s_arr - float(s_arr.mean())) / float(s_arr.std())
            rho_arr = np.array([float(pop.z[it]) - tau for it in items_u], dtype=np.float64)
            topo = build_tree_topology(paths_u, sem_levels=CONFIG["sem_levels"], edge_weights=CONFIG["edge_weights"])

            feat = _extract_user_features(raw_hists[i], s_arr, items_u, pop)
            g_t = ctrl(torch.from_numpy(feat).float().to(device).unsqueeze(0)).squeeze(0)
            phi = TreeFieldFunction.apply(
                torch.from_numpy(s_arr).float().to(device),
                torch.from_numpy(rho_arr).float().to(device),
                g_t,
                topo,
            )
            order = torch.argsort(phi, descending=True).tolist()
            field_slates.append([items_u[j] for j in order[:10]])
            all_gammas.append(float(g_t.item()))

        run_m = compute_slate_metrics(field_slates, all_targets, pop, K=10)
        validate_metrics(run_m, step_label=f"{desc} batch {b_idx + 1}/{len(loader)}")
        pbar.set_postfix(
            HR10=f"{run_m['HR10']:.4f}",
            N10=f"{run_m['NDCG10']:.4f}",
            SNIPS=f"{run_m['HR10_snips']:.4f}",
            Cov=f"{run_m['coverage']:.3f}",
        )

    raw_m = compute_slate_metrics(raw_slates, all_targets, pop, K=10)
    field_m = compute_slate_metrics(field_slates, all_targets, pop, K=10)
    validate_metrics(raw_m, step_label=f"{desc} RAW FINAL")
    validate_metrics(field_m, step_label=f"{desc} FIELD FINAL")
    return raw_m, field_m, np.asarray(all_gammas, dtype=np.float64)


def train_one_dataset(dataset_name: str, device: torch.device, use_amp: bool) -> None:
    torch.manual_seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    rng = np.random.default_rng(CONFIG["seed"])

    dcfg = CONFIG["dataset_configs"][dataset_name]
    data_dir = os.path.join(ROOT_DIR, "dataset", dataset_name)
    code_json_path = _resolve_code_json(dataset_name)
    emb_npy_path = _resolve_emb_npy(dataset_name, data_dir)
    best_ckpt_path = os.path.join(CONFIG["ckpt_save_dir"], f"best_e2e_poisson_{dataset_name}.pt")
    output_csv = os.path.join(CONFIG["out_root"], dataset_name, f"e2e_poisson_{dataset_name}_results.csv")

    total_epochs = int(dcfg["epochs"])
    field_warmup_epochs = int(dcfg["field_warmup_epochs"])
    green_anneal_epoch = int(dcfg["green_anneal_epoch"])
    train_bsz = int(dcfg["train_batch_size"])
    eval_bsz = int(dcfg["eval_batch_size"])
    base_lr = float(dcfg["lr"])
    wd = float(dcfg["weight_decay"])
    warmup_steps = int(dcfg["warmup_steps"])
    early_stop = int(dcfg["early_stop"])
    field_lr = float(dcfg.get("field_lr", CONFIG["field_lr"]))
    alpha_field = float(dcfg.get("alpha_field", CONFIG["alpha_field"]))
    ips_power = float(dcfg.get("ips_power", CONFIG["ips_power"]))
    min_field_epochs = int(dcfg.get("min_field_epochs", CONFIG["min_field_epochs"]))

    code_len = int(CONFIG["code_length"])
    vocab_size = int(CONFIG["code_num"])
    d_model = int(CONFIG["d_model"])
    sem_levels = int(CONFIG["sem_levels"])
    emb_init_std = 0.02

    print(
        f"\n########################################################################\n"
        f"# [Frozen-Codebook E2E v3] dataset={dataset_name} | epochs={total_epochs} "
        f"(warmup={field_warmup_epochs}, green_anneal={green_anneal_epoch})\n"
        f"# bsz={train_bsz}, lr={base_lr}, wd={wd}, fp32={not use_amp}, emb_std={emb_init_std:.4f}\n"
        f"# code_json={code_json_path} | emb_npy={emb_npy_path}\n"
        f"########################################################################"
    )
    bench = build_benchmark(data_dir=data_dir, name=dataset_name)
    pop = PopStats(bench.train, item_size=bench.n_items)
    tau = pop.tau(CONFIG["tau_quantile"])
    phat_max = max(int(pop.count.max()), 1)

    with open(code_json_path, "r", encoding="utf-8") as f:
        codes_raw: List[List[int]] = json.load(f)
    codes_np = np.asarray(codes_raw, dtype=np.int64)
    item_code = torch.tensor(codes_raw, dtype=torch.long, device=device)
    allowed_tables, code_to_item, l1_pool, l2_pool, valid_items = _build_trie_and_pools(
        codes_raw, code_len, vocab_size
    )

    green_targets_dev: Optional[List[torch.Tensor]] = None
    svd_inits: Optional[List[np.ndarray]] = None
    if emb_npy_path is not None and (CONFIG["use_semantic_init"] or CONFIG["use_green_soft_label"]):
        item_emb_raw = np.load(emb_npy_path)
        centroids_list, active_masks = _compute_codebook_centroids(
            item_emb_raw, codes_np, sem_levels=sem_levels, vocab_size=vocab_size
        )
        if CONFIG["use_semantic_init"]:
            svd_inits = [
                _compute_svd_init(
                    centroids_list[lv], active_masks[lv], d_model=d_model,
                    target_std=emb_init_std, seed=CONFIG["seed"] + lv,
                )
                for lv in range(sem_levels)
            ]
            print(f"[{dataset_name} Semantic Init] SVD 初始化完成 (target_std={emb_init_std:.4f})")
        if CONFIG["use_green_soft_label"]:
            green_mats = _build_codebook_green_targets(
                centroids_list, active_masks, code_len=code_len, vocab_size=vocab_size,
                knn_k=int(CONFIG["codebook_knn_k"]), sim_temp=float(CONFIG["codebook_sim_temp"]),
                kappa=float(CONFIG["codebook_kappa"]),
            )
            green_targets_dev = [torch.from_numpy(m).to(device) for m in green_mats]
            diag_means = [float(np.diag(green_mats[lv])[active_masks[lv]].mean()) for lv in range(sem_levels)]
            print(
                f"[{dataset_name} Green Soft Label] kappa={CONFIG['codebook_kappa']} | "
                f"各层自身质量={[round(x, 4) for x in diag_means]} (Ep {green_anneal_epoch} 后退火回硬 CE)"
            )

    t5_cfg = T5Config(
        vocab_size=1,
        d_model=d_model,
        d_ff=CONFIG["d_ff"],
        num_layers=CONFIG["encoder_layers"],
        num_decoder_layers=CONFIG["decoder_layers"],
        num_heads=CONFIG["num_heads"],
        d_kv=CONFIG["d_kv"],
        dropout_rate=CONFIG["dropout_rate"],
        activation_function="relu",
        feed_forward_proj="relu",
        n_positions=CONFIG["max_length"],
        pad_token_id=0,
        decoder_start_token_id=0,
        use_cache=True,
    )
    t5 = T5ForConditionalGeneration(config=t5_cfg).to(device)

    def _init_diger_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    t5.apply(_init_diger_weights)
    token_embeddings = nn.ModuleList([nn.Embedding(vocab_size, d_model) for _ in range(code_len)]).to(device)
    for lv, emb in enumerate(token_embeddings):
        if svd_inits is not None and lv < len(svd_inits):
            emb.weight.data.copy_(torch.from_numpy(svd_inits[lv]).to(device))
        else:
            nn.init.normal_(emb.weight, mean=0.0, std=emb_init_std)

    gamma_min_ds = float(dcfg.get("gamma_min", CONFIG["gamma_min"]))
    gamma_max_ds = float(dcfg.get("gamma_max", CONFIG["gamma_max"]))
    init_gamma_ds = float(dcfg.get("init_gamma", CONFIG["init_gamma"]))
    gamma_reg_ds = float(dcfg.get("gamma_reg", CONFIG["gamma_reg"]))
    val_ndcg_w = float(dcfg.get("val_ndcg_weight", 1.0))
    val_snips_w_ds = float(dcfg.get("val_snips_weight", CONFIG["val_snips_weight"]))
    min_warmup_save_ep = int(dcfg.get("min_warmup_save_epoch", 1))

    ctrl = BoundedNormGammaController(
        in_dim=8,
        hidden_dim=32,
        gamma_min=gamma_min_ds,
        gamma_max=gamma_max_ds,
        init_gamma=init_gamma_ds,
    ).to(device)

    model_params = list(t5.parameters()) + list(token_embeddings.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": model_params, "lr": base_lr},
            {"params": ctrl.parameters(), "lr": CONFIG["lr_ctrl"]},
        ],
        weight_decay=wd,
    )

    valid_samples = bench.valid[: CONFIG["valid_max_users"]] if CONFIG["valid_max_users"] else bench.valid
    test_samples = bench.test[: CONFIG["test_max_users"]] if CONFIG["test_max_users"] else bench.test

    best_score = -float("inf")
    best_epoch = -1
    no_improve = 0
    field_epochs_done = 0
    log_g0 = math.log(init_gamma_ds)
    temp = float(CONFIG["temperature"])
    k_cands = int(CONFIG["k_train_cands"])
    val_snips_w = val_snips_w_ds
    warmup_step = 0
    field_step = 0

    n_train_total = len(bench.train)
    steps_warmup_phase = max(1, field_warmup_epochs * math.ceil(n_train_total / train_bsz))
    n_field_samples = min(n_train_total, int(CONFIG["field_max_samples"])) if CONFIG["field_max_samples"] else n_train_total
    steps_field_phase = max(1, max(1, total_epochs - field_warmup_epochs) * math.ceil(
        n_field_samples / int(CONFIG["field_batch_size"])
    ))

    for epoch in range(1, total_epochs + 1):
        in_field_stage = epoch > field_warmup_epochs
        use_green_now = (green_targets_dev is not None) and (epoch <= green_anneal_epoch)

        if epoch == field_warmup_epochs + 1:
            if os.path.isfile(best_ckpt_path):
                warm_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
                t5.load_state_dict(warm_ckpt["t5_state"])
                token_embeddings.load_state_dict(warm_ckpt["token_emb_state"])
                print(f"\n[{dataset_name}] >>> 从最优底座 (Ep {warm_ckpt['epoch']}) 正式进入 Field-E2E 端到端树场联合训练 <<<")
            else:
                print(f"\n[{dataset_name}] >>> 正式进入 Field-E2E 端到端树场联合训练阶段 <<<")
            best_score = -float("inf")
            no_improve = 0

        if in_field_stage and CONFIG["field_max_samples"] and len(bench.train) > CONFIG["field_max_samples"]:
            idx = rng.choice(len(bench.train), size=CONFIG["field_max_samples"], replace=False)
            ep_samples = [bench.train[int(i)] for i in idx]
        else:
            ep_samples = list(bench.train)

        bsz_ep = int(CONFIG["field_batch_size"] if in_field_stage else train_bsz)
        tr_ds = _SampleDataset(ep_samples, max_his_len=CONFIG["max_his_len"])
        tr_loader = DataLoader(tr_ds, batch_size=bsz_ep, shuffle=True, collate_fn=_right_pad_collate)

        t5.train()
        token_embeddings.train()
        ctrl.train()

        ce_sum, fld_sum = 0.0, 0.0
        g_recent: List[float] = []
        stage_tag = "Field-E2E" if in_field_stage else ("GreenCE" if use_green_now else "HardCE")
        pbar = tqdm(tr_loader, total=len(tr_loader), desc=f"[{dataset_name}] {stage_tag} Ep {epoch}/{total_epochs}", ncols=115)

        for b_idx, (hist_ids, targets, raw_hists) in enumerate(pbar):
            if not in_field_stage:
                warmup_step += 1
                if warmup_step <= warmup_steps:
                    lr_scale = float(warmup_step) / float(max(1, warmup_steps))
                else:
                    progress = min(1.0, float(warmup_step - warmup_steps) / float(max(1, steps_warmup_phase - warmup_steps)))
                    lr_scale = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))
                optimizer.param_groups[0]["lr"] = base_lr * lr_scale
                optimizer.param_groups[1]["lr"] = CONFIG["lr_ctrl"]
            else:
                field_step += 1
                progress = min(1.0, float(field_step) / float(steps_field_phase))
                lr_scale = 0.5 * (1.0 + math.cos(math.pi * progress))
                optimizer.param_groups[0]["lr"] = field_lr * lr_scale
                optimizer.param_groups[1]["lr"] = float(CONFIG["lr_ctrl"]) * max(0.1, lr_scale)

            bsz = hist_ids.size(0)
            hist_ids = hist_ids.to(device)
            targets_dev = targets.to(device)
            tgt_codes = item_code[targets_dev]

            optimizer.zero_grad(set_to_none=True)
            inputs_embeds, enc_mask = _encode_inputs(t5, token_embeddings, item_code, hist_ids, code_len, d_model)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                enc_out = t5.get_encoder()(inputs_embeds=inputs_embeds, attention_mask=enc_mask, return_dict=True)
                dec_in = torch.empty(bsz, code_len, d_model, device=device)
                dec_in[:, 0] = t5.shared.weight[0]
                for lv in range(1, code_len):
                    dec_in[:, lv] = token_embeddings[lv - 1](tgt_codes[:, lv - 1])
                out_pos = t5(
                    encoder_outputs=enc_out,
                    attention_mask=enc_mask,
                    decoder_inputs_embeds=dec_in,
                    use_cache=False,
                    output_hidden_states=True,
                )

            dec_h_pos = out_pos.decoder_hidden_states[-1].float()
            ce_per_lv = []
            for lv in range(code_len):
                logits_lv = torch.matmul(dec_h_pos[:, lv], token_embeddings[lv].weight.float().t())
                if use_green_now:
                    soft_y = green_targets_dev[lv][tgt_codes[:, lv]]
                    ce_lv = -(soft_y * F.log_softmax(logits_lv, dim=-1)).sum(dim=-1).mean()
                else:
                    ce_lv = F.cross_entropy(logits_lv, tgt_codes[:, lv])
                ce_per_lv.append(ce_lv)
            loss_ce = torch.stack(ce_per_lv).mean()

            if in_field_stage:
                batch_cands = [
                    _sample_train_candidates(int(targets[i]), codes_np, l1_pool, l2_pool, valid_items, k_cands, rng)
                    for i in range(bsz)
                ]
                cand_codes_t = item_code[torch.tensor(batch_cands, dtype=torch.long, device=device)]
                s_raw = _score_candidates_diff(
                    t5, token_embeddings, enc_out.last_hidden_state, enc_mask, cand_codes_t, code_len, d_model, use_amp
                )
                s_norm = (s_raw - s_raw.mean(dim=1, keepdim=True)) / (s_raw.std(dim=1, keepdim=True) + 1e-6)
                s_norm_np = s_norm.detach().cpu().numpy()
                feats = np.stack(
                    [_extract_user_features(raw_hists[i], s_norm_np[i], batch_cands[i], pop) for i in range(bsz)],
                    axis=0,
                )
                g_pred = ctrl(torch.from_numpy(feats).float().to(device))

                fld_losses = []
                w_sum = 0.0
                for i in range(bsz):
                    items_u = batch_cands[i]
                    paths_u = [tuple(int(x) for x in codes_np[it, :code_len]) for it in items_u]
                    topo_u = build_tree_topology(paths_u, sem_levels=sem_levels, edge_weights=CONFIG["edge_weights"])
                    rho_u = torch.tensor([float(pop.z[it]) - tau for it in items_u], dtype=torch.float32, device=device)
                    phi_u = TreeFieldFunction.apply(s_norm[i], rho_u, g_pred[i], topo_u)
                    phi_norm = (phi_u - phi_u.mean()) / (phi_u.std() + 1e-6)
                    l_u = F.cross_entropy(phi_norm.unsqueeze(0) / temp, torch.zeros(1, dtype=torch.long, device=device))
                    reg_u = gamma_reg_ds * (torch.log(g_pred[i]) - log_g0).pow(2)

                    phat = float(np.clip(pop.count[int(targets[i])] / phat_max, 0.01, 1.0))
                    w_ips = (1.0 / phat) ** ips_power
                    fld_losses.append(w_ips * l_u + reg_u)
                    w_sum += w_ips
                    g_recent.append(float(g_pred[i].item()))

                loss_fld = torch.stack(fld_losses).sum() / max(w_sum, 1e-9)
                loss = loss_ce + alpha_field * loss_fld
                fld_sum += float(loss_fld.item())
            else:
                loss = loss_ce

            if not torch.isfinite(loss):
                raise RuntimeError(f"[{dataset_name}] Epoch {epoch} 出现非有限损失: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_params + list(ctrl.parameters()), max_norm=1.0)
            optimizer.step()

            ce_sum += float(loss_ce.item())
            pbar.set_postfix(
                ce=f"{ce_sum / (b_idx + 1):.3f}",
                fld=f"{fld_sum / (b_idx + 1):.3f}" if in_field_stage else "off",
                g=f"{np.mean(g_recent[-bsz:]):.2f}" if g_recent else "-",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            )

        need_eval = in_field_stage or (epoch % int(CONFIG["eval_every_warmup"]) == 0) or (epoch == field_warmup_epochs)
        if not need_eval:
            continue

        raw_v, field_v, g_v = _evaluate_model(
            t5, token_embeddings, ctrl, item_code, allowed_tables, code_to_item,
            valid_samples, pop, tau, eval_bsz, device, use_amp, use_field=in_field_stage,
            desc=f"[{dataset_name}] Valid Ep {epoch}/{total_epochs}",
        )
        val_score = float(field_v["HR10"] + val_ndcg_w * field_v["NDCG10"] + val_snips_w * field_v["HR10_snips"])

        if in_field_stage:
            field_epochs_done += 1

        can_save = in_field_stage or (epoch >= min_warmup_save_ep)
        if can_save and val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            no_improve = 0
            _atomic_save_best(
                {
                    "dataset": dataset_name,
                    "epoch": epoch,
                    "in_field_stage": in_field_stage,
                    "val_score": best_score,
                    "val_raw": raw_v,
                    "val_field": field_v,
                    "t5_state": {k: v.detach().cpu() for k, v in t5.state_dict().items()},
                    "token_emb_state": {k: v.detach().cpu() for k, v in token_embeddings.state_dict().items()},
                    "ctrl_state": {k: v.detach().cpu() for k, v in ctrl.state_dict().items()},
                    "config": CONFIG,
                },
                best_ckpt_path,
            )
            g_str = f", g_med={np.median(g_v):.2f}" if g_v.size > 0 else ""
            print(
                f"[Best Saved] {dataset_name} Ep {epoch} ({stage_tag}) | score={val_score:.5f} | "
                f"HR10={field_v['HR10']:.4f} N10={field_v['NDCG10']:.4f} SNIPS={field_v['HR10_snips']:.4f}{g_str}"
            )
        elif in_field_stage:
            no_improve += 1
            print(
                f"[Valid] {dataset_name} Ep {epoch} | score={val_score:.5f} "
                f"(best={best_score:.5f} @ {best_epoch}, patience={no_improve}/{early_stop})"
            )
            if field_epochs_done >= min_field_epochs and no_improve >= early_stop:
                print(f"[Early Stop] {dataset_name} 连续 {early_stop} 轮无提升，停止训练。")
                break

    print(f"\n[Auto-Test] 加载 {dataset_name} 唯一最优模型 (Epoch {best_epoch}) 执行全量测试集评测...")
    best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    t5.load_state_dict(best_ckpt["t5_state"])
    token_embeddings.load_state_dict(best_ckpt["token_emb_state"])
    ctrl.load_state_dict(best_ckpt["ctrl_state"])

    raw_t, field_t, g_t = _evaluate_model(
        t5, token_embeddings, ctrl, item_code, allowed_tables, code_to_item,
        test_samples, pop, tau, eval_bsz, device, use_amp, use_field=True,
        desc=f"[{dataset_name}] Auto-Test Full (Best Ep {best_epoch})",
    )

    rows = [
        {"dataset": dataset_name, "method": "PoissonDecon_E2E_RawBeam", "best_epoch": best_epoch, **raw_t},
        {"dataset": dataset_name, "method": "PoissonDecon_E2E_Adaptive", "best_epoch": best_epoch, **field_t},
    ]
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    q = np.quantile(g_t, [0.05, 0.25, 0.5, 0.75, 0.95])
    print(f"\n================ [{dataset_name}] 端到端全链路测试结果 ================")
    for r in rows:
        print(
            f"{str(r['method']):<28} | HR10={r['HR10']:.4f} N10={r['NDCG10']:.4f} "
            f"SNIPS={r['HR10_snips']:.4f} Cov={r['coverage']:.4f} Gini={r['gini']:.4f}"
        )
    print(f"[{dataset_name} gamma_psi(h) Quantiles] q05={q[0]:.2f}, q25={q[1]:.2f}, q50={q[2]:.2f}, q75={q[3]:.2f}, q95={q[4]:.2f}")
    print(f"结果已保存: {output_csv}")

    del t5, token_embeddings, ctrl, optimizer, item_code, green_targets_dev
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    device = torch.device(CONFIG["device"] if torch.cuda.is_available() else "cpu")
    use_amp = bool(CONFIG["use_bf16"]) and device.type == "cuda"
    for dataset_name in CONFIG["datasets"]:
        train_one_dataset(dataset_name, device, use_amp)
    print("\n[All Done] 所选数据集端到端从零训练与全量测试全部完成。")


if __name__ == "__main__":
    main()