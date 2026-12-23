from __future__ import annotations

import csv
import gc
import glob
import json
import math
import os
import re
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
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
from gr.diger_adapter import DigerCandidateCache
from gr.measure import compute_slate_metrics, validate_metrics
from gr.poisson import solve_field
from gr.popularity import PopStats

try:
    from gr.tree_field_layer import AdaptiveGammaController, TreeFieldFunction, build_tree_topology
except ImportError:
    from tree_field_layer import AdaptiveGammaController, TreeFieldFunction, build_tree_topology

DUMP_CONFIG = {
    "datasets": ["beauty", "instruments", "yelp"],
    "splits": ["valid", "test"],
    "valid_max_users": 5000,
    "test_max_users": None,
    "skip_existing": True,
    "diger_ckpt_dir": os.path.join(ROOT_DIR, "assets", "diger_ckpt"),
    "ckpt_map": {
        "beauty": "80",
        "instruments": "95",
        "yelp": "194",
    },
    "num_beams": 200,
    "eval_batch_size": 64,
    "max_his_len": 50,
    "use_trie_mask": True,
    "use_bf16": True,
    "device": "cuda",
    "d_kv": 64,
    "max_length": 210,
}


def _unwrap_state_dict(raw_ckpt: dict) -> dict:
    if isinstance(raw_ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in raw_ckpt and isinstance(raw_ckpt[key], dict):
                return raw_ckpt[key]
    return raw_ckpt


def _infer_arch_from_state(state: dict) -> Dict[str, int]:
    lv_ids = sorted(
        int(m.group(1))
        for k in state
        if (m := re.fullmatch(r"token_embeddings\.(\d+)\.weight", k))
    )
    if not lv_ids:
        raise KeyError("权重中未找到 token_embeddings.{lv}.weight，请检查是否为 DIGER checkpoint")
    code_length = len(lv_ids)
    code_num, d_model = state[f"token_embeddings.{lv_ids[0]}.weight"].shape

    enc_ids = [
        int(m.group(1))
        for k in state
        if (m := re.match(r"model\.encoder\.block\.(\d+)\.", k))
    ]
    dec_ids = [
        int(m.group(1))
        for k in state
        if (m := re.match(r"model\.decoder\.block\.(\d+)\.", k))
    ]
    encoder_layers = (max(enc_ids) + 1) if enc_ids else 6
    decoder_layers = (max(dec_ids) + 1) if dec_ids else 6

    wi_key = "model.encoder.block.0.layer.1.DenseReluDense.wi.weight"
    d_ff = int(state[wi_key].shape[0]) if wi_key in state else 512

    q_key = "model.encoder.block.0.layer.0.SelfAttention.q.weight"
    d_kv = int(DUMP_CONFIG["d_kv"])
    if q_key in state:
        inner_dim = int(state[q_key].shape[0])
        num_heads = inner_dim // d_kv if inner_dim % d_kv == 0 else 4
    else:
        num_heads = 4

    return {
        "code_length": int(code_length),
        "code_num": int(code_num),
        "d_model": int(d_model),
        "d_ff": int(d_ff),
        "encoder_layers": int(encoder_layers),
        "decoder_layers": int(decoder_layers),
        "num_heads": int(num_heads),
        "d_kv": d_kv,
    }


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


class _DigerEvalDataset(Dataset):

    def __init__(self, data_dir: str, dataset: str, split: str, max_his_len: int, max_users: Optional[int]) -> None:
        prefix = dataset.lower()
        map_path = os.path.join(data_dir, f"{prefix}.emb_map.json")
        jsonl_path = os.path.join(data_dir, f"{prefix}.{split}.jsonl")
        if not os.path.isfile(map_path):
            raise FileNotFoundError(f"未找到映射文件: {map_path}")
        if not os.path.isfile(jsonl_path):
            raise FileNotFoundError(f"未找到数据划分: {jsonl_path}")

        with open(map_path, "r", encoding="utf-8") as f:
            item2id: Dict[str, int] = json.load(f)

        self.samples: List[Tuple[List[int], int]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                hist = [int(item2id[tok]) for tok in row["inter_history"]]
                if len(hist) > max_his_len:
                    hist = hist[-max_his_len:]
                tgt = int(item2id[row["target_id"]])
                self.samples.append((hist, tgt))
                if max_users is not None and len(self.samples) >= max_users:
                    break

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[List[int], int]:
        return self.samples[idx]


def _right_pad_collate(batch: List[Tuple[List[int], int]]) -> Tuple[torch.Tensor, torch.Tensor]:
    hists, tgts = zip(*batch)
    tensors = [torch.tensor(h, dtype=torch.long) for h in hists]
    padded = pad_sequence(tensors, batch_first=True, padding_value=0)
    return padded, torch.tensor(tgts, dtype=torch.long)


def _build_trie_tables(
    codes_raw: List[List[int]],
    code_length: int,
    vocab_size: int,
) -> Tuple[List[Dict[Tuple[int, ...], np.ndarray]], Dict[Tuple[int, ...], int]]:
    allowed: List[Dict[Tuple[int, ...], set[int]]] = [{} for _ in range(code_length)]
    code_to_item: Dict[Tuple[int, ...], int] = {}

    for item_id, row in enumerate(codes_raw):
        if item_id == 0:
            continue
        if any(int(c) < 0 or int(c) >= vocab_size for c in row[:code_length]):
            continue
        tup = tuple(int(c) for c in row[:code_length])
        code_to_item[tup] = item_id
        for lv in range(code_length):
            allowed[lv].setdefault(tup[:lv], set()).add(tup[lv])

    allowed_arrays = [
        {prefix: np.array(sorted(toks), dtype=np.int64) for prefix, toks in level_map.items()}
        for level_map in allowed
    ]
    return allowed_arrays, code_to_item


@torch.inference_mode()
def _dump_one_split(
    dataset_name: str,
    split: str,
    t5: T5ForConditionalGeneration,
    token_emb_weights: List[torch.Tensor],
    start_emb_vec: torch.Tensor,
    item_code: torch.Tensor,
    allowed_tables: List[Dict[Tuple[int, ...], np.ndarray]],
    code_to_item: Dict[Tuple[int, ...], int],
    arch: Dict[str, int],
    output_npz: str,
    device: torch.device,
    use_amp: bool,
) -> None:
    if DUMP_CONFIG["skip_existing"] and os.path.isfile(output_npz):
        print(f"[Skip] 已存在缓存，跳过: {output_npz}")
        return

    data_dir = os.path.join(ROOT_DIR, "dataset", dataset_name)
    max_users = DUMP_CONFIG["valid_max_users"] if split == "valid" else DUMP_CONFIG["test_max_users"]
    ds = _DigerEvalDataset(
        data_dir=data_dir,
        dataset=dataset_name,
        split=split,
        max_his_len=int(DUMP_CONFIG["max_his_len"]),
        max_users=max_users,
    )
    loader = DataLoader(
        ds,
        batch_size=int(DUMP_CONFIG["eval_batch_size"]),
        shuffle=False,
        collate_fn=_right_pad_collate,
    )

    n_users = len(ds)
    num_beams = int(DUMP_CONFIG["num_beams"])
    code_len = arch["code_length"]
    vocab_size = arch["code_num"]
    d_model = arch["d_model"]

    all_cand_ids = np.zeros((n_users, num_beams), dtype=np.int64)
    all_cand_codes = np.zeros((n_users, num_beams, code_len), dtype=np.int64)
    all_step_logp = np.zeros((n_users, num_beams, code_len), dtype=np.float32)
    all_total_logp = np.zeros((n_users, num_beams), dtype=np.float32)
    all_targets = np.zeros((n_users,), dtype=np.int64)

    mask_lv0 = torch.full((vocab_size,), -1e9, dtype=torch.float32, device=device)
    mask_lv0[torch.from_numpy(allowed_tables[0][()]).to(device)] = 0.0

    hit10_sum = 0.0
    ndcg10_sum = 0.0
    valid_cands_sum = 0
    total_cands_sum = 0
    cursor = 0

    pbar = tqdm(loader, total=len(loader), desc=f"Dump {dataset_name}/{split} Top-{num_beams}", ncols=115)
    for hist_ids, targets in pbar:
        bsz = hist_ids.size(0)
        hist_ids = hist_ids.to(device)
        flat_codes = item_code[hist_ids].reshape(bsz, -1)
        enc_mask = flat_codes.ne(-1)

        safe_codes = flat_codes.clamp_min(0)
        inputs_embeds = torch.zeros(bsz, flat_codes.size(1), d_model, device=device)
        for lv in range(code_len):
            inputs_embeds[:, lv::code_len] = F.embedding(safe_codes[:, lv::code_len], token_emb_weights[lv])
        inputs_embeds = torch.where(enc_mask.unsqueeze(-1), inputs_embeds, start_emb_vec.view(1, 1, -1))

        start_embeds = start_emb_vec.view(1, 1, -1).expand(bsz, 1, -1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            enc_out = t5.get_encoder()(
                inputs_embeds=inputs_embeds,
                attention_mask=enc_mask.long(),
                return_dict=True,
            )
            out0 = t5(
                encoder_outputs=enc_out,
                attention_mask=enc_mask.long(),
                decoder_inputs_embeds=start_embeds,
                use_cache=True,
                output_hidden_states=True,
            )

        dec_h0 = out0.decoder_hidden_states[-1][:, 0].float()
        log_probs0 = F.log_softmax(torch.matmul(dec_h0, token_emb_weights[0].t()), dim=-1)
        if DUMP_CONFIG["use_trie_mask"]:
            log_probs0 = log_probs0 + mask_lv0.unsqueeze(0)

        top_scores0, top_tok0 = torch.topk(log_probs0, k=num_beams, dim=1, largest=True, sorted=True)
        dec_tokens = top_tok0.reshape(-1, 1)
        step_logps = top_scores0.reshape(-1, 1)
        beam_scores = top_scores0.reshape(-1)

        expand_idx = torch.arange(bsz, device=device).repeat_interleave(num_beams)
        past_kv = _reorder_past_kv(t5, out0.past_key_values, expand_idx)
        enc_mask_exp = enc_mask.long().index_select(0, expand_idx)
        enc_hidden_exp = BaseModelOutput(last_hidden_state=enc_out.last_hidden_state.index_select(0, expand_idx))
        beam_offset = expand_idx * num_beams

        for step in range(1, code_len):
            step_embed = F.embedding(dec_tokens[:, -1], token_emb_weights[step - 1]).unsqueeze(1)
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
            log_probs = F.log_softmax(torch.matmul(dec_h, token_emb_weights[step].t()), dim=-1)

            if DUMP_CONFIG["use_trie_mask"]:
                prefixes_cpu = dec_tokens.cpu().numpy()
                alive_cpu = (beam_scores > -1e8).cpu().numpy()
                trie_mask_np = np.full((bsz * num_beams, vocab_size), -1e9, dtype=np.float32)
                lvl_map = allowed_tables[step]
                for row_idx in np.flatnonzero(alive_cpu):
                    valid_toks = lvl_map.get(tuple(prefixes_cpu[row_idx].tolist()))
                    if valid_toks is not None:
                        trie_mask_np[row_idx, valid_toks] = 0.0
                log_probs = log_probs + torch.from_numpy(trie_mask_np).to(device, non_blocking=True)

            cand_scores = (log_probs + beam_scores.unsqueeze(1)).view(bsz, num_beams * vocab_size)
            top_scores, top_indices = torch.topk(cand_scores, k=num_beams, dim=1, largest=True, sorted=True)

            parent_beam = torch.div(top_indices, vocab_size, rounding_mode="floor").reshape(-1)
            next_tok = (top_indices % vocab_size).reshape(-1)
            gather_idx = parent_beam + beam_offset

            chosen_step_lp = log_probs[gather_idx, next_tok].unsqueeze(1)
            dec_tokens = torch.cat([dec_tokens[gather_idx], next_tok.unsqueeze(1)], dim=1)
            step_logps = torch.cat([step_logps[gather_idx], chosen_step_lp], dim=1)
            beam_scores = top_scores.reshape(-1)

            if step < code_len - 1:
                past_kv = _reorder_past_kv(t5, out.past_key_values, gather_idx)

        batch_codes = dec_tokens.view(bsz, num_beams, code_len).cpu().numpy()
        batch_step_lp = step_logps.view(bsz, num_beams, code_len).cpu().numpy()
        batch_tot_lp = batch_step_lp.sum(axis=-1)
        batch_tgts = targets.numpy()
        batch_ids = np.zeros((bsz, num_beams), dtype=np.int64)

        for i in range(bsz):
            tgt_i = int(batch_tgts[i])
            for k in range(num_beams):
                batch_ids[i, k] = code_to_item.get(tuple(int(x) for x in batch_codes[i, k]), 0)
            valid_cands_sum += int((batch_ids[i] > 0).sum())
            total_cands_sum += num_beams

            top10 = batch_ids[i, :10].tolist()
            if tgt_i in top10:
                rank = top10.index(tgt_i)
                hit10_sum += 1.0
                ndcg10_sum += 1.0 / math.log2(rank + 2)

        if not np.isfinite(batch_tot_lp).all():
            raise RuntimeError(f"[{dataset_name}/{split}] 检测到 NaN/Inf 对数概率")

        end = cursor + bsz
        all_cand_ids[cursor:end] = batch_ids
        all_cand_codes[cursor:end] = batch_codes
        all_step_logp[cursor:end] = batch_step_lp
        all_total_logp[cursor:end] = batch_tot_lp
        all_targets[cursor:end] = batch_tgts
        cursor = end

        inv_rate = 1.0 - valid_cands_sum / max(total_cands_sum, 1)
        pbar.set_postfix(
            HR10=f"{hit10_sum / cursor:.4f}",
            N10=f"{ndcg10_sum / cursor:.4f}",
            inv=f"{inv_rate:.4f}",
        )

    final_hr10 = hit10_sum / max(n_users, 1)
    final_ndcg10 = ndcg10_sum / max(n_users, 1)
    final_inv = 1.0 - valid_cands_sum / max(total_cands_sum, 1)

    os.makedirs(os.path.dirname(output_npz), exist_ok=True)
    tmp_npz = output_npz[:-4] + ".tmp.npz"
    np.savez_compressed(
        tmp_npz,
        cand_item_ids=all_cand_ids,
        cand_codes=all_cand_codes,
        cand_step_logp=all_step_logp,
        cand_total_logp=all_total_logp,
        target_item_ids=all_targets,
    )
    os.replace(tmp_npz, output_npz)
    print(
        f"[Done] {dataset_name}/{split} -> {output_npz} | users={n_users}, C={num_beams} | "
        f"Baseline HR@10={final_hr10:.4f}, NDCG@10={final_ndcg10:.4f}, invalid_ratio={final_inv:.4f}"
    )


def run_dump_caches() -> None:
    device = torch.device(DUMP_CONFIG["device"] if torch.cuda.is_available() else "cpu")
    use_amp = bool(DUMP_CONFIG["use_bf16"]) and device.type == "cuda"
    ckpt_dir = DUMP_CONFIG["diger_ckpt_dir"]

    for dataset_name in DUMP_CONFIG["datasets"]:
        ckpt_id = DUMP_CONFIG["ckpt_map"][dataset_name]
        ckpt_path = os.path.join(ckpt_dir, f"{ckpt_id}.pt")
        code_json_path = os.path.join(ckpt_dir, f"{ckpt_id}.code.json")
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"未找到权重: {ckpt_path}")
        if not os.path.isfile(code_json_path):
            raise FileNotFoundError(f"未找到码表: {code_json_path}")

        target_outputs = {
            sp: os.path.join(
                ckpt_dir,
                f"{dataset_name}_{'valid' if sp == 'valid' else 'cand'}_c{DUMP_CONFIG['num_beams']}.npz",
            )
            for sp in DUMP_CONFIG["splits"]
        }
        if DUMP_CONFIG["skip_existing"] and all(os.path.isfile(p) for p in target_outputs.values()):
            print(f"[Skip Dataset] {dataset_name} 所需缓存均已存在，跳过加载权重。")
            continue

        print(f"\n================ 加载 DIGER 权重: {dataset_name} ({ckpt_id}.pt) ================")
        with open(code_json_path, "r", encoding="utf-8") as f:
            codes_raw: List[List[int]] = json.load(f)

        raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = _unwrap_state_dict(raw_ckpt)
        arch = _infer_arch_from_state(state)
        print(f"[Arch] {dataset_name}: {arch}")

        t5_cfg = T5Config(
            vocab_size=1,
            d_model=arch["d_model"],
            d_ff=arch["d_ff"],
            num_layers=arch["encoder_layers"],
            num_decoder_layers=arch["decoder_layers"],
            num_heads=arch["num_heads"],
            d_kv=arch["d_kv"],
            dropout_rate=0.0,
            activation_function="relu",
            feed_forward_proj="relu",
            n_positions=int(DUMP_CONFIG["max_length"]),
            pad_token_id=0,
            decoder_start_token_id=0,
            use_cache=True,
        )
        t5 = T5ForConditionalGeneration(config=t5_cfg)
        t5_state = {k[len("model.") :]: v for k, v in state.items() if k.startswith("model.")}
        t5.load_state_dict(t5_state, strict=True)
        t5.to(device).eval()

        token_emb_weights = [
            state[f"token_embeddings.{lv}.weight"].to(device).float()
            for lv in range(arch["code_length"])
        ]
        start_emb_vec = t5.shared.weight[0].float()
        item_code = torch.tensor(codes_raw, dtype=torch.long, device=device)
        allowed_tables, code_to_item = _build_trie_tables(
            codes_raw, arch["code_length"], arch["code_num"]
        )

        for sp in DUMP_CONFIG["splits"]:
            _dump_one_split(
                dataset_name=dataset_name,
                split=sp,
                t5=t5,
                token_emb_weights=token_emb_weights,
                start_emb_vec=start_emb_vec,
                item_code=item_code,
                allowed_tables=allowed_tables,
                code_to_item=code_to_item,
                arch=arch,
                output_npz=target_outputs[sp],
                device=device,
                use_amp=use_amp,
            )

        del t5, token_emb_weights, item_code, raw_ckpt, state
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\n[All Done] 多数据集 DIGER 候选缓存导出完成。")


EVAL_CONFIG = {
    "datasets": ["beauty", "instruments", "yelp"],
    "run_ablation": True,
    "run_adaptive_gamma": True,
    "run_theory_verify": True,
    "diger_ckpt_dir": os.path.join(ROOT_DIR, "assets", "diger_ckpt"),
    "ckpt_save_dir": os.path.join(ROOT_DIR, "assets", "checkpoints"),
    "out_root": os.path.join(ROOT_DIR, "output"),
    "verify_min_hr10": 0.005,
    "sem_levels": 3,
    "edge_weights": None,
    "normalize_s": True,
    "tau_quantile": 0.5,
    "K": 10,
    "C": 200,
    "eval_batch_size": 512,
    "ablation_gammas": [0.2, 0.5, 0.7, 1.0, 2.0],
    "clip_levels": [0.01, 0.02, 0.05, 0.10],
    "n_boot": 2000,
    "seed": 42,
    "hidden_dim": 32,
    "gamma_min": 0.2,
    "init_gamma": 1.2,
    "epochs": 20,
    "train_batch_size": 64,
    "lr": 3e-3,
    "weight_decay": 1e-4,
    "temperature": 0.25,
    "ips_power": 0.25,
    "gamma_reg": 0.005,
    "early_stop": 6,
    "val_ratio": 0.2,
    "fixed_gammas_compare": [0.7, 1.0, 2.0],
    "th12_gammas": [0.2, 0.5, 1.0],
    "grid_gammas": [0.2, 0.5, 1.0, 2.0],
    "grid_Cs": [20, 50, 100, 200],
    "grid_max_users": 5000,
    "drift_gamma": 1.0,
}


def _norm_s(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    if EVAL_CONFIG["normalize_s"] and s.size > 1:
        sd = float(s.std())
        if sd > 1e-8:
            s = (s - float(s.mean())) / sd
    return s


def _write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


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


def _per_user_arrays(slates: List[List[int]], targets: List[int], K: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    n = len(targets)
    hr = np.zeros(n, dtype=np.float64)
    ndcg = np.zeros(n, dtype=np.float64)
    for idx, (recs, tgt) in enumerate(zip(slates, targets)):
        top_k = recs[:K]
        if tgt in top_k:
            rank = top_k.index(tgt)
            hr[idx] = 1.0
            ndcg[idx] = 1.0 / math.log2(rank + 2)
    return hr, ndcg


def _snips_at_clip(hr: np.ndarray, targets_arr: np.ndarray, pop: PopStats, c: float) -> float:
    phat = np.clip(pop.count[targets_arr] / max(int(pop.count.max()), 1), c, 1.0)
    w = 1.0 / phat
    return float((hr * w).sum() / max(float(w.sum()), 1e-9))


def _paired_boot_ci(
    a_hr: np.ndarray,
    b_hr: np.ndarray,
    a_ndcg: np.ndarray,
    b_ndcg: np.ndarray,
    targets_arr: np.ndarray,
    pop: PopStats,
    n_boot: int,
    seed: int,
) -> Dict[str, Tuple[float, float, float]]:
    rng = np.random.default_rng(seed)
    n = len(a_hr)
    chunk = 250

    d_hr = np.empty(n_boot, dtype=np.float64)
    d_ndcg = np.empty(n_boot, dtype=np.float64)
    d_s01 = np.empty(n_boot, dtype=np.float64)
    d_s05 = np.empty(n_boot, dtype=np.float64)

    w01 = 1.0 / np.clip(pop.count[targets_arr] / max(int(pop.count.max()), 1), 0.01, 1.0)
    w05 = 1.0 / np.clip(pop.count[targets_arr] / max(int(pop.count.max()), 1), 0.05, 1.0)
    diff_hr = b_hr - a_hr
    diff_ndcg = b_ndcg - a_ndcg
    diff_w01 = diff_hr * w01
    diff_w05 = diff_hr * w05

    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        idx = rng.integers(0, n, size=(end - start, n))
        d_hr[start:end] = diff_hr[idx].mean(axis=1)
        d_ndcg[start:end] = diff_ndcg[idx].mean(axis=1)
        d_s01[start:end] = diff_w01[idx].sum(axis=1) / np.maximum(w01[idx].sum(axis=1), 1e-9)
        d_s05[start:end] = diff_w05[idx].sum(axis=1) / np.maximum(w05[idx].sum(axis=1), 1e-9)

    def _sum(arr: np.ndarray, exact: float) -> Tuple[float, float, float]:
        lo, hi = np.quantile(arr, [0.025, 0.975])
        return float(exact), float(lo), float(hi)

    e01 = _snips_at_clip(b_hr, targets_arr, pop, 0.01) - _snips_at_clip(a_hr, targets_arr, pop, 0.01)
    e05 = _snips_at_clip(b_hr, targets_arr, pop, 0.05) - _snips_at_clip(a_hr, targets_arr, pop, 0.05)
    return {
        "HR10": _sum(d_hr, float(diff_hr.mean())),
        "NDCG10": _sum(d_ndcg, float(diff_ndcg.mean())),
        "SNIPS@0.01": _sum(d_s01, e01),
        "SNIPS@0.05": _sum(d_s05, e05),
    }


def _run_ablation_mode(
    dataset: str,
    cache: DigerCandidateCache,
    pop: PopStats,
    mode: str,
    gamma: float,
    tau: float,
) -> Tuple[List[List[int]], List[int], Dict[str, float]]:
    n_total = len(cache)
    bsz = int(EVAL_CONFIG["eval_batch_size"])
    n_batches = math.ceil(n_total / bsz)
    K, C = int(EVAL_CONFIG["K"]), int(EVAL_CONFIG["C"])

    all_slates: List[List[int]] = []
    all_targets: List[int] = []
    label = f"[{dataset}] Baseline" if mode == "baseline" else f"[{dataset}] {mode}(g={gamma:g})"

    pbar = tqdm(range(n_batches), desc=label, ncols=115)
    for b_idx in pbar:
        start = b_idx * bsz
        end = min(start + bsz, n_total)
        for u_idx in range(start, end):
            items, codes, scores, tgt_i = cache.get_user(u_idx, limit=C)
            if not items:
                all_slates.append([])
                all_targets.append(tgt_i)
                continue
            if mode == "baseline":
                slate = items[:K]
            elif mode == "pointwise":
                s_vals = _norm_s(scores)
                z_vals = np.array([float(pop.z[it]) for it in items], dtype=np.float64)
                x_vals = s_vals - (z_vals - tau) / (2.0 * gamma)
                order = np.argsort(-x_vals)
                slate = [items[int(i)] for i in order[:K]]
            else:
                s_leaf = {it: sc for it, sc in zip(items, scores)}
                paths = [tuple(int(x) for x in row) for row in codes]
                ranked, _, _ = solve_field(
                    items, s_leaf, paths, pop,
                    gamma=gamma, tau=tau,
                    sem_levels=EVAL_CONFIG["sem_levels"],
                    edge_weights=EVAL_CONFIG["edge_weights"],
                    use_charge=True,
                    normalize_s=EVAL_CONFIG["normalize_s"],
                )
                slate = ranked[:K]
            all_slates.append(slate)
            all_targets.append(tgt_i)

        running = compute_slate_metrics(all_slates, all_targets, pop, K=K)
        validate_metrics(running, step_label=f"{label} batch {b_idx + 1}/{n_batches}")
        pbar.set_postfix(
            HR10=f"{running['HR10']:.4f}",
            N10=f"{running['NDCG10']:.4f}",
            SNIPS=f"{running['HR10_snips']:.4f}",
            Cov=f"{running['coverage']:.3f}",
        )

    final_m = compute_slate_metrics(all_slates, all_targets, pop, K=K)
    validate_metrics(final_m, step_label=f"{label} FINAL")
    return all_slates, all_targets, final_m


def run_ablation(dataset: str, test_cache: DigerCandidateCache, pop: PopStats, tau: float, out_dir: str) -> None:
    metric_rows: List[Dict[str, object]] = []
    ci_rows: List[Dict[str, object]] = []

    base_slates, targets_list, base_m = _run_ablation_mode(dataset, test_cache, pop, "baseline", 0.0, tau)
    targets_arr = np.asarray(targets_list, dtype=np.int64)
    base_hr, base_ndcg = _per_user_arrays(base_slates, targets_list, K=EVAL_CONFIG["K"])

    def _rec(name: str, gamma: float, m: Dict[str, float], hr_arr: np.ndarray) -> None:
        row: Dict[str, object] = {
            "method": name,
            "gamma": gamma,
            "HR10": round(m["HR10"], 5),
            "NDCG10": round(m["NDCG10"], 5),
            "Coverage": round(m["coverage"], 5),
            "Gini": round(m["gini"], 5),
        }
        for c in EVAL_CONFIG["clip_levels"]:
            row[f"SNIPS@{c:.2f}"] = round(_snips_at_clip(hr_arr, targets_arr, pop, c), 5)
        metric_rows.append(row)

    _rec("DIGER_Baseline", 0.0, base_m, base_hr)

    for g in EVAL_CONFIG["ablation_gammas"]:
        pw_slates, _, pw_m = _run_ablation_mode(dataset, test_cache, pop, "pointwise", g, tau)
        pw_hr, pw_ndcg = _per_user_arrays(pw_slates, targets_list, K=EVAL_CONFIG["K"])
        _rec("Pointwise(G=I)", g, pw_m, pw_hr)

        pd_slates, _, pd_m = _run_ablation_mode(dataset, test_cache, pop, "poisson", g, tau)
        pd_hr, pd_ndcg = _per_user_arrays(pd_slates, targets_list, K=EVAL_CONFIG["K"])
        _rec("PoissonDecon(G_g)", g, pd_m, pd_hr)

        for ref_name, ref_hr, ref_ndcg in (
            ("vs_DIGER_Baseline", base_hr, base_ndcg),
            ("vs_Pointwise", pw_hr, pw_ndcg),
        ):
            ci_res = _paired_boot_ci(
                ref_hr, pd_hr, ref_ndcg, pd_ndcg, targets_arr, pop,
                n_boot=EVAL_CONFIG["n_boot"], seed=EVAL_CONFIG["seed"],
            )
            for met, (delta, lo, hi) in ci_res.items():
                sig = "YES*" if (lo > 0.0 or hi < 0.0) else "no"
                ci_rows.append({
                    "gamma": g,
                    "comparison": f"PoissonDecon_{ref_name}",
                    "metric": met,
                    "delta": round(delta, 5),
                    "ci95_lo": round(lo, 5),
                    "ci95_hi": round(hi, 5),
                    "significant": sig,
                })

    _write_csv(os.path.join(out_dir, "ablation_pointwise_vs_poisson.csv"), metric_rows)
    _write_csv(os.path.join(out_dir, "ablation_paired_ci.csv"), ci_rows)

    print(f"\n================ [{dataset}] 主消融汇总 ================")
    for r in metric_rows:
        print(
            f"{str(r['method']):<18} g={r['gamma']:<4} | "
            f"HR10={r['HR10']:.4f} N10={r['NDCG10']:.4f} Cov={r['Coverage']:.4f} Gini={r['Gini']:.4f} | "
            f"S@.01={r['SNIPS@0.01']:.4f} S@.05={r['SNIPS@0.05']:.4f} S@.10={r['SNIPS@0.10']:.4f}"
        )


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


@torch.no_grad()
def _eval_adaptive_records(
    ctrl: AdaptiveGammaController,
    records: List[dict],
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    pop: PopStats,
    desc: str,
) -> Tuple[Dict[str, float], np.ndarray]:
    ctrl.eval()
    bsz = int(EVAL_CONFIG["train_batch_size"])
    n_batches = math.ceil(len(records) / bsz)
    slates, targets, g_all = [], [], []
    pbar = tqdm(range(n_batches), desc=desc, ncols=115)
    for b_idx in pbar:
        batch = records[b_idx * bsz : (b_idx + 1) * bsz]
        feats = np.stack([(r["feat"] - feat_mean) / feat_std for r in batch], axis=0)
        g_batch = ctrl(torch.from_numpy(feats).float())
        for r, g_t in zip(batch, g_batch):
            phi = TreeFieldFunction.apply(r["s"], r["rho"], g_t, r["topo"])
            order = torch.argsort(phi, descending=True).tolist()
            slates.append([r["items"][i] for i in order[: EVAL_CONFIG["K"]]])
            targets.append(r["tgt"])
            g_all.append(float(g_t.item()))
        running = compute_slate_metrics(slates, targets, pop, K=EVAL_CONFIG["K"])
        validate_metrics(running, step_label=f"{desc} batch {b_idx + 1}/{n_batches}")
        pbar.set_postfix(HR10=f"{running['HR10']:.4f}", SNIPS=f"{running['HR10_snips']:.4f}", g_med=f"{np.median(g_all):.2f}")
    final_m = compute_slate_metrics(slates, targets, pop, K=EVAL_CONFIG["K"])
    validate_metrics(final_m, step_label=f"{desc} FINAL")
    return final_m, np.asarray(g_all, dtype=np.float64)


@torch.no_grad()
def _eval_adaptive_test(
    dataset: str,
    test_cache: DigerCandidateCache,
    test_split: List[Tuple[List[int], int]],
    pop: PopStats,
    tau: float,
    mode: str,
    ctrl: Optional[AdaptiveGammaController] = None,
    feat_mean: Optional[np.ndarray] = None,
    feat_std: Optional[np.ndarray] = None,
    fixed_gamma: float = 1.0,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_total = min(len(test_cache), len(test_split))
    bsz = int(EVAL_CONFIG["eval_batch_size"])
    n_batches = math.ceil(n_total / bsz)
    K = int(EVAL_CONFIG["K"])
    slates, targets, g_used = [], [], []
    label = f"[{dataset}] Test {mode if mode != 'fixed' else f'Fixed(g={fixed_gamma:g})'}"

    pbar = tqdm(range(n_batches), desc=label, ncols=115)
    for b_idx in pbar:
        start = b_idx * bsz
        end = min(start + bsz, n_total)
        for u_idx in range(start, end):
            items, codes, scores, tgt_i = test_cache.get_user(u_idx, limit=EVAL_CONFIG["C"])
            if not items:
                slates.append([])
                targets.append(tgt_i)
                continue
            if mode == "baseline":
                slates.append(items[:K])
                targets.append(tgt_i)
                continue

            s_norm = _norm_s(scores)
            rho_np = np.array([float(pop.z[it]) - tau for it in items], dtype=np.float64)
            paths = [tuple(int(x) for x in row) for row in codes]
            topo = build_tree_topology(paths, sem_levels=EVAL_CONFIG["sem_levels"], edge_weights=EVAL_CONFIG["edge_weights"])

            if mode == "adaptive":
                assert ctrl is not None and feat_mean is not None and feat_std is not None
                hist, _ = test_split[u_idx]
                feat = (_extract_user_features(hist, s_norm, items, pop) - feat_mean) / feat_std
                g_t = ctrl(torch.from_numpy(feat).float().unsqueeze(0)).squeeze(0)
            else:
                g_t = torch.tensor(fixed_gamma, dtype=torch.float32)

            phi = TreeFieldFunction.apply(
                torch.from_numpy(s_norm).float(),
                torch.from_numpy(rho_np).float(),
                g_t,
                topo,
            )
            order = torch.argsort(phi, descending=True).tolist()
            slates.append([items[i] for i in order[:K]])
            targets.append(tgt_i)
            g_used.append(float(g_t.item()))

        running = compute_slate_metrics(slates, targets, pop, K=K)
        validate_metrics(running, step_label=f"{label} batch {b_idx + 1}/{n_batches}")
        pbar.set_postfix(HR10=f"{running['HR10']:.4f}", SNIPS=f"{running['HR10_snips']:.4f}", Cov=f"{running['coverage']:.3f}")

    final_m = compute_slate_metrics(slates, targets, pop, K=K)
    validate_metrics(final_m, step_label=f"{label} FINAL")
    hr_arr, ndcg_arr = _per_user_arrays(slates, targets, K=K)
    return final_m, hr_arr, ndcg_arr, np.asarray(targets, dtype=np.int64), np.asarray(g_used, dtype=np.float64)


def run_adaptive_gamma(
    dataset: str,
    valid_cache: DigerCandidateCache,
    test_cache: DigerCandidateCache,
    valid_split: List[Tuple[List[int], int]],
    test_split: List[Tuple[List[int], int]],
    pop: PopStats,
    tau: float,
    out_dir: str,
) -> None:
    torch.manual_seed(EVAL_CONFIG["seed"])
    rng = np.random.default_rng(EVAL_CONFIG["seed"])
    best_ckpt_path = os.path.join(EVAL_CONFIG["ckpt_save_dir"], f"best_adaptive_gamma_{dataset}.pt")

    n_valid = min(len(valid_cache), len(valid_split))
    phat_max = max(int(pop.count.max()), 1)
    records = []
    for u_idx in tqdm(range(n_valid), desc=f"[{dataset}] Prepare Valid Trees", ncols=115):
        items, codes, scores, tgt_i = valid_cache.get_user(u_idx, limit=EVAL_CONFIG["C"])
        if not items:
            continue
        hist, _ = valid_split[u_idx]
        s_norm = _norm_s(scores)
        rho_np = np.array([float(pop.z[it]) - tau for it in items], dtype=np.float64)
        paths = [tuple(int(x) for x in row) for row in codes]
        topo = build_tree_topology(paths, sem_levels=EVAL_CONFIG["sem_levels"], edge_weights=EVAL_CONFIG["edge_weights"])
        feat = _extract_user_features(hist, s_norm, items, pop)
        pos_idx = items.index(tgt_i) if tgt_i in items else -1
        phat = float(np.clip(pop.count[tgt_i] / phat_max, 0.01, 1.0))
        records.append({
            "items": items,
            "tgt": tgt_i,
            "pos_idx": pos_idx,
            "ips_w": (1.0 / phat) ** float(EVAL_CONFIG["ips_power"]),
            "s": torch.from_numpy(s_norm).float(),
            "rho": torch.from_numpy(rho_np).float(),
            "topo": topo,
            "feat": feat,
        })

    perm = rng.permutation(len(records))
    n_val = max(1, int(len(records) * EVAL_CONFIG["val_ratio"]))
    val_records = [records[int(i)] for i in perm[:n_val]]
    tr_records = [records[int(i)] for i in perm[n_val:] if records[int(i)]["pos_idx"] >= 0]
    print(f"[{dataset}] controller_train(hit-in-C)={len(tr_records)} | internal_val(all)={len(val_records)}")

    tr_feats = np.stack([r["feat"] for r in tr_records], axis=0)
    feat_mean = tr_feats.mean(axis=0).astype(np.float32)
    feat_std = (tr_feats.std(axis=0) + 1e-6).astype(np.float32)

    ctrl = AdaptiveGammaController(
        in_dim=tr_feats.shape[1],
        hidden_dim=EVAL_CONFIG["hidden_dim"],
        gamma_min=EVAL_CONFIG["gamma_min"],
        init_gamma=EVAL_CONFIG["init_gamma"],
    )
    optimizer = torch.optim.AdamW(ctrl.parameters(), lr=EVAL_CONFIG["lr"], weight_decay=EVAL_CONFIG["weight_decay"])

    best_score, best_epoch, no_improve = -float("inf"), -1, 0
    bsz = int(EVAL_CONFIG["train_batch_size"])
    log_g0 = math.log(float(EVAL_CONFIG["init_gamma"]))
    temp = float(EVAL_CONFIG["temperature"])

    for epoch in range(1, int(EVAL_CONFIG["epochs"]) + 1):
        ctrl.train()
        order = rng.permutation(len(tr_records))
        n_batches = math.ceil(len(order) / bsz)
        loss_sum, g_ep = 0.0, []

        pbar = tqdm(range(n_batches), desc=f"[{dataset}] Gamma Ep {epoch}/{EVAL_CONFIG['epochs']}", ncols=115)
        for b_idx in pbar:
            batch = [tr_records[int(i)] for i in order[b_idx * bsz : (b_idx + 1) * bsz]]
            feats_t = torch.from_numpy(
                np.stack([(r["feat"] - feat_mean) / feat_std for r in batch], axis=0)
            ).float()
            optimizer.zero_grad(set_to_none=True)
            g_pred = ctrl(feats_t)
            losses, w_sum = [], 0.0
            for r, g_u in zip(batch, g_pred):
                phi = TreeFieldFunction.apply(r["s"], r["rho"], g_u, r["topo"])
                phi_norm = (phi - phi.mean()) / (phi.std() + 1e-6)
                ce = F.cross_entropy(phi_norm.unsqueeze(0) / temp, torch.tensor([r["pos_idx"]]))
                reg = EVAL_CONFIG["gamma_reg"] * (torch.log(g_u) - log_g0).pow(2)
                losses.append(r["ips_w"] * ce + reg)
                w_sum += r["ips_w"]
                g_ep.append(float(g_u.item()))

            loss = torch.stack(losses).sum() / max(w_sum, 1e-9)
            if not torch.isfinite(loss):
                raise RuntimeError(f"[{dataset}] Epoch {epoch} 出现非有限损失: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}", g_mu=f"{np.mean(g_ep):.2f}", g_sd=f"{np.std(g_ep):.2f}")

        val_m, val_g = _eval_adaptive_records(ctrl, val_records, feat_mean, feat_std, pop, desc=f"[{dataset}] Valid Ep {epoch}")
        val_score = float(0.5 * val_m["HR10"] + val_m["NDCG10"] + 0.35 * val_m["HR10_snips"])
        if val_score > best_score:
            best_score, best_epoch, no_improve = val_score, epoch, 0
            _atomic_save_best(
                {
                    "dataset": dataset,
                    "epoch": epoch,
                    "val_score": best_score,
                    "val_metrics": val_m,
                    "feat_mean": feat_mean,
                    "feat_std": feat_std,
                    "state_dict": ctrl.state_dict(),
                },
                best_ckpt_path,
            )
            print(f"[Best Saved] {dataset} Ep {epoch} | score={val_score:.5f} (HR10={val_m['HR10']:.4f}, SNIPS={val_m['HR10_snips']:.4f}, g_med={np.median(val_g):.2f})")
        else:
            no_improve += 1
            if no_improve >= EVAL_CONFIG["early_stop"]:
                print(f"[Early Stop] {dataset} 停止控制器训练 (best Ep {best_epoch})。")
                break

    ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    ctrl.load_state_dict(ckpt["state_dict"])
    ctrl.eval()

    rows, refs = [], []
    base_m, base_hr, base_n10, targets_arr, _ = _eval_adaptive_test(dataset, test_cache, test_split, pop, tau, mode="baseline")
    rows.append({"method": "DIGER_Baseline", "gamma": "N/A", **base_m})
    refs.append(("vs_DIGER_Baseline", base_hr, base_n10))

    for fg in EVAL_CONFIG["fixed_gammas_compare"]:
        fm, f_hr, f_n10, _, _ = _eval_adaptive_test(dataset, test_cache, test_split, pop, tau, mode="fixed", fixed_gamma=fg)
        rows.append({"method": "PoissonDecon_Fixed", "gamma": f"{fg:g}", **fm})
        refs.append((f"vs_Fixed(g={fg:g})", f_hr, f_n10))

    ad_m, ad_hr, ad_n10, _, ad_g = _eval_adaptive_test(
        dataset, test_cache, test_split, pop, tau, mode="adaptive",
        ctrl=ctrl, feat_mean=ckpt["feat_mean"], feat_std=ckpt["feat_std"],
    )
    rows.append({"method": "PoissonDecon_Adaptive", "gamma": f"med={np.median(ad_g):.2f}", **ad_m})

    ci_rows = []
    for ref_label, ref_hr, ref_n10 in refs:
        ci_res = _paired_boot_ci(ref_hr, ad_hr, ref_n10, ad_n10, targets_arr, pop, EVAL_CONFIG["n_boot"], EVAL_CONFIG["seed"])
        for met, (delta, lo, hi) in ci_res.items():
            ci_rows.append({
                "comparison": f"Adaptive_{ref_label}",
                "metric": met,
                "delta": round(delta, 5),
                "ci95_lo": round(lo, 5),
                "ci95_hi": round(hi, 5),
                "significant": "YES*" if (lo > 0.0 or hi < 0.0) else "no",
            })

    _write_csv(os.path.join(out_dir, "adaptive_gamma_test_results.csv"), rows)
    _write_csv(os.path.join(out_dir, "adaptive_gamma_paired_ci.csv"), ci_rows)

    q = np.quantile(ad_g, [0.05, 0.25, 0.5, 0.75, 0.95])
    print(f"\n================ [{dataset}] 自适应 gamma 全量测试汇总 ================")
    for r in rows:
        print(
            f"{str(r['method']):<24} g={str(r['gamma']):<10} | "
            f"HR10={r['HR10']:.4f} N10={r['NDCG10']:.4f} SNIPS={r['HR10_snips']:.4f} "
            f"Cov={r['coverage']:.4f} Gini={r['gini']:.4f}"
        )
    print(f"[{dataset} gamma_psi(h) Quantiles] q05={q[0]:.2f}, q25={q[1]:.2f}, q50={q[2]:.2f}, q75={q[3]:.2f}, q95={q[4]:.2f}")


def _hit_ess_stats(hits_mask: np.ndarray, phat_targets: np.ndarray, clip_c: float = 0.01) -> Dict[str, float]:
    n = len(hits_mask)
    hit_phat = phat_targets[hits_mask]
    if hit_phat.size == 0:
        return {"n_hits": 0, "hit_ess": 0.0, "q_lt005": 0.0, "phat_median": 0.0, "frac_lt002": 0.0}
    w = 1.0 / np.clip(hit_phat, clip_c, 1.0)
    ess = float((w.sum() ** 2) / max(float((w ** 2).sum()), 1e-12))
    return {
        "n_hits": int(hit_phat.size),
        "hit_ess": round(ess, 2),
        "q_lt005": round(float((hit_phat < 0.05).sum() / n), 6),
        "phat_median": round(float(np.median(hit_phat)), 5),
        "frac_lt002": round(float((hit_phat < 0.02).mean()), 4),
    }


def run_theory_verify(dataset: str, cache: DigerCandidateCache, pop: PopStats, tau: float, out_dir: str) -> None:
    n_total = len(cache)
    bsz = int(EVAL_CONFIG["eval_batch_size"])
    n_batches = math.ceil(n_total / bsz)
    K, C, d_sem = int(EVAL_CONFIG["K"]), int(EVAL_CONFIG["C"]), int(EVAL_CONFIG["sem_levels"])
    phat_all = pop.count / max(int(pop.count.max()), 1)

    base_hits = np.zeros(n_total, dtype=bool)
    tgt_phat = np.zeros(n_total, dtype=np.float64)
    for u_idx in range(n_total):
        items, _, _, tgt_i = cache.get_user(u_idx, limit=C)
        base_hits[u_idx] = tgt_i in items[:K]
        tgt_phat[u_idx] = float(phat_all[tgt_i])

    th1_rows, th2_rows = [], []
    th2_rows.append({"gamma": 0.0, "group": "DIGER_Baseline_AllHits", **_hit_ess_stats(base_hits, tgt_phat)})

    for g in EVAL_CONFIG["th12_gammas"]:
        theo_ratio = g / (g + 1.0)
        sib_errs, sib_pairs, sib_inv = [], 0, 0
        pw_hits = np.zeros(n_total, dtype=bool)
        pd_hits = np.zeros(n_total, dtype=bool)
        pd_slates, targets = [], []

        pbar = tqdm(range(n_batches), desc=f"[{dataset}] Th1+Th2b (g={g:g})", ncols=115)
        for b_idx in pbar:
            start = b_idx * bsz
            end = min(start + bsz, n_total)
            for u_idx in range(start, end):
                items, codes, scores, tgt_i = cache.get_user(u_idx, limit=C)
                if not items:
                    pd_slates.append([])
                    targets.append(tgt_i)
                    continue
                s_norm = _norm_s(scores)
                z_vals = np.array([float(pop.z[it]) for it in items], dtype=np.float64)
                x_vals = s_norm - (z_vals - tau) / (2.0 * g)
                pw_top = [items[int(i)] for i in np.argsort(-x_vals)[:K]]
                pw_hits[u_idx] = tgt_i in pw_top

                s_leaf = {it: float(sv) for it, sv in zip(items, s_norm)}
                paths = [tuple(int(x) for x in row) for row in codes]
                ranked, _, phi_map = solve_field(
                    items, s_leaf, paths, pop,
                    gamma=g, tau=tau, sem_levels=d_sem,
                    edge_weights=EVAL_CONFIG["edge_weights"], use_charge=True, normalize_s=False,
                )
                pd_top = ranked[:K]
                pd_hits[u_idx] = tgt_i in pd_top
                pd_slates.append(pd_top)
                targets.append(tgt_i)

                groups: Dict[Tuple[int, ...], List[int]] = {}
                for pos, p in enumerate(paths):
                    groups.setdefault(p[:d_sem], []).append(pos)
                for idxs in groups.values():
                    if len(idxs) < 2:
                        continue
                    for a_i in range(len(idxs)):
                        for b_i in range(a_i + 1, len(idxs)):
                            p1, p2 = idxs[a_i], idxs[b_i]
                            dx = x_vals[p1] - x_vals[p2]
                            if abs(dx) < 1e-8:
                                continue
                            dphi = phi_map[items[p1]] - phi_map[items[p2]]
                            sib_errs.append(abs(dphi / dx - theo_ratio))
                            sib_pairs += 1
                            if dx * dphi < 0.0:
                                sib_inv += 1

            running = compute_slate_metrics(pd_slates, targets, pop, K=K)
            validate_metrics(running, step_label=f"[{dataset}] Th1+Th2b g={g:g} b={b_idx + 1}")
            pbar.set_postfix(HR10=f"{running['HR10']:.4f}", pairs=sib_pairs, inv=sib_inv)

        th1_rows.append({
            "gamma": g,
            "theoretical_ratio": round(theo_ratio, 6),
            "sibling_pairs_tested": sib_pairs,
            "inversions": sib_inv,
            "order_preservation_rate": round(1.0 - sib_inv / max(sib_pairs, 1), 8),
            "max_ratio_abs_err": f"{float(np.max(sib_errs)) if sib_errs else 0.0:.3e}",
        })
        th2_rows.append({"gamma": g, "group": "Pointwise_AllHits", **_hit_ess_stats(pw_hits, tgt_phat)})
        th2_rows.append({"gamma": g, "group": "PoissonDecon_AllHits", **_hit_ess_stats(pd_hits, tgt_phat)})
        th2_rows.append({"gamma": g, "group": "Diff_PD_only_vs_PW", **_hit_ess_stats(pd_hits & (~pw_hits), tgt_phat)})
        th2_rows.append({"gamma": g, "group": "Diff_PW_only_vs_PD", **_hit_ess_stats(pw_hits & (~pd_hits), tgt_phat)})

    _write_csv(os.path.join(out_dir, "th1_sibling_invariance.csv"), th1_rows)
    _write_csv(os.path.join(out_dir, "th2_phat_ess_distribution.csv"), th2_rows)

    n_grid = min(n_total, int(EVAL_CONFIG["grid_max_users"]))
    grid_rows = []
    combos = [(g, c) for g in EVAL_CONFIG["grid_gammas"] for c in EVAL_CONFIG["grid_Cs"]]
    for g, c_lim in tqdm(combos, desc=f"[{dataset}] Th3 gamma-C Grid", ncols=115):
        slates, targets, times = [], [], []
        for u_idx in range(n_grid):
            items, codes, scores, tgt_i = cache.get_user(u_idx, limit=c_lim)
            if not items:
                slates.append([])
                targets.append(tgt_i)
                continue
            s_norm = _norm_s(scores)
            ranked, dt, _ = solve_field(
                items, {it: float(sv) for it, sv in zip(items, s_norm)},
                [tuple(int(x) for x in row) for row in codes], pop,
                gamma=g, tau=tau, sem_levels=d_sem, edge_weights=EVAL_CONFIG["edge_weights"],
                use_charge=True, normalize_s=False,
            )
            slates.append(ranked[:K])
            targets.append(tgt_i)
            times.append(dt)
        m = compute_slate_metrics(slates, targets, pop, K=K)
        validate_metrics(m, step_label=f"[{dataset}] Th3 g={g} C={c_lim}")
        grid_rows.append({
            "gamma": g, "C": c_lim,
            "HR10": round(m["HR10"], 5), "NDCG10": round(m["NDCG10"], 5),
            "SNIPS": round(m["HR10_snips"], 5), "Coverage": round(m["coverage"], 5),
            "Gini": round(m["gini"], 5), "avg_cpu_ms": round(float(np.mean(times)) * 1000.0, 3),
        })
    _write_csv(os.path.join(out_dir, "th3_gamma_c_sensitivity.csv"), grid_rows)

    class _DriftPop:
        def __init__(self, base_pop: PopStats, new_z: np.ndarray) -> None:
            self.z = new_z
            self.count = base_pop.count
            self.is_tail = base_pop.is_tail
            self.nz = base_pop.nz

    z_orig = pop.z.astype(np.float64)
    z_swap = -z_orig
    z_cold_boost = z_orig - 1.0 * pop.is_tail.astype(np.float64)
    scenarios = [
        ("Static_DIGER_NoReact", None, tau, False),
        ("PD_Original_z", _DriftPop(pop, z_orig), tau, True),
        ("PD_TrendReversal_z_neg", _DriftPop(pop, z_swap), float(np.quantile(z_swap[pop.nz], 0.5)), True),
        ("PD_SelectiveColdBoost", _DriftPop(pop, z_cold_boost), tau, True),
    ]
    drift_rows = []
    for name, pop_obj, tau_val, use_pd in scenarios:
        slates, targets, times, rz_orig, rz_swap, tail_frac = [], [], [], [], [], []
        for u_idx in tqdm(range(n_total), desc=f"[{dataset}] E-Drift {name}", ncols=115):
            items, codes, scores, tgt_i = cache.get_user(u_idx, limit=C)
            if not items:
                slates.append([])
                targets.append(tgt_i)
                continue
            if not use_pd:
                top_k, dt = items[:K], 0.0
            else:
                s_norm = _norm_s(scores)
                ranked, dt, _ = solve_field(
                    items, {it: float(sv) for it, sv in zip(items, s_norm)},
                    [tuple(int(x) for x in row) for row in codes], pop_obj,
                    gamma=float(EVAL_CONFIG["drift_gamma"]), tau=tau_val, sem_levels=d_sem,
                    edge_weights=EVAL_CONFIG["edge_weights"], use_charge=True, normalize_s=False,
                )
                top_k = ranked[:K]
            slates.append(top_k)
            targets.append(tgt_i)
            times.append(dt)
            rz_orig.extend(float(z_orig[it]) for it in top_k)
            rz_swap.extend(float(z_swap[it]) for it in top_k)
            tail_frac.append(float(pop.is_tail[top_k].mean()) if top_k else 0.0)

        m = compute_slate_metrics(slates, targets, pop, K=K)
        validate_metrics(m, step_label=f"[{dataset}] E-Drift {name}")
        drift_rows.append({
            "scenario": name,
            "HR10": round(m["HR10"], 5), "NDCG10": round(m["NDCG10"], 5),
            "SNIPS": round(m["HR10_snips"], 5), "Coverage": round(m["coverage"], 5),
            "Gini": round(m["gini"], 5),
            "tail_share": round(float(np.mean(tail_frac)), 4),
            "avg_z_orig": round(float(np.mean(rz_orig)), 4),
            "avg_z_swap": round(float(np.mean(rz_swap)), 4),
            "avg_cpu_ms": round(float(np.mean(times)) * 1000.0, 3),
        })
    _write_csv(os.path.join(out_dir, "e_drift_dynamic_response.csv"), drift_rows)

    print(f"\n================ [{dataset}] Theorem 1 保序实测 ================")
    for r in th1_rows:
        print(f"g={r['gamma']:<4} theo={r['theoretical_ratio']:.4f} | pairs={r['sibling_pairs_tested']:<8} inv={r['inversions']} max_err={r['max_ratio_abs_err']}")


def run_all_evaluations() -> None:
    for dataset in EVAL_CONFIG["datasets"]:
        print(f"\n########################################################################")
        print(f"# 开始全套评测数据集: {dataset}")
        print(f"########################################################################")
        data_dir = os.path.join(ROOT_DIR, "dataset", dataset)
        test_npz = os.path.join(EVAL_CONFIG["diger_ckpt_dir"], f"{dataset}_cand_c{EVAL_CONFIG['C']}.npz")
        valid_npz = os.path.join(EVAL_CONFIG["diger_ckpt_dir"], f"{dataset}_valid_c{EVAL_CONFIG['C']}.npz")
        out_dir = os.path.join(EVAL_CONFIG["out_root"], dataset)
        os.makedirs(out_dir, exist_ok=True)

        if not os.path.isfile(test_npz):
            raise FileNotFoundError(f"未找到测试缓存 {test_npz}，请先运行 `python dump_multi_cache.py`")

        bench = build_benchmark(data_dir=data_dir, name=dataset)
        pop = PopStats(bench.train, item_size=bench.n_items)
        tau = pop.tau(EVAL_CONFIG["tau_quantile"])
        test_cache = DigerCandidateCache(test_npz, verify_min_hr10=EVAL_CONFIG["verify_min_hr10"])

        if EVAL_CONFIG["run_ablation"]:
            run_ablation(dataset, test_cache, pop, tau, out_dir)

        if EVAL_CONFIG["run_adaptive_gamma"]:
            if not os.path.isfile(valid_npz):
                raise FileNotFoundError(f"未找到验证缓存 {valid_npz}，请先运行 `python dump_multi_cache.py`")
            valid_cache = DigerCandidateCache(valid_npz, verify_min_hr10=EVAL_CONFIG["verify_min_hr10"])
            run_adaptive_gamma(dataset, valid_cache, test_cache, bench.valid, bench.test, pop, tau, out_dir)

        if EVAL_CONFIG["run_theory_verify"]:
            run_theory_verify(dataset, test_cache, pop, tau, out_dir)

        print(f"\n[Finished] {dataset} 全部结果已保存至: {out_dir}")


def _print_compact_summary(datasets: List[str], out_root: str) -> None:
    print("\n" + "#" * 96)
    print("# [一键复制汇总区] 复制下方全部内容发给助手即可自动填表与画图")
    print("#" * 96)
    for ds in datasets:
        ds_dir = os.path.join(out_root, ds)
        print(f"\n>>> DATASET = {ds} <<<")
        for fname in sorted(os.listdir(ds_dir)) if os.path.isdir(ds_dir) else []:
            if not fname.endswith(".csv"):
                continue
            if fname.startswith("e2e_poisson_") or fname.startswith("fast_path_"):
                continue
            fpath = os.path.join(ds_dir, fname)
            print(f"\n--- {fname} ---")
            with open(fpath, "r", encoding="utf-8") as f:
                for line in f:
                    print(line.rstrip())
    print("\n" + "#" * 96)


def main() -> None:
    t0 = time.perf_counter()
    print("==========================================================================")
    print(f"[Priority-1 Standalone] datasets={DUMP_CONFIG['datasets']} | dump_bsz={DUMP_CONFIG['eval_batch_size']}")
    print("==========================================================================")

    run_dump_caches()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    run_all_evaluations()
    _print_compact_summary(list(EVAL_CONFIG["datasets"]), EVAL_CONFIG["out_root"])
    print(f"\n[Priority-1 All Done] 总耗时: {(time.perf_counter() - t0) / 60.0:.1f} 分钟")


if __name__ == "__main__":
    main()