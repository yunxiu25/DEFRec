from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_GR_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DIGER_ROOT = os.environ.get(
    "DIGER_ROOT",
    os.path.join(os.path.dirname(_GR_ROOT), "DIGER-gradient-fix"),
)
CKPT_DIR = os.path.join(_GR_ROOT, "assets", "diger_ckpt")

class DigerAdapter:
    def __init__(
        self,
        ckpt_name: str = "80.pt",
        ckpt_dir: Optional[str] = None,
        device: str = "cuda",
    ) -> None:
        from transformers import T5Config, T5ForConditionalGeneration

        self.device = device if torch.cuda.is_available() else "cpu"
        base_dir = ckpt_dir or CKPT_DIR
        ckpt_path = os.path.join(base_dir, ckpt_name)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        t5_config = T5Config(
            vocab_size=1,
            d_model=128,
            d_ff=512,
            num_layers=6,
            num_decoder_layers=6,
            num_heads=4,
            d_kv=64,
            dropout_rate=0.0,
            activation_function="relu",
            feed_forward_proj="relu",
            n_positions=210,
            pad_token_id=0,
        )
        self.t5 = T5ForConditionalGeneration(config=t5_config)
        t5_state = {
            k[len("model.") :]: v
            for k, v in state.items()
            if k.startswith("model.")
        }
        self.t5.load_state_dict(t5_state, strict=True)
        self.t5.to(self.device).eval()

        self.token_embeddings: List[torch.Tensor] = [
            state[f"token_embeddings.{i}.weight"].to(self.device).float()
            for i in range(4)
        ]

        self.n_items = int(state["semantic_embedding.weight"].shape[0])
        self.code_length = 4
        self.vocab = 256

        code_file = ckpt_path.replace(".pt", ".code.json")
        if not os.path.exists(code_file):
            code_file = ckpt_path.replace(".pt", ".pt.code.json")
        with open(code_file, "r", encoding="utf-8") as f:
            codes_raw = json.load(f)

        self.codes = np.zeros((self.n_items, 4), dtype=np.int64)
        for i, code in enumerate(codes_raw):
            if i == 0:
                continue
            self.codes[i] = [max(0, min(255, int(c))) for c in code[:4]]
        self.semantic_codes = self.codes[:, :3]
        self.suffix_codes = self.codes[:, 3]
        self.prefix_map: Dict[Tuple[int, ...], List[int]] = {}
        for i in range(1, self.n_items):
            self.prefix_map.setdefault(tuple(self.semantic_codes[i]), []).append(i)

    def _encode_history(self, hist_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, hist_len = hist_ids.shape
        codes_np = self.codes[hist_ids.cpu().numpy()]
        codes_flat = codes_np.reshape(batch_size, hist_len * 4)
        codes_t = torch.from_numpy(codes_flat).long().to(self.device)

        seq_len = hist_len * 4
        emb = torch.zeros(batch_size, seq_len, 128, device=self.device)
        for lv in range(4):
            positions = torch.arange(lv, seq_len, 4, device=self.device)
            emb[:, positions] = self.token_embeddings[lv][codes_t[:, positions]].float()

        item_mask = (hist_ids != 0).to(self.device)
        code_mask = item_mask.repeat_interleave(4, dim=1)
        pad_emb = self.t5.shared.weight[0].float().view(1, 1, -1)
        emb = torch.where(code_mask.unsqueeze(-1), emb, pad_emb)
        return emb, code_mask.long()

    @torch.no_grad()
    def logits_at(self, hist_ids: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        num_cands = codes.size(0)
        level = codes.size(1)
        if not (0 <= level < 4):
            raise ValueError(f"level 必须在 [0, 3]，当前为 {level}")

        enc_emb, enc_mask = self._encode_history(hist_ids)
        if hist_ids.size(0) == 1 and num_cands > 1:
            enc_emb = enc_emb.expand(num_cands, -1, -1)
            enc_mask = enc_mask.expand(num_cands, -1)

        dec_emb = torch.zeros(num_cands, level + 1, 128, device=self.device)
        dec_emb[:, 0] = self.t5.shared.weight[0].float()
        for i in range(level):
            dec_emb[:, i + 1] = self.token_embeddings[i][codes[:, i]].float()

        enc_out = self.t5.encoder(inputs_embeds=enc_emb, attention_mask=enc_mask)
        dec_out = self.t5.decoder(
            inputs_embeds=dec_emb,
            encoder_hidden_states=enc_out.last_hidden_state,
            encoder_attention_mask=enc_mask,
        ).last_hidden_state

        return torch.matmul(dec_out[:, level], self.token_embeddings[level].t().float())

    def build_trie(self, pop):
        from .trie import SidTrie

        return SidTrie(self.codes, pop)

class DigerCandidateCache:
    def __init__(self, npz_path: str, verify_min_hr10: Optional[float] = None) -> None:
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(f"候选缓存文件不存在: {npz_path}")
        data = np.load(npz_path)
        required = ("cand_item_ids", "cand_codes", "cand_total_logp", "target_item_ids")
        missing = [k for k in required if k not in data]
        if missing:
            raise KeyError(f"缓存文件 {npz_path} 缺少必要字段: {missing}")

        self.cand_item_ids = np.asarray(data["cand_item_ids"], dtype=np.int64)
        self.cand_codes = np.asarray(data["cand_codes"], dtype=np.int64)
        self.cand_total_logp = np.asarray(data["cand_total_logp"], dtype=np.float64)
        self.target_item_ids = np.asarray(data["target_item_ids"], dtype=np.int64)
        self.cand_step_logp = (
            np.asarray(data["cand_step_logp"], dtype=np.float64)
            if "cand_step_logp" in data
            else None
        )

        self.validate_cache(min_hr10=verify_min_hr10)

    def __len__(self) -> int:
        return int(self.target_item_ids.shape[0])

    def validate_cache(self, min_hr10: Optional[float] = None) -> Dict[str, float]:
        n_users, c_width = self.cand_item_ids.shape
        if self.cand_codes.shape[:2] != (n_users, c_width):
            raise ValueError("cand_codes 与 cand_item_ids 形状不匹配")
        if self.cand_total_logp.shape != (n_users, c_width):
            raise ValueError("cand_total_logp 与 cand_item_ids 形状不匹配")
        if self.target_item_ids.shape != (n_users,):
            raise ValueError("target_item_ids 长度与用户数不匹配")
        if not np.isfinite(self.cand_total_logp).all():
            raise ValueError("cand_total_logp 存在 NaN 或 Inf")

        invalid_ratio = float((self.cand_item_ids <= 0).mean())
        top10 = self.cand_item_ids[:, :10]
        hr10 = float(np.any(top10 == self.target_item_ids[:, None], axis=1).mean())

        if min_hr10 is not None and hr10 < min_hr10:
            raise RuntimeError(
                f"缓存基线校验未通过：HR@10={hr10:.4f} 低于阈值 {min_hr10:.4f} "
                f"(invalid_ratio={invalid_ratio:.4f})"
            )
        return {"n_users": float(n_users), "C": float(c_width), "HR10": hr10, "invalid_ratio": invalid_ratio}

    def get_user(
        self,
        user_idx: int,
        limit: Optional[int] = None,
    ) -> Tuple[List[int], np.ndarray, np.ndarray, int]:
        ids = self.cand_item_ids[user_idx]
        codes = self.cand_codes[user_idx]
        scores = self.cand_total_logp[user_idx]
        if limit is not None:
            ids, codes, scores = ids[:limit], codes[:limit], scores[:limit]
        valid_mask = ids > 0
        return (
            ids[valid_mask].tolist(),
            codes[valid_mask],
            scores[valid_mask],
            int(self.target_item_ids[user_idx]),
        )

def load_diger_seqs(
    data_dir: Optional[str] = None,
    dataset: str = "beauty",
    split: str = "test",
) -> List[List[int]]:
    if data_dir is None:
        data_dir = os.path.join(DEFAULT_DIGER_ROOT, "dataset", dataset)

    map_path = os.path.join(data_dir, f"{dataset}.emb_map.json")
    if not os.path.isfile(map_path):
        raise FileNotFoundError(
            f"未找到 DIGER 物品映射文件 {map_path}，无法保证与 code.json 索引对齐"
        )
    with open(map_path, "r", encoding="utf-8") as f:
        item2id: Dict[str, int] = json.load(f)

    jsonl_path = os.path.join(data_dir, f"{dataset}.{split}.jsonl")
    seqs: List[List[int]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            hist = [int(item2id[token]) for token in row["inter_history"]]
            tgt = int(item2id[row["target_id"]])
            seqs.append(hist + [tgt])
    return seqs