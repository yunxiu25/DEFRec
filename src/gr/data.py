from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

DIGER_DEFAULT_CONFIG: Dict[str, object] = {
    "code_num": 256,
    "code_length": 4,
    "max_his_len": 50,
    "max_length": 210,
    "encoder_layers": 6,
    "decoder_layers": 6,
    "d_model": 128,
    "d_ff": 512,
    "num_heads": 4,
    "d_kv": 64,
    "dropout_rate": 0.1,
    "activation_function": "relu",
    "feed_forward_proj": "relu",
    "batch_size": 256,
    "eval_batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 0.05,
    "warmup_steps": 500,
    "epochs": 120,
    "early_stop": 15,
    "valid_metric": "NDCG10",
    "num_beams": 20,
}

NAME_MAP: Dict[str, str] = {
    "beauty": "Beauty",
    "sports": "Sports_and_Outdoors",
    "toys": "Toys_and_Games",
    "instruments": "Instruments",
    "ml-1m": "ML-1M",
    "lastfm": "LastFM",
    "yelp": "Yelp",
}

_GR_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("GR_DATA_DIR", os.path.join(_GR_ROOT, "data"))

@dataclass
class Benchmark:
    name: str
    seqs: List[List[int]]
    n_items: int
    train: List[Tuple[List[int], int]]
    valid: List[Tuple[List[int], int]]
    test: List[Tuple[List[int], int]]
    item_freq: np.ndarray
    sid: Optional[np.ndarray] = None
    stats: Dict[str, float] = field(default_factory=dict)

def _item_to_int(item_id: str, item2id: Optional[Dict[str, int]] = None) -> int:
    if item2id is not None:
        return int(item2id[item_id])
    return int(item_id.split("_")[-1])

def load_jsonl(
    path: str,
    item2id: Optional[Dict[str, int]] = None,
) -> List[Tuple[List[int], int]]:
    samples: List[Tuple[List[int], int]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            hist = [_item_to_int(x, item2id) for x in row["inter_history"]]
            tgt = _item_to_int(row["target_id"], item2id)
            samples.append((hist, tgt))
    return samples

def build_benchmark(
    data_dir: str,
    name: str = "beauty",
    code_json_path: Optional[str] = None,
) -> Benchmark:
    prefix = {"beauty": "beauty", "instruments": "instruments", "yelp": "yelp"}.get(
        name.lower(), name.lower()
    )
    map_path = os.path.join(data_dir, f"{prefix}.emb_map.json")
    item2id: Optional[Dict[str, int]] = None
    if os.path.isfile(map_path):
        with open(map_path, "r", encoding="utf-8") as f:
            item2id = json.load(f)

    train = load_jsonl(os.path.join(data_dir, f"{prefix}.train.jsonl"), item2id)
    valid = load_jsonl(os.path.join(data_dir, f"{prefix}.valid.jsonl"), item2id)
    test = load_jsonl(os.path.join(data_dir, f"{prefix}.test.jsonl"), item2id)

    max_id = max(item2id.values()) if item2id else 0
    for hist, tgt in train + valid + test:
        max_id = max(max_id, tgt, max(hist) if hist else 0)
    n_items = int(max_id) + 1

    freq = np.zeros(n_items, dtype=np.int64)
    for hist, tgt in train:
        for it in hist:
            freq[it] += 1
        freq[tgt] += 1
    freq[0] = 0

    seqs = [hist + [tgt] for hist, tgt in test]

    sid: Optional[np.ndarray] = None
    if code_json_path is not None and os.path.isfile(code_json_path):
        sid = load_sid_from_json(code_json_path, n_items=n_items)

    return Benchmark(
        name=name,
        seqs=seqs,
        n_items=n_items,
        train=train,
        valid=valid,
        test=test,
        item_freq=freq,
        sid=sid,
        stats={
            "n_users": float(len(test)),
            "n_items": float(n_items),
            "train_samples": float(len(train)),
            "avg_seq_len": float(np.mean([len(s) for s in seqs])) if seqs else 0.0,
            "max_seq_len": float(max(len(s) for s in seqs)) if seqs else 0.0,
            "sparsity": float(len(train) / max(len(test) * n_items, 1)),
        },
    )

def load_sid_from_json(code_json_path: str, n_items: Optional[int] = None) -> np.ndarray:
    with open(code_json_path, "r", encoding="utf-8") as f:
        codes_raw = json.load(f)
    total_rows = max(len(codes_raw), n_items or 0)
    code_len = len(codes_raw[1]) if len(codes_raw) > 1 else 4
    sid = np.zeros((total_rows, code_len), dtype=np.int64)
    for idx, row in enumerate(codes_raw):
        if idx == 0:
            continue
        sid[idx] = [max(0, min(255, int(c))) for c in row[:code_len]]
    return sid

def summary(bench: Benchmark) -> str:
    s = bench.stats
    return (
        f"[{bench.name}] users={int(s['n_users'])} items={int(s['n_items'])} "
        f"train={int(s['train_samples'])} avg_len={s['avg_seq_len']:.1f} "
        f"max_len={int(s['max_seq_len'])} sparsity={s['sparsity']:.2e}"
    )

def load_seqs(name: str, data_dir: Optional[str] = None) -> List[List[int]]:
    base = data_dir or DATA_DIR
    seqs: List[List[int]] = []
    with open(os.path.join(base, f"{name}.txt"), "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) > 1:
                seqs.append([int(x) for x in parts[1:]])
    return seqs

def load_sid(name: str, sid_file: Optional[str] = None, data_dir: Optional[str] = None) -> np.ndarray:
    path = sid_file or os.path.join(data_dir or DATA_DIR, f"{name}_sid.npy")
    if path.endswith(".json"):
        return load_sid_from_json(path)
    sid = np.load(path).astype(np.int64)
    if sid[0].sum() != 0:
        raise ValueError("SID 码表第 0 行应为全 0 padding")
    return sid

class ARSIDSeqDataset:
    def __init__(
        self,
        data: Union[Sequence[Tuple[List[int], int]], Sequence[List[int]]],
        max_items: int = 50,
        split: str = "train",
    ) -> None:
        self.max_items = int(max_items)
        self.samples: List[Tuple[List[int], int]] = []

        if not data:
            return

        first = data[0]
        if isinstance(first, tuple) and len(first) == 2 and isinstance(first[0], list):
            for hist, tgt in data:
                self.samples.append((list(hist)[-self.max_items :], int(tgt)))
            return

        for seq in data:
            if len(seq) < 3:
                continue
            if split == "train":
                core = seq[-(self.max_items + 2) :]
                for i in range(1, len(core) - 1):
                    self.samples.append((list(core[:i]), int(core[i])))
            elif split == "valid":
                self.samples.append((list(seq[:-2][-self.max_items :]), int(seq[-2])))
            else:
                self.samples.append((list(seq[:-1][-self.max_items :]), int(seq[-1])))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        import torch

        hist, tgt = self.samples[idx]
        return (
            torch.tensor(hist[-self.max_items :], dtype=torch.long),
            torch.tensor(tgt, dtype=torch.long),
        )

def pad_collate(batch, max_items: int = 50):
    import torch

    hists, tgts = zip(*batch)
    padded = torch.zeros(len(batch), max_items, dtype=torch.long)
    for i, seq in enumerate(hists):
        trunc = seq[-max_items:]
        padded[i, max_items - len(trunc) :] = trunc
    return padded, torch.tensor(tgts, dtype=torch.long)