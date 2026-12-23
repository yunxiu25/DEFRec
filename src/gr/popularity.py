from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

class PopStats:
    def __init__(
        self,
        train_data: Union[Sequence[Tuple[List[int], int]], Sequence[Sequence[int]]],
        item_size: int,
        n_buckets: int = 10,
    ) -> None:
        cnt = np.zeros(int(item_size), dtype=np.int64)
        for row in train_data:
            if isinstance(row, tuple) and len(row) == 2 and isinstance(row[0], (list, tuple, np.ndarray)):
                hist, tgt = row
                for it in hist:
                    if 0 < int(it) < item_size:
                        cnt[int(it)] += 1
                if 0 < int(tgt) < item_size:
                    cnt[int(tgt)] += 1
            else:
                for it in row:
                    if 0 < int(it) < item_size:
                        cnt[int(it)] += 1

        cnt[0] = 0
        self.count = cnt
        nz = cnt > 0
        if not np.any(nz):
            raise ValueError("训练集中未统计到任何有效物品频次，请检查物品 ID 映射")

        logpop = np.zeros(int(item_size), dtype=np.float32)
        logpop[nz] = np.log(cnt[nz].astype(np.float64)).astype(np.float32)
        mu = float(logpop[nz].mean())
        sd = float(logpop[nz].std()) + 1e-6
        self.z = np.where(
            nz, (logpop - mu) / sd, (np.log(0.5) - mu) / sd
        ).astype(np.float32)

        qs = np.quantile(logpop[nz], np.linspace(0.0, 1.0, n_buckets + 1))
        qs[-1] += 1e-6
        self.bucket = np.zeros(int(item_size), dtype=np.int64)
        self.bucket[nz] = np.clip(
            np.searchsorted(qs, logpop[nz], side="right") - 1, 0, n_buckets - 1
        )
        self.n_buckets = int(n_buckets)
        self.buckets = [np.nonzero(self.bucket == b)[0] for b in range(self.n_buckets)]

        thr = float(np.quantile(logpop[nz], 0.8))
        self.is_tail = np.zeros(int(item_size), dtype=bool)
        self.is_tail[nz] = logpop[nz] <= thr
        self.nz = nz

    def tau(self, q: float = 0.5) -> float:
        return float(np.quantile(self.z[self.nz], q))

class HistoryAugmenter:
    def __init__(self, pop: PopStats, seed: int = 0) -> None:
        self.pop = pop
        self.rng = np.random.default_rng(seed)

    def augment(
        self,
        hist: np.ndarray,
        mode: str = "bucket",
        shuffle_buckets: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        r = rng if rng is not None else self.rng
        out = np.asarray(hist, dtype=np.int64).copy()
        if mode == "shuffle":
            r.shuffle(out)
            return out
        for j in range(len(out)):
            item_id = int(out[j])
            if item_id <= 0:
                continue
            b = (
                int(r.integers(0, self.pop.n_buckets))
                if shuffle_buckets
                else int(self.pop.bucket[item_id])
            )
            pool = self.pop.buckets[b]
            if len(pool) > 1:
                out[j] = int(r.choice(pool))
        return out