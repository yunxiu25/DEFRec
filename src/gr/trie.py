from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
import torch

class _Node:
    __slots__ = ("children", "n_items", "sum_z", "n_tail", "leaf")

    def __init__(self) -> None:
        self.children: Dict[int, "_Node"] = {}
        self.n_items = 0
        self.sum_z = 0.0
        self.n_tail = 0
        self.leaf = -1

    @property
    def mean_z(self) -> float:
        return self.sum_z / max(self.n_items, 1)

    @property
    def tail_frac(self) -> float:
        return self.n_tail / max(self.n_items, 1)

class SidTrie:
    def __init__(self, sid: np.ndarray, pop) -> None:
        self.M = int(sid.shape[1])
        self.root = _Node()
        for item_id in range(1, sid.shape[0]):
            node = self.root
            z = float(pop.z[item_id])
            is_tail = bool(pop.is_tail[item_id])
            for c in sid[item_id]:
                node = node.children.setdefault(int(c), _Node())
                node.n_items += 1
                node.sum_z += z
                node.n_tail += int(is_tail)
            node.leaf = item_id
        self.sid = sid

    def node_at(self, prefix: Tuple[int, ...]) -> Optional[_Node]:
        node: Optional[_Node] = self.root
        for c in prefix:
            if node is None:
                return None
            node = node.children.get(int(c))
        return node

class BeamConfig:
    def __init__(
        self,
        K: int = 10,
        B: int = 20,
        beta: float = 0.0,
        lam: float = 0.0,
        tau: float = 0.0,
        tail_quota: int = 0,
        tail_bonus: float = 4.0,
        tail_node_frac: float = 0.5,
        sub_levels: object = "all",
    ) -> None:
        self.K, self.B = int(K), int(B)
        self.beta, self.lam, self.tau = float(beta), float(lam), float(tau)
        self.tail_quota = int(tail_quota)
        self.tail_bonus = float(tail_bonus)
        self.tail_node_frac = float(tail_node_frac)
        self.sub_levels = sub_levels

def _parse_levels(sub_levels: object, code_len: int) -> Union[Set[int], range]:
    if sub_levels is None or sub_levels == "all":
        return range(code_len)
    if sub_levels == "last":
        return {code_len - 1}
    if sub_levels == "first":
        return {0}
    if sub_levels == "middle":
        return set(range(1, code_len - 1))
    return {int(x) for x in str(sub_levels).split(",")}

@torch.no_grad()
def decon_beam(
    model,
    hist_sid: torch.Tensor,
    trie: SidTrie,
    pop,
    amateur=None,
    cfg: Optional[BeamConfig] = None,
    blocked: Optional[Set[int]] = None,
) -> List[Tuple[int, float, float, Tuple[int, ...]]]:
    cfg = cfg or BeamConfig()
    dev = hist_sid.device
    code_len = trie.M
    sub_levels = _parse_levels(cfg.sub_levels, code_len)
    beams: List[Tuple[float, float, Tuple[int, ...]]] = [(0.0, 0.0, ())]

    for level in range(code_len):
        if not beams:
            break
        prefixes = [b[2] for b in beams]
        codes = torch.zeros(len(prefixes), level, dtype=torch.long, device=dev)
        if level > 0:
            for row_idx, prefix in enumerate(prefixes):
                codes[row_idx] = torch.tensor(prefix, dtype=torch.long, device=dev)

        logp_e = torch.log_softmax(model.logits_at(hist_sid, codes), dim=-1).float().cpu().numpy()
        if amateur is not None and cfg.beta != 0.0 and level in sub_levels:
            logp_a = (
                torch.log_softmax(amateur.logits_at(hist_sid, codes), dim=-1)
                .float()
                .cpu()
                .numpy()
            )
        else:
            logp_a = None

        cands: List[Tuple[float, float, Tuple[int, ...]]] = []
        for row_idx, (s0, lp0, prefix) in enumerate(beams):
            node = trie.node_at(prefix)
            if node is None:
                continue
            for c, ch in node.children.items():
                if blocked and level == code_len - 1 and ch.leaf in blocked:
                    continue
                lp = lp0 + float(logp_e[row_idx, c])
                score = s0 + float(logp_e[row_idx, c])
                if logp_a is not None:
                    score -= cfg.beta * float(logp_a[row_idx, c])
                if cfg.lam != 0.0:
                    e_pop = float(pop.z[ch.leaf]) if level == code_len - 1 else ch.mean_z
                    score += cfg.lam * (cfg.tau - e_pop)
                if (
                    cfg.tail_quota > 0
                    and level < code_len - 1
                    and ch.tail_frac >= cfg.tail_node_frac
                    and ch.n_items <= 64
                ):
                    score += cfg.tail_bonus
                cands.append((score, lp, prefix + (c,)))

        cands.sort(key=lambda x: (-x[0], x[2]))
        beams = cands[: cfg.B]

    out: List[Tuple[int, float, float, Tuple[int, ...]]] = []
    for score, lp, prefix in beams:
        node = trie.node_at(prefix)
        if node is not None and node.leaf > 0:
            out.append((node.leaf, lp, score, prefix))
        if len(out) >= cfg.K:
            break
    return out

@torch.no_grad()
def spdd_decode(
    model,
    trie: SidTrie,
    pop,
    hist_sid: torch.Tensor,
    K: int = 10,
    B: int = 10,
    eta: float = 3.0,
    R: float = 0.4,
    lam0: float = 1.0,
    amateur=None,
    beta: float = 0.0,
) -> Tuple[List[int], List[float]]:
    dev = hist_sid.device
    code_len = trie.M
    blocked: Set[int] = set()
    slate: List[int] = []
    logps: List[float] = []
    lam = float(lam0)
    cum = 0.0

    for _slot in range(K):
        beams: List[Tuple[float, Tuple[int, ...]]] = [(0.0, ())]
        for level in range(code_len):
            if not beams:
                break
            codes = torch.zeros(len(beams), level, dtype=torch.long, device=dev)
            if level > 0:
                for row_idx, (_score, prefix) in enumerate(beams):
                    codes[row_idx] = torch.tensor(prefix, dtype=torch.long, device=dev)
            logp = torch.log_softmax(model.logits_at(hist_sid, codes), dim=-1).float().cpu().numpy()
            if amateur is not None and beta != 0.0:
                loga = (
                    torch.log_softmax(amateur.logits_at(hist_sid, codes), dim=-1)
                    .float()
                    .cpu()
                    .numpy()
                )
            else:
                loga = None

            cands: List[Tuple[float, Tuple[int, ...]]] = []
            for row_idx, (s0, prefix) in enumerate(beams):
                node = trie.node_at(prefix)
                if node is None:
                    continue
                for c, ch in node.children.items():
                    if blocked and level == code_len - 1 and ch.leaf in blocked:
                        continue
                    score = s0 + float(logp[row_idx, c]) + lam * ch.tail_frac
                    if loga is not None:
                        score -= beta * float(loga[row_idx, c])
                    cands.append((score, prefix + (c,)))
            cands.sort(key=lambda x: (-x[0], x[1]))
            beams = cands[:B]

        if not beams:
            break
        node = trie.node_at(beams[0][1])
        if node is None or node.leaf <= 0:
            break
        item = node.leaf
        slate.append(item)
        logps.append(beams[0][0])
        cum += (1.0 if bool(pop.is_tail[item]) else 0.0) - R
        lam = lam0 * math.exp(-eta * cum)
        blocked.add(item)

    return slate, logps