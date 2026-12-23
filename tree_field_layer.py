from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TreeTopology:

    n_nodes: int
    n_internal: int
    parent: np.ndarray
    edge_w: np.ndarray
    deg: np.ndarray
    leaf_vids: np.ndarray
    subtree_cnt: np.ndarray


def build_tree_topology(
    paths: Sequence[Tuple[int, ...]],
    sem_levels: Optional[int] = 3,
    edge_weights: Optional[Sequence[float]] = None,
) -> TreeTopology:
    if not paths:
        raise ValueError("paths 不能为空")

    raw_len = len(paths[0])
    d_sem = raw_len if sem_levels is None else max(1, min(int(sem_levels), raw_len))

    if edge_weights is None:
        w_by_depth = [1.0] * (d_sem + 2)
    else:
        w_list = [float(w) for w in edge_weights]
        if any(w <= 0.0 or not np.isfinite(w) for w in w_list):
            raise ValueError(f"edge_weights 必须全为有限正数: {w_list}")
        if len(w_list) == d_sem:
            w_by_depth = [1.0] + w_list + [w_list[-1]]
        elif len(w_list) == d_sem + 1:
            w_by_depth = [1.0] + w_list
        else:
            raise ValueError(f"edge_weights 长度应为 {d_sem} 或 {d_sem + 1}")

    idx_of: Dict[Tuple[int, ...], int] = {(): 0}
    parent_list: List[int] = [0]
    edge_w_list: List[float] = [0.0]

    for p in paths:
        sem_p = p[:d_sem]
        for lv in range(1, d_sem + 1):
            pre = sem_p[:lv]
            if pre not in idx_of:
                idx_of[pre] = len(idx_of)
                parent_list.append(idx_of[sem_p[: lv - 1]])
                edge_w_list.append(w_by_depth[lv])

    n_internal = len(parent_list)
    leaf_edge_w = w_by_depth[d_sem + 1]
    leaf_vids: List[int] = []
    for p in paths:
        vid = len(parent_list)
        parent_list.append(idx_of[p[:d_sem]])
        edge_w_list.append(leaf_edge_w)
        leaf_vids.append(vid)

    n_nodes = len(parent_list)
    parent = np.asarray(parent_list, dtype=np.int64)
    edge_w = np.asarray(edge_w_list, dtype=np.float64)

    deg = np.zeros(n_nodes, dtype=np.float64)
    for v in range(1, n_nodes):
        w = edge_w[v]
        deg[v] += w
        deg[parent[v]] += w

    subtree_cnt = np.zeros(n_nodes, dtype=np.int64)
    subtree_cnt[leaf_vids] = 1
    for v in range(n_nodes - 1, 0, -1):
        subtree_cnt[parent[v]] += subtree_cnt[v]

    return TreeTopology(
        n_nodes=n_nodes,
        n_internal=n_internal,
        parent=parent,
        edge_w=edge_w,
        deg=deg,
        leaf_vids=np.asarray(leaf_vids, dtype=np.int64),
        subtree_cnt=subtree_cnt,
    )


def _two_pass_solve(topo: TreeTopology, rhs: np.ndarray, gamma_val: float) -> np.ndarray:
    n = topo.n_nodes
    parent = topo.parent
    edge_w = topo.edge_w
    a = topo.deg + gamma_val
    b = rhs.astype(np.float64, copy=True)

    for v in range(n - 1, 0, -1):
        p = parent[v]
        w = edge_w[v]
        factor = w / a[v]
        a[p] -= factor * w
        b[p] += factor * b[v]

    sol = np.empty(n, dtype=np.float64)
    sol[0] = b[0] / a[0]
    for v in range(1, n):
        sol[v] = (b[v] + edge_w[v] * sol[parent[v]]) / a[v]
    return sol


def _aggregate_internal_s(topo: TreeTopology, s_leaf_np: np.ndarray) -> np.ndarray:
    n = topo.n_nodes
    parent = topo.parent
    s_full = np.zeros(n, dtype=np.float64)
    subtree_sum = np.zeros(n, dtype=np.float64)
    s_full[topo.leaf_vids] = s_leaf_np
    subtree_sum[topo.leaf_vids] = s_leaf_np

    for v in range(n - 1, 0, -1):
        subtree_sum[parent[v]] += subtree_sum[v]

    for u in range(topo.n_internal):
        cnt = topo.subtree_cnt[u]
        if cnt > 0:
            s_full[u] = subtree_sum[u] / cnt
    return s_full


def _pullback_internal_s(topo: TreeTopology, grad_s_full: np.ndarray) -> np.ndarray:
    n_int = topo.n_internal
    parent = topo.parent
    anc_acc = np.zeros(n_int, dtype=np.float64)
    for u in range(n_int):
        cnt = topo.subtree_cnt[u]
        own = (grad_s_full[u] / cnt) if cnt > 0 else 0.0
        anc_acc[u] = own if u == 0 else (anc_acc[parent[u]] + own)
    return grad_s_full[topo.leaf_vids] + anc_acc[parent[topo.leaf_vids]]


class TreeFieldFunction(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        s_leaf: torch.Tensor,
        rho_leaf: torch.Tensor,
        gamma: torch.Tensor,
        topo: TreeTopology,
    ) -> torch.Tensor:
        if s_leaf.dim() != 1 or rho_leaf.dim() != 1:
            raise ValueError("s_leaf 和 rho_leaf 必须为一维张量 [n_leaves]")
        if s_leaf.numel() != topo.leaf_vids.size:
            raise ValueError("s_leaf 长度与树拓扑叶子数不一致")

        gamma_val = float(gamma.detach().item())
        if gamma_val <= 0.0 or not np.isfinite(gamma_val):
            raise ValueError(f"gamma 必须为有限正数，当前为: {gamma_val}")

        s_leaf_np = s_leaf.detach().cpu().numpy().astype(np.float64)
        rho_leaf_np = rho_leaf.detach().cpu().numpy().astype(np.float64)

        s_full = _aggregate_internal_s(topo, s_leaf_np)
        rho_full = np.zeros(topo.n_nodes, dtype=np.float64)
        rho_full[topo.leaf_vids] = rho_leaf_np

        rhs = gamma_val * s_full - 0.5 * rho_full
        phi_full = _two_pass_solve(topo, rhs, gamma_val)

        ctx.topo = topo
        ctx.gamma_val = gamma_val
        ctx.s_full = s_full
        ctx.phi_full = phi_full
        ctx.orig_dtype = s_leaf.dtype
        ctx.orig_device = s_leaf.device
        ctx.gamma_shape = gamma.shape
        ctx.gamma_dtype = gamma.dtype
        ctx.gamma_device = gamma.device

        phi_leaf = torch.from_numpy(phi_full[topo.leaf_vids]).to(
            device=s_leaf.device, dtype=s_leaf.dtype
        )
        return phi_leaf

    @staticmethod
    def backward(ctx, grad_phi_leaf: torch.Tensor):
        topo: TreeTopology = ctx.topo
        gamma_val: float = ctx.gamma_val
        s_full: np.ndarray = ctx.s_full
        phi_full: np.ndarray = ctx.phi_full

        g_full = np.zeros(topo.n_nodes, dtype=np.float64)
        g_full[topo.leaf_vids] = grad_phi_leaf.detach().cpu().numpy().astype(np.float64)
        lam = _two_pass_solve(topo, g_full, gamma_val)

        grad_s_leaf: Optional[torch.Tensor] = None
        if ctx.needs_input_grad[0]:
            grad_s_np = _pullback_internal_s(topo, gamma_val * lam)
            grad_s_leaf = torch.from_numpy(grad_s_np).to(
                device=ctx.orig_device, dtype=ctx.orig_dtype
            )

        grad_rho_leaf: Optional[torch.Tensor] = None
        if ctx.needs_input_grad[1]:
            grad_rho_np = -0.5 * lam[topo.leaf_vids]
            grad_rho_leaf = torch.from_numpy(grad_rho_np).to(
                device=ctx.orig_device, dtype=ctx.orig_dtype
            )

        grad_gamma: Optional[torch.Tensor] = None
        if ctx.needs_input_grad[2]:
            d_gamma = float(np.dot(lam, s_full - phi_full))
            grad_gamma = torch.full(
                ctx.gamma_shape,
                d_gamma,
                device=ctx.gamma_device,
                dtype=ctx.gamma_dtype,
            )

        return grad_s_leaf, grad_rho_leaf, grad_gamma, None


class AdaptiveGammaController(nn.Module):

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 32,
        gamma_min: float = 0.1,
        init_gamma: float = 1.0,
    ) -> None:
        super().__init__()
        self.gamma_min = float(gamma_min)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        target = max(init_gamma - self.gamma_min, 1e-3)
        init_bias = float(np.log(np.expm1(target)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, init_bias)

    def forward(self, user_feat: torch.Tensor) -> torch.Tensor:
        raw = self.net(user_feat).squeeze(-1)
        return self.gamma_min + F.softplus(raw)


def run_gradcheck() -> None:
    torch.manual_seed(42)
    paths = [
        (10, 20, 30, 0),
        (10, 20, 30, 1),
        (10, 20, 31, 0),
        (10, 25, 12, 0),
        (42, 7, 99, 0),
        (42, 7, 99, 1),
    ]
    edge_weights = (2.0, 1.5, 1.0, 0.8)
    topo = build_tree_topology(paths, sem_levels=3, edge_weights=edge_weights)

    s_leaf = torch.randn(len(paths), dtype=torch.float64, requires_grad=True)
    rho_leaf = torch.randn(len(paths), dtype=torch.float64, requires_grad=True)
    gamma = torch.tensor(1.35, dtype=torch.float64, requires_grad=True)

    passed = torch.autograd.gradcheck(
        lambda s, r, g: TreeFieldFunction.apply(s, r, g, topo),
        (s_leaf, rho_leaf, gamma),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )
    print(f"[Gradcheck] s_leaf / rho_leaf / gamma 精确隐式梯度校验通过: {passed}")

    ctrl = AdaptiveGammaController(in_dim=4, hidden_dim=16, init_gamma=1.0).double()
    feat = torch.randn(1, 4, dtype=torch.float64)
    g_pred = ctrl(feat).squeeze(0)
    phi = TreeFieldFunction.apply(s_leaf, rho_leaf, g_pred, topo)
    loss = F.cross_entropy(phi.unsqueeze(0), torch.tensor([1]))
    loss.backward()
    ctrl_grad_norm = sum(p.grad.pow(2).sum().item() for p in ctrl.parameters()) ** 0.5
    print(f"[End-to-End] AdaptiveGammaController 反向梯度范数: {ctrl_grad_norm:.6e} (OK)")


if __name__ == "__main__":
    run_gradcheck()