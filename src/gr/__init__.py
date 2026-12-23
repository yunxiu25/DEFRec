# -*- coding: utf-8 -*-
"""GR 包：生成式推荐解码去偏（第一篇 DeconDec + 第二篇 PoissonDecon）。

模块规划（v2.0 叙事对应）：
- data       序列/SID/切分（DIGER 基准接入）
- popularity 流行度统计与 A(h) 增广（第一篇阶段 D）
- model      专家宿主（TinyAR 快速版 / QwenAR 冻结 LLM 版）
- trie       SID 前缀树 + DeconDec 束搜索 + SPDD 复现解码
- amateur    业余模型三构造（查表/容量/增广-确定性种子）
- poisson    预解算子 G_γ 与两遍 Schur 补精确解（第二篇核心）
"""

__version__ = "0.1.0"
