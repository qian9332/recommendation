# -*- coding: utf-8 -*-
"""genrec · DPP 多样性重排（M1-3）

行列式点过程（Determinantal Point Process, KDD 2018, arXiv:1808.01464）：
  从精排 top-N 中选 top-K 子集，最大化「相关性 × 多样性」联合概率。
  det(K_S) ∝ 子集质量 × 子集内多样性——行列式天然惩罚相似物品共现。

核矩阵构造（论文 §3.2）：
  K = diag(r) · S · diag(r)，r = 精排相关性分数（CTR），S = 物品相似度矩阵
  → det(K_S) = Πr_i² × det(S_S)：质量与多样性乘积形式，可分解

贪心 MAP 近似（论文 §4，Chen et al. fast greedy）：
  精确 MAP 是 NP-hard，贪心每步选边际行列式增益最大的物品。
  快速增量更新：维护 Cholesky 分解，每步 O(N·K)——200 候选选 10 个毫秒级。

本项目角色：
  - M1 基线漏斗的重排层（召回 200 → 精排 30 → DPP 10）
  - M4 对照基线：DPP（外挂两阶段）vs 列表级生成（内生一步到位）——
    「判别式修补 vs 生成式内生」的实验对照正是 M4 的核心叙事
"""
import numpy as np


def build_kernel(ctr_scores: np.ndarray, item_embs: np.ndarray,
                 alpha=0.5) -> np.ndarray:
    """构造 DPP 核矩阵

    K = diag(r^alpha) · S · diag(r^alpha)
    ctr_scores: [N] 精排分（0-1，过 sigmoid）
    item_embs:  [N, d] 物品 embedding（与精排模型同源）
    alpha:      相关性-多样性权衡（0=纯多样性，1=论文默认全相关性）
                M1 消融扫描 {0.3, 0.5, 0.8}
    """
    r = np.power(np.clip(ctr_scores, 1e-6, 1.0), alpha)
    normed = item_embs / (
        np.linalg.norm(item_embs, axis=1, keepdims=True) + 1e-9)
    S = normed @ normed.T                                   # 余弦相似度
    return (r[:, None] * S) * r[None, :]                    # diag(r) S diag(r)


def greedy_map(K: np.ndarray, top_k: int) -> list:
    """贪心 MAP：Cholesky 增量更新版（Chen et al. 2018 §4.2）

    每步选 argmax_i log det(K_{S∪i}) - log det(K_S) 的物品。
    维护 Cholesky 分解 L（K_S = L L^T），增量计算边际增益 O(N) 每候选。
    返回选中的物品索引（按选择顺序 = 重要性排序）。
    """
    N = K.shape[0]
    top_k = min(top_k, N)
    selected = []
    # Cholesky 增量：ci = K[S, i] - L @ L[i, S]^T 的残差范数
    L = np.zeros((top_k, N))
    di = np.diag(K).copy()                                  # 边际增益缓存

    for _ in range(top_k):
        best = int(np.argmax(di))
        if di[best] <= 0:                                   # 无正增益，提前停
            break
        selected.append(best)
        k = len(selected) - 1
        if k == 0:
            L[0, best] = np.sqrt(max(di[best], 1e-12))
        else:
            e = L[:k, best]
            L[k, best] = np.sqrt(max(di[best] - e @ e, 1e-12))
        # 更新所有未选物品的边际增益（Schur 补增量）
        not_sel = ~np.isin(np.arange(N), selected)
        if not_sel.any():
            Lkb = L[k, selected]                            # 已选物品的第 k 行
            # ci = (K[best, j] - L[:k, j]·L[:k, best]) / L[k, best]
            c = (K[best, not_sel] - L[:k, not_sel].T @ L[:k, best]) / L[k, best]
            L[k, not_sel] = c
            di[not_sel] -= c ** 2
        di[selected] = -np.inf                              # 已选不再选
    return selected


def dpp_rerank(ctr_scores: np.ndarray, item_embs: np.ndarray,
               top_k=10, alpha=0.5) -> list:
    """DPP 重排接口：精排 top-N → 多样性 top-K

    M1 漏斗串联用；M4 对照实验用（与列表级生成同口径对比）。
    返回重排后的物品索引列表（原候选列表中的位置）。
    """
    K = build_kernel(ctr_scores, item_embs, alpha)
    return greedy_map(K, top_k)
