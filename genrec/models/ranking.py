# -*- coding: utf-8 -*-
"""genrec · 精排教师：DIN + MMoE（M1-2，D-104）

三重角色：M1 基线漏斗的精排层 / M3 蒸馏的教师 / M5 reward 模拟器的 CTR 头。

DIN（Deep Interest Network, KDD 2018, arXiv:1706.06978）：
  候选物品作为 query 对用户历史做 attention pooling——「目标注意力」。
  与 HSTU 的因果自注意力形成方法论对照（教师：目标感知；学生：因果生成），
  这是 M3 蒸馏叙事的核心：把教师的目标感知能力注入生成式学生。

MMoE（Multi-gate Mixture-of-Experts, KDD 2018）：
  共享专家层 + 每任务独立 gate。本项目双任务：
  - ctr：点击（rating≥4 二分类，D-103 弱正反馈口径）
  - rating：评分回归（辅助任务，多行为信号）
  多任务让教师同时教学生两个头（M3 蒸馏双 logit）。

蒸馏接口（M3 使用）：
  teacher_logits(user_hist, cand_items) -> (ctr_logits, rating_preds)
  学生 HSTU 对同一批 (user_hist, cand) 的 next-item 分布与教师 ctr_logits 做 KL。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DINAttention(nn.Module):
    """DIN 目标注意力：候选 query × 历史 keys → 注意力加权历史

    注意力打分网络（论文 §3.2）：out = MLP(concat(q, k, q-k, q*k)) → 逐历史打分
    （不用点积：论文实验证明显式交互项 q-k、q*k 对稀疏推荐数据更有效）
    """

    def __init__(self, dim, hidden=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim * 4, hidden), nn.PReLU(),
            nn.Linear(hidden, 1, bias=False))

    def forward(self, query, keys, mask):
        """query: [B, d]  候选物品
        keys:   [B, L, d]  历史物品
        mask:   [B, L]  1=有效历史
        return: [B, d]  注意力加权历史（用户兴趣表示）"""
        B, L, d = keys.shape
        q = query.unsqueeze(1).expand(B, L, d)              # [B, L, d]
        att_in = torch.cat([q, keys, q - keys, q * keys], dim=-1)
        scores = self.mlp(att_in).squeeze(-1)               # [B, L]
        scores = scores.masked_fill(mask == 0, -1e9)
        weights = torch.softmax(scores, dim=1)              # [B, L]
        return (weights.unsqueeze(-1) * keys).sum(dim=1)    # [B, d]


class MMoE(nn.Module):
    """多专家 + 每任务独立 gate（KDD 2018）

    gate = softmax(W_g · input)（输入=用户兴趣表示）
    expert_out = Σ gate_i · expert_i(input)
    """

    def __init__(self, dim, n_experts=4, n_tasks=2, hidden=128):
        super().__init__()
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(),
                          nn.Linear(hidden, dim)) for _ in range(n_experts)])
        self.gates = nn.ModuleList([
            nn.Linear(dim, n_experts) for _ in range(n_tasks)])

    def forward(self, x):
        """x: [B, d] → 每任务一个输出 [n_tasks][B, d]"""
        expert_outs = torch.stack([e(x) for e in self.experts], dim=1)  # [B, E, d]
        outs = []
        for gate in self.gates:
            g = torch.softmax(gate(x), dim=-1).unsqueeze(-1)            # [B, E, 1]
            outs.append((g * expert_outs).sum(dim=1))                   # [B, d]
        return outs


class DINMMoE(nn.Module):
    """精排教师：DIN 兴趣提取 + MMoE 多任务头

    forward(user_hist, hist_mask, cand_items) -> (ctr_logits, rating_preds)
      ctr_logits:   [B]  点击 logit（M3 蒸馏目标 / M5 reward CTR 头）
      rating_preds: [B]  评分预测（辅助任务）
    """

    def __init__(self, n_items, dim=64, n_experts=4):
        super().__init__()
        self.item_emb = nn.Embedding(n_items, dim, padding_idx=0)
        self.attention = DINAttention(dim)
        self.mmoe = MMoE(dim, n_experts=n_experts, n_tasks=2)
        self.ctr_head = nn.Linear(dim, 1)
        self.rating_head = nn.Linear(dim, 1)

    def forward(self, user_hist, hist_mask, cand_items):
        """user_hist: [B, L]（0=padding）  hist_mask: [B, L]  cand_items: [B]"""
        keys = self.item_emb(user_hist)                    # [B, L, d]
        query = self.item_emb(cand_items)                  # [B, d]
        interest = self.attention(query, keys, hist_mask)  # [B, d]
        task_outs = self.mmoe(interest)                    # 2 × [B, d]
        ctr_logits = self.ctr_head(task_outs[0]).squeeze(-1)      # [B]
        rating_preds = self.rating_head(task_outs[1]).squeeze(-1)  # [B]
        return ctr_logits, rating_preds


def ranking_loss(ctr_logits, rating_preds, ctr_labels, ratings,
                 ctr_weight=1.0, rating_weight=0.3):
    """多任务损失：CTR BCE + 评分 MSE（加权）

    rating_weight=0.3：辅助任务权重低于主任务（工业惯例主任务 1.0），
    防止评分回归主导梯度——M1 消融可扫描该权重。
    """
    loss_ctr = F.binary_cross_entropy_with_logits(ctr_logits, ctr_labels)
    loss_rating = F.mse_loss(rating_preds, ratings)
    return ctr_weight * loss_ctr + rating_weight * loss_rating


@torch.no_grad()
def rerank_by_ctr(model, user_hist, hist_mask, cand_items, top_k=10):
    """精排打分接口：候选列表 → CTR 排序 top-K

    M1 漏斗串联用（召回 top-200 → 精排 top-10）；
    M4 对照实验用（逐条独立打分 vs 列表级生成的对比基线）。
    cand_items: [N] 候选物品 → 返回 (top_k 物品, top_k ctr 分数)
    """
    model.eval()
    N = cand_items.size(0)
    hist = user_hist.unsqueeze(0).expand(N, -1)            # [N, L]
    mask = hist_mask.unsqueeze(0).expand(N, -1)            # [N, L]
    ctr, _ = model(hist, mask, cand_items)                 # [N]
    scores, idx = ctr.topk(top_k)
    return cand_items[idx], scores
