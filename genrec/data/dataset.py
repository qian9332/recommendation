# -*- coding: utf-8 -*-
"""genrec · 数据管道（M1）
时间切分防穿越 + logQ 纠偏负采样 + next-item 统一样本范式
对应正文第 1 章。一套管道服务三种模型：双塔 / HSTU / 评估。
"""
import math
import numpy as np
import pandas as pd
import torch


class RecDataset:
    """时间切分数据集（80/10/10，严禁随机切分）"""

    def __init__(self, interactions: pd.DataFrame, val_days=14):
        # interactions: [user_id, item_id, ts, rating, ...]
        interactions = interactions.sort_values("ts")
        split_day = interactions["ts"].quantile(0.8)
        end_day = interactions["ts"].max()
        self.train = interactions[interactions.ts < split_day]
        self.val = interactions[
            (interactions.ts >= split_day)
            & (interactions.ts < min(split_day + val_days * 86400, end_day))
        ]
        self.test = interactions[
            interactions.ts >= min(split_day + val_days * 86400, end_day)
        ]
        # 物品频率（logQ 用，训练集统计）
        self.item_freq = self.train["item_id"].value_counts()

    def build_samples(self, phase="train", rating_threshold=4.0):
        """next-item 范式：每用户历史 → 预测下一交互（生成器，惰性求值）"""
        df = getattr(self, phase)
        for user, group in df.groupby("user_id"):
            items = group.sort_values("ts")["item_id"].tolist()
            ratings = group.sort_values("ts")["rating"].tolist()
            for i in range(1, len(items)):
                yield {
                    "user": user,
                    "history": items[:i],
                    "target": items[i],
                    # 评分 <4 视为弱负反馈（MovieLens 无曝光日志的近似，报告需声明）
                    "is_positive": ratings[i] >= rating_threshold,
                }


class InBatchNegativeSampler:
    """in-batch 负采样 + logQ 纠偏（Yi et al., RecSys 2019）

    batch 内物品出现概率 ∝ 热度 q_i → logit 减 log q_i
    （softmax 内 exp(logit)：logit 空间减 log q ≡ 概率空间除 q，数值更稳）
    """

    def __init__(self, item_freq: pd.Series, n_items: int):
        freq = np.zeros(n_items)
        freq[item_freq.index.values] = item_freq.values
        self.log_q = torch.tensor(
            np.log(np.maximum(freq, 1.0)), dtype=torch.float32)

    def corrected_logits(self, logits: torch.Tensor,
                         batch_item_ids: torch.Tensor) -> torch.Tensor:
        """logits: [B, B]（batch 内两两打分）
        batch_item_ids: [B]（batch 内目标物品）
        对每个负样本列减去该物品的 log 热度（广播到所有行）"""
        log_q = self.log_q.to(logits.device)           # 设备自适应（CPU/MPS/GPU）
        correction = log_q[batch_item_ids]             # [B]
        return logits - correction.unsqueeze(0)        # [B, B]


def data_report(interactions: pd.DataFrame, save_dir="results/"):
    """数据统计报告（第 15 章 ablation 报告的第一张图）
    - 用户/物品活跃度分布（长尾曲线）
    - 序列长度分布（决定 M2 最大序列长度与 M3 scaling 的数据轴）
    - 时间切分后各 phase 的样本量
    """
    import os
    os.makedirs(save_dir, exist_ok=True)
    stats = {
        "n_users": interactions.user_id.nunique(),
        "n_items": interactions.item_id.nunique(),
        "n_events": len(interactions),
        "user_activity_gini": _gini(
            interactions.user_id.value_counts().values),
        "item_popularity_gini": _gini(
            interactions.item_id.value_counts().values),
        "seq_len_mean": interactions.groupby("user_id").size().mean(),
        "seq_len_p90": interactions.groupby("user_id").size().quantile(0.9),
    }
    pd.Series(stats).to_csv(save_dir + "data_stats.csv")
    return stats


def _gini(x):
    """基尼系数（长尾度量）"""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return (2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())
