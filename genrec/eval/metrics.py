# -*- coding: utf-8 -*-
"""genrec · 指标口径（全项目唯一实现——ablation 可比的生命线）
对应正文第 2.5 节：所有模型引用同一份实现，口径漂移是 ablation 失效的头号原因。
"""
import numpy as np
from collections import defaultdict


def recall_at_k(model_recall_fn, dataset, k_list=(10, 20, 50, 100),
                return_rank_dist=False):
    """对每个测试用户：历史 → 模型 top-K → 是否命中下一个交互
    model_recall_fn(history) -> 物品 id 列表（双塔/HSTU 统一接口）
    return_rank_dist=True 时额外返回命中物品在 top-max(k) 中的排名分布
    （EXP-001c 诊断：区分「检索分布过尖」vs「评估口径问题」）"""
    hits = defaultdict(list)
    rank_dist = []                       # 命中物品的排名（1-based）
    n = 0
    for sample in dataset.build_samples("test"):
        rec = model_recall_fn(sample["history"])
        rec_list = rec[: max(k_list)]
        for k in k_list:
            hits[k].append(1 if sample["target"] in rec_list[:k] else 0)
        if sample["target"] in rec_list:
            rank_dist.append(rec_list.index(sample["target"]) + 1)
        n += 1
    result = {k: float(np.mean(v)) for k, v in hits.items()}
    if return_rank_dist:
        return result, rank_dist
    return result


def gauc(preds, labels, users):
    """按用户分组算 AUC 再加权平均（权重 = 用户样本数）"""
    from sklearn.metrics import roc_auc_score
    groups = defaultdict(lambda: ([], []))
    for p, y, u in zip(preds, labels, users):
        groups[u][0].append(p)
        groups[u][1].append(y)
    total, weighted = 0, 0.0
    for u, (ps, ys) in groups.items():
        if len(set(ys)) < 2:          # 单标签用户跳过
            continue
        weighted += len(ps) * roc_auc_score(ys, ps)
        total += len(ps)
    return weighted / max(total, 1)


def category_entropy(items, item_category):
    """列表类目熵（多样性指标，M4/M5/M6 复用）"""
    from math import log2
    cats = [item_category[i] for i in items]
    counts = defaultdict(int)
    for c in cats:
        counts[c] += 1
    n = len(cats)
    return -sum((c / n) * log2(c / n) for c in counts.values())


def hit_rate(generated_list, ground_truth_next):
    """生成列表对真实下一交互的命中（M5 reward 的 CTR 项）"""
    return 1.0 if ground_truth_next in generated_list else 0.0


def overlap_ratio(a, b):
    """重合度（M5 reward 的 novelty 项：1 - overlap）"""
    return len(set(a) & set(b)) / max(len(set(a) | set(b)), 1)
