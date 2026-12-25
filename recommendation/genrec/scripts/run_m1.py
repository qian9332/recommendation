# -*- coding: utf-8 -*-
"""genrec · M1 全漏斗串联：召回 → 精排 → 重排（EXP-001 基线）

用法：cd 01-项目代码/genrec && python scripts/run_m1.py [--epochs 3]

漏斗结构（工业标准三段）：
  召回：双塔 + faiss HNSW，全库 → top-200
  精排：DIN+MMoE 教师模型，200 → top-30（CTR 打分）
  重排：DPP 贪心 MAP，30 → top-10（相关性×多样性）

产出（results/m1_baseline.json）：
  - 召回层：Recall@20/50/100（leave-one-out 全库口径，TIGER 可比）
  - 精排层：GAUC（按用户分组 AUC 加权）
  - 重排层：类目熵 / 命中率 / 与精排 top-10 的重合度
  - 每层延迟（P50/P99）——M6 投机解码的对照基线
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_GENREC = os.path.dirname(_HERE)          # scripts/ 的上级 = genrec/
sys.path.insert(0, _GENREC)

from data.beauty import prepare_beauty, leave_one_out_split  # noqa: E402
from data.dataset import InBatchNegativeSampler  # noqa: E402
from models.two_tower import (TwoTower, two_tower_loss,  # noqa: E402
                              build_faiss_index, recall)
from models.ranking import DINMMoE, ranking_loss, rerank_by_ctr  # noqa: E402
from models.dpp import dpp_rerank  # noqa: E402
from eval.metrics import recall_at_k, gauc, category_entropy  # noqa: E402

DATA_DIR = os.path.join(_GENREC, "data", "beauty")
RESULTS_DIR = os.path.join(_GENREC, "results")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------- 数据
def load_or_prepare():
    """数据已预处理则直接读 parquet，否则跑 prepare_beauty"""
    train_p = os.path.join(DATA_DIR, "train_l1o.parquet")
    if not os.path.exists(train_p):
        print("[data] 未找到预处理文件，执行 prepare_beauty ...")
        prepare_beauty()
    train = pd.read_parquet(train_p)
    val = pd.read_parquet(os.path.join(DATA_DIR, "val_l1o.parquet"))
    test = pd.read_parquet(os.path.join(DATA_DIR, "test_l1o.parquet"))
    mb = pd.read_parquet(
        os.path.join(DATA_DIR, "interactions_multibehavior.parquet"))
    n_items = int(mb["item_id"].max()) + 1          # +1：id 从 1 开始，0=padding
    return train, val, test, mb, n_items


def pad_hist(hist, max_len=50):
    """左 padding 到定长（0=pad），返回 (seq, mask)
    兼容 list / numpy array（parquet 读出是 array）"""
    hist = list(hist)[-max_len:]
    seq = [0] * (max_len - len(hist)) + hist
    mask = [0] * (max_len - len(hist)) + [1] * len(hist)
    return seq, mask


# ---------------------------------------------------------------- 召回训练
def sliding_window_samples(train_df):
    """滑窗全序列样本（EXP-001b）：每用户所有前缀 → 下一交互
    22K 用户 → ~109K 样本（近 5 倍），与 TIGER 复现 process_data 的
    train 模式一致（sequence[:i] → sequence[i]）"""
    rows = []
    for r in train_df.itertuples(index=False):
        seq = list(r.history) + [r.target]
        for i in range(1, len(seq)):
            rows.append({"history": seq[:i], "target": seq[i]})
    return rows


def train_two_tower(train_df, n_items, epochs=3, bs=256, lr=1e-3, dim=64,
                    sliding=True):
    rows = sliding_window_samples(train_df) if sliding \
        else train_df.to_dict("records")
    print(f"\n[recall] 训练双塔：{len(rows)} 样本 / {epochs} epochs"
          f"（{'滑窗' if sliding else '单样本/用户'}）")
    model = TwoTower(n_items, dim=dim).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # logQ 纠偏：训练集物品频率
    freq = pd.Series([r["target"] for r in rows]).value_counts()
    sampler = InBatchNegativeSampler(freq, n_items)

    model.train()
    for ep in range(epochs):
        np.random.shuffle(rows)
        total, n_batch = 0.0, 0
        for i in range(0, len(rows) - bs + 1, bs):
            batch = rows[i:i + bs]
            hist = [pad_hist(r["history"])[0] for r in batch]
            targets = torch.tensor([r["target"] for r in batch],
                                   device=DEVICE)
            hist_t = torch.tensor(hist, device=DEVICE)
            logits = model(hist_t, targets)              # [B, B]
            loss = two_tower_loss(logits, targets, sampler)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            n_batch += 1
        print(f"  epoch {ep}: loss={total / max(n_batch, 1):.4f}")
    return model


# ---------------------------------------------------------------- 精排训练
def train_ranking(train_df, mb, n_items, recall_model, index,
                  epochs=2, bs=256, lr=1e-3, dim=64, n_neg=5):
    """精排样本（EXP-001e 隐式口径，根因修复）：
    - 正样本：真实下一交互（用户实际行为，天然有判别力）
    - 负样本：召回 top-50 难负 + 随机易负 1:1 混合
    - CTR 标签：next-item 隐式口径（正=1，负=0）——EXP-001d 破案：
      rating≥4 在 Beauty 无判别力（随机物品 79% 也是「正」），高分是
      物品属性不是用户偏好。隐式口径与召回 next-item 目标同构，
      教师学到的目标感知能力才能蒸馏给 HSTU 学生（M3 叙事更干净）
    - 评分辅助任务保留（rating 回归仍是有效多行为信号，只是不做 CTR 监督）
    """
    print(f"\n[rank] 训练 DIN+MMoE：{epochs} epochs（隐式 next-item 口径）")
    model = DINMMoE(n_items, dim=dim).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # 评分查找表（辅助任务用：rating 回归，不做 CTR 监督）
    rating_map = dict(zip(mb["item_id"], mb["rating"]))
    all_items = np.arange(1, n_items)

    rows = train_df.to_dict("records")
    model.train()
    for ep in range(epochs):
        np.random.shuffle(rows)
        total, n_batch = 0.0, 0
        for i in range(0, len(rows) - bs + 1, bs):
            batch = rows[i:i + bs]
            hists, masks, cand_ids, ctr_labels, ratings = [], [], [], [], []
            for r in batch:
                seq, mask = pad_hist(r["history"])
                target = r["target"]
                # 难负样本：召回 top-50 内非 target（前 n_neg//2 个）
                cands = recall(index, recall_model,
                               torch.tensor(seq, device=DEVICE), top_k=50)
                hard_negs = [c for c in cands if c != target][:n_neg // 2]
                # 易负样本：随机物品（n_neg - len(hard_negs) 个）
                n_easy = n_neg - len(hard_negs)
                easy_negs = np.random.choice(all_items, n_easy,
                                             replace=False).tolist()
                for c in [target] + hard_negs + easy_negs:
                    hists.append(seq)
                    masks.append(mask)
                    cand_ids.append(c)
                    ctr_labels.append(1.0 if c == target else 0.0)
                    ratings.append(rating_map.get(c, 3.0))
            if not cand_ids:
                continue
            ctr_logits, rating_preds = model(
                torch.tensor(hists, device=DEVICE),
                torch.tensor(masks, device=DEVICE),
                torch.tensor(cand_ids, device=DEVICE))
            loss = ranking_loss(ctr_logits, rating_preds,
                                torch.tensor(ctr_labels, device=DEVICE),
                                torch.tensor(ratings, device=DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            n_batch += 1
        print(f"  epoch {ep}: loss={total / max(n_batch, 1):.4f}")
    return model


# ---------------------------------------------------------------- 评估
@torch.no_grad()
def eval_funnel(test_df, mb, n_items, tt_model, index, rank_model,
                k_recall=(10, 20, 50, 100), n_cand=200, n_rank=30,
                n_final=10):
    """全漏斗评估：每层指标 + 每层延迟"""
    print(f"\n[eval] 全漏斗评估：{len(test_df)} 测试用户")
    tt_model.eval()
    rank_model.eval()

    # 类目查找表（多样性指标用）
    meta_p = os.path.join(DATA_DIR, "item_meta.parquet")
    item_cat = {}
    if os.path.exists(meta_p):
        meta = pd.read_parquet(meta_p)
        item_cat = dict(zip(meta["item_id"], meta["categories"]))

    # 召回层：Recall@K（全库口径）+ 命中排名分布（EXP-001c 诊断）
    def recall_fn(history):
        seq, _ = pad_hist(history)
        return recall(index, tt_model,
                      torch.tensor(seq, device=DEVICE), top_k=max(k_recall))

    rec_metrics, rank_dist = recall_at_k(
        recall_fn, _TestAdapter(test_df), k_list=k_recall,
        return_rank_dist=True)
    if rank_dist:
        rd = np.array(rank_dist)
        print(f"  [诊断] 命中排名分布：p25={np.percentile(rd, 25):.0f} "
              f"p50={np.percentile(rd, 50):.0f} p75={np.percentile(rd, 75):.0f} "
              f"max={rd.max()}（若 p75<20 → 检索分布过尖；分散 → 正常）")
        rec_metrics["hit_rank_p50"] = float(np.percentile(rd, 50))

    # 精排 + 重排层：逐用户跑漏斗
    latencies = {"recall": [], "rank": [], "rerank": []}
    gauc_preds, gauc_labels, gauc_users = [], [], []
    entropies, hits, overlaps = [], [], []
    rank_hits, recall_hits = [], []             # EXP-001f：逐层命中率
    all_items_eval = np.arange(1, n_items)      # GAUC 全库均匀负采样池

    for row in test_df.itertuples(index=False):
        seq, mask = pad_hist(row.history)
        hist_t = torch.tensor([seq], device=DEVICE)
        mask_t = torch.tensor([mask], device=DEVICE)

        # 召回
        t0 = time.time()
        cands = recall(index, tt_model,
                       torch.tensor(seq, device=DEVICE), top_k=n_cand)
        latencies["recall"].append((time.time() - t0) * 1000)

        # 精排：候选打分（CTR）
        t0 = time.time()
        cand_t = torch.tensor(cands, device=DEVICE)
        hist_rep = hist_t.expand(len(cands), -1)
        mask_rep = mask_t.expand(len(cands), -1)
        ctr_logits, _ = rank_model(hist_rep, mask_rep, cand_t)
        ctr_scores = torch.sigmoid(ctr_logits).cpu().numpy()
        order = np.argsort(-ctr_scores)[:n_rank]
        top_rank = [cands[i] for i in order]
        latencies["rank"].append((time.time() - t0) * 1000)
        # 精排层命中率（EXP-001f：漏斗逐层 hit@10 对比——精排价值的直接度量）
        rank_hits.append(1.0 if row.target in top_rank[:10] else 0.0)
        recall_hits.append(1.0 if row.target in cands[:10] else 0.0)

        # GAUC 累积（EXP-001d 工业口径：正样本=真实下一交互 + 全库均匀负样本
        # ——与训练的混合负采样分布对齐，修复旧版「负样本=召回 top-200 全难负」
        # 与训练分布不匹配导致的 GAUC 失真）
        gauc_cands = list(cands[:20]) + [row.target] + \
            np.random.choice(all_items_eval, 20, replace=False).tolist()
        gauc_cands = list(dict.fromkeys(gauc_cands))   # 去重保序
        gc_t = torch.tensor(gauc_cands, device=DEVICE)
        gh_rep = hist_t.expand(len(gauc_cands), -1)
        gm_rep = mask_t.expand(len(gauc_cands), -1)
        gc_logits, _ = rank_model(gh_rep, gm_rep, gc_t)
        gc_scores = torch.sigmoid(gc_logits).cpu().numpy()
        for c, s in zip(gauc_cands, gc_scores):
            gauc_preds.append(float(s))
            gauc_labels.append(1.0 if c == row.target else 0.0)
            gauc_users.append(row.user)

        # 重排：DPP
        t0 = time.time()
        emb = tt_model.item_emb(torch.tensor(top_rank,
                                              device=DEVICE)).cpu().numpy()
        sel = dpp_rerank(ctr_scores[order], emb, top_k=n_final)
        final = [top_rank[i] for i in sel]
        latencies["rerank"].append((time.time() - t0) * 1000)

        # 重排层指标
        if item_cat and all(i in item_cat for i in final):
            entropies.append(category_entropy(final, item_cat))
        hits.append(1.0 if row.target in final else 0.0)
        overlaps.append(len(set(final) & set(top_rank[:n_final])) / n_final)

    return {
        "recall": rec_metrics,
        "gauc": gauc(gauc_preds, gauc_labels, gauc_users),
        "funnel_hit@10": {                     # EXP-001f：逐层命中率对比
            "recall_top10": float(np.mean(recall_hits)),
            "rank_top10": float(np.mean(rank_hits)),
            "dpp_top10": float(np.mean(hits)),
        },
        "rerank": {
            "category_entropy": float(np.mean(entropies)) if entropies else None,
            "hit_rate@10": float(np.mean(hits)),
            "overlap_with_rank_top10": float(np.mean(overlaps)),
        },
        "latency_ms": {
            k: {"p50": float(np.percentile(v, 50)),
                "p99": float(np.percentile(v, 99))}
            for k, v in latencies.items()
        },
    }


class _TestAdapter:
    """把 l1o parquet 适配成 recall_at_k 需要的 build_samples 接口"""

    def __init__(self, df):
        self.df = df

    def build_samples(self, phase):
        for row in self.df.itertuples(index=False):
            yield {"user": row.user, "history": row.history,
                   "target": row.target}


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)      # EXP-001b：3→15
    ap.add_argument("--rank-epochs", type=int, default=5)  # 2→5
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--no-sliding", action="store_true",
                    help="退回单样本/用户模式（EXP-001 首跑口径）")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    train, val, test, mb, n_items = load_or_prepare()
    print(f"[data] {n_items - 1} items / train {len(train)} / "
          f"val {len(val)} / test {len(test)}")

    # 1. 召回
    tt_model = train_two_tower(train, n_items, epochs=args.epochs,
                               dim=args.dim, sliding=not args.no_sliding)
    index = build_faiss_index(tt_model, n_items)

    # 2. 精排
    rank_model = train_ranking(train, mb, n_items, tt_model, index,
                               epochs=args.rank_epochs, dim=args.dim)

    # 3. 全漏斗评估
    metrics = eval_funnel(test, mb, n_items, tt_model, index, rank_model)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "m1_baseline.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\n[done] 指标已写入 {out}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
