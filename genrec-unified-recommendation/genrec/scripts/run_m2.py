# -*- coding: utf-8 -*-
"""genrec · M2-2 HSTU 主干训练：语义 ID + next-token 预训练

用法：cd 01-项目代码/genrec && python scripts/run_m2.py [--epochs 10]

与 M1 召回同口径对比（EXP-002b）：
  - 数据：同一 leave-one-out 切分（train_l1o / test_l1o）
  - 评估：Recall@10/20/50/100 全库口径（与 M1 双塔完全一致）
  - HSTU 生成：自回归生成 3 个语义 token → 语义 ID 匹配物品 → top-K

序列构造（TIGER 范式）：
  用户历史 [i1..in] → 语义 ID 展开 [t1(i1) t2(i1) t3(i1) t1(i2) ...]
  next-token 预测：每个位置预测下一个语义 token
  生成时：最后位置的隐状态 → 逐 token 生成 3 个 → 匹配最近语义 ID

多行为 token（M2 后半，本脚本先跑纯语义 ID 基线）：
  rating_token / dt_token 拼接进序列——等纯语义 ID 版本跑通后加。
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_GENREC = os.path.dirname(_HERE)
sys.path.insert(0, _GENREC)

from models.hstu import HSTU, hstu_loss  # noqa: E402
from eval.metrics import recall_at_k  # noqa: E402

DATA_DIR = os.path.join(_GENREC, "data", "beauty")
RESULTS_DIR = os.path.join(_GENREC, "results")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

K_TOKENS = 3                    # 语义 ID 层数（与 semantic_id.py 一致）
VOCAB = 256 * K_TOKENS + 1      # 768 语义 token + 1 padding(0)


def load_data():
    train = pd.read_parquet(os.path.join(DATA_DIR, "train_l1o.parquet"))
    test = pd.read_parquet(os.path.join(DATA_DIR, "test_l1o.parquet"))
    sem_ids = np.load(os.path.join(DATA_DIR, "semantic_ids.npy"))
    return train, test, sem_ids


def item_seq_to_token_seq(items, sem_ids, max_items=50, mb_tokens=None):
    """物品序列 → 语义 token 序列（每物品展开 K 个 token，+1 偏移避开 0=pad）

    [i1, i2] → [t1(i1)+1, t2(i1)+1, t3(i1)+1, t1(i2)+1, ...]
    多行为模式（mb_tokens 提供）：每物品后接行为 token（rating+dt），
    与 HSTU 论文「动作类型+时间戳」token 化对齐（arXiv:2402.17152 §3.1）：
      [t1 t2 t3 | r d | t1 t2 t3 | r d | ...]
    行为 token 编号：768+rating(1-5) → 769-773；773+dt(0-3) → 774-777
    """
    items = list(items)[-max_items:]
    toks = []
    for i in items:
        toks.extend((sem_ids[i] + 1).tolist())     # +1：0 留给 padding
        if mb_tokens is not None and i in mb_tokens:
            r_tok, d_tok = mb_tokens[i]
            toks.append(768 + r_tok)               # rating: 769-773
            toks.append(773 + d_tok)               # dt: 774-777
    return toks


def build_mb_token_map():
    """多行为 token 查找表：item_id → (rating_token, dt_token)

    数据源：interactions_multibehavior.parquet（M1-1 已就绪）。
    同一物品多次交互取最后一次（最近行为更能代表当前状态）。
    """
    mb = pd.read_parquet(os.path.join(DATA_DIR,
                                       "interactions_multibehavior.parquet"))
    mb = mb.sort_values("ts").drop_duplicates("item_id", keep="last")
    return dict(zip(mb["item_id"],
                    zip(mb["rating_token"], mb["dt_token"])))


def build_train_samples(train, sem_ids, max_items=50, mb_tokens=None):
    """滑窗样本：每用户全前缀 → 下一物品的语义 token 序列

    与 M1 双塔的 sliding_window_samples 同构（保证可比）。
    性能修复（坑 12）：旧版每个滑窗位置重新调 item_seq_to_token_seq
    （O(n²) 重复计算，多行为查表下 3.5 小时无输出）；新版每用户只做
    一次完整 token 化，滑窗位置直接切片复用——O(n)。
    """
    samples = []
    for r in train.itertuples(index=False):
        seq = list(r.history) + [r.target]
        if not seq:
            continue
        # 每用户一次完整 token 化（含多行为 token）
        full_toks = item_seq_to_token_seq(seq, sem_ids, max_items,
                                          mb_tokens)
        # 滑窗切片：位置 i 的前缀 = full_toks 的对应切片
        # 每物品 K 个语义 token（+多行为 2 个），步长 = K 或 K+2
        step = K_TOKENS + (2 if mb_tokens is not None else 0)
        for end in range(step, len(full_toks) + 1, step):
            toks = full_toks[:end]
            if len(toks) >= 2:
                samples.append(toks)
    return samples


def pad_tokens(toks_batch, max_len=150):
    """右 padding（decoder 训练，左历史右预测）"""
    out, mask = [], []
    for t in toks_batch:
        t = t[-max_len:]
        out.append(t + [0] * (max_len - len(t)))
        mask.append([1] * len(t) + [0] * (max_len - len(t)))
    return out, mask


def train_hstu(samples, epochs=10, bs=64, lr=1e-3, dim=128, n_layers=4,
               seed=42, vocab=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    vocab = vocab or VOCAB
    model = HSTU(vocab=vocab, dim=dim, n_layers=n_layers).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"\n[hstu] 训练：{len(samples)} 序列 / {epochs} epochs / "
          f"dim={dim} layers={n_layers} vocab={VOCAB}")
    for ep in range(epochs):
        np.random.shuffle(samples)
        total, n_b = 0.0, 0
        for i in range(0, len(samples) - bs + 1, bs):
            batch = samples[i:i + bs]
            toks, _ = pad_tokens(batch)
            toks_t = torch.tensor(toks, device=DEVICE)
            logits = model(toks_t)
            loss = hstu_loss(logits, toks_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            n_b += 1
        print(f"  epoch {ep}: loss={total / max(n_b, 1):.4f}")
    return model


@torch.no_grad()
@torch.no_grad()
def generate_semantic_id(model, history_toks, sem_ids, top_k=100,
                         beam_width=20):
    """Beam search 生成语义 ID → 匹配物品 → top-K（TIGER 标准做法）

    首版贪心（top-1）的教训（EXP-002b bug 审计）：只生成 1 个 3-token
    组合，top-100 候选几乎全靠第 1 token 前缀匹配（平均仅 47 个物品）——
    第 2、3 层 token 的区分度完全浪费，Recall 被砍到 1/8。
    Beam search：第 1 层保留 top-B，逐层展开，B×B 组合按累积 log 概率
    排序——3 层 token 的层级区分度全部用上。
    """
    model.eval()
    toks, _ = pad_tokens([history_toks])
    x = torch.tensor(toks, device=DEVICE)

    # beam：[(累积 logprob, token 序列)]，初始为空前缀
    beams = [(0.0, [])]
    for k in range(K_TOKENS):
        lo, hi = k * 256 + 1, (k + 1) * 256    # 第 k 层 token 范围（+1 偏移）
        new_beams = []
        for score, seq in beams:
            # 拼接当前前缀再前向（无 KV cache 的简化实现）
            xi = torch.cat([x, torch.tensor([seq], device=DEVICE)],
                           dim=1) if seq else x
            logits = model(xi)[:, -1, :]       # [1, V]
            logp = torch.log_softmax(logits, dim=-1)[0, lo:hi + 1]
            top_lp, top_idx = logp.topk(beam_width)
            for lp, idx in zip(top_lp.tolist(), top_idx.tolist()):
                new_beams.append((score + lp, seq + [lo + idx]))
        # 保留累积概率最高的 B 个
        new_beams.sort(key=lambda b: -b[0])
        beams = new_beams[:beam_width]

    # 匹配：beam 的 3-token 组合 → 精确匹配物品，按累积概率排序
    sem = sem_ids[1:]
    cands = []
    for score, seq in beams:
        gen_ids = np.array([t - 1 for t in seq])
        exact = np.where((sem == gen_ids).all(axis=1))[0] + 1
        cands.extend(exact.tolist())
        if len(cands) >= top_k:
            break
    # 不够 top_k 时用 beam 前缀扩展（第 2 层前缀）
    if len(cands) < top_k:
        for score, seq in beams:
            gen2 = np.array([t - 1 for t in seq[:2]])
            p2 = np.where((sem[:, :2] == gen2).all(axis=1))[0] + 1
            cands.extend(p2.tolist())
            if len(cands) >= top_k:
                break
    return list(dict.fromkeys(cands))[:top_k]

@torch.no_grad()
def eval_hstu(model, test, sem_ids, k_list=(10, 20, 50, 100),
              mb_tokens=None):
    """与 M1 双塔完全同口径：Recall@K 全库 leave-one-out"""
    hits = defaultdict(list)
    rank_dist = []
    for row in test.itertuples(index=False):
        hist_toks = item_seq_to_token_seq(row.history, sem_ids,
                                          mb_tokens=mb_tokens)
        rec = generate_semantic_id(model, hist_toks, sem_ids,
                                   top_k=max(k_list))
        for k in k_list:
            hits[k].append(1 if row.target in rec[:k] else 0)
        if row.target in rec:
            rank_dist.append(rec.index(row.target) + 1)
    result = {k: float(np.mean(v)) for k, v in hits.items()}
    if rank_dist:
        rd = np.array(rank_dist)
        print(f"  [诊断] 命中排名：p50={np.percentile(rd, 50):.0f} "
              f"max={rd.max()}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--mb", action="store_true",
                    help="接入多行为 token（rating+dt，HSTU 论文核心）")
    args = ap.parse_args()

    train, test, sem_ids = load_data()
    print(f"[data] train {len(train)} / test {len(test)} / "
          f"语义 ID {sem_ids.shape}")

    mb_tokens = build_mb_token_map() if args.mb else None
    vocab = 778 if args.mb else VOCAB          # +10 行为 token（769-777）
    samples = build_train_samples(train, sem_ids, mb_tokens=mb_tokens)
    print(f"[samples] 滑窗 token 序列 {len(samples)} 条"
          f"（{'含多行为 token' if args.mb else '纯语义 ID'}）")

    model = train_hstu(samples, epochs=args.epochs, dim=args.dim,
                       n_layers=args.layers, vocab=vocab)

    print("\n[eval] HSTU 生成式召回（与 M1 双塔同口径）")
    metrics = eval_hstu(model, test, sem_ids, mb_tokens=mb_tokens)

    # M1 基线对照（EXP-001f 数字）
    m1 = {"10": 0.0102, "20": 0.0154, "50": 0.0311, "100": 0.0529}
    print("\n[对比] HSTU vs 双塔（M1 基线）")
    for k in (10, 20, 50, 100):
        h, b = metrics.get(k, 0), m1[str(k)]
        print(f"  Recall@{k}: HSTU={h:.4f} vs 双塔={b:.4f} "
              f"({'✅ +%.1f%%' % ((h - b) / b * 100) if h > b else '❌ %.1f%%' % ((h - b) / b * 100)})")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "m2_hstu.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"hstu_recall": metrics, "m1_baseline": m1},
                  f, ensure_ascii=False, indent=2)
    print(f"\n[done] → {out}")


if __name__ == "__main__":
    from collections import defaultdict
    main()
