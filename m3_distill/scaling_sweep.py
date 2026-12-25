# -*- coding: utf-8 -*-
"""genrec · M3 Scaling 扫描（05-代码开发/m3_distill/）

4 模型尺寸 × 3 数据规模 × 3 seeds = 36 次训练（正文第 7 章 / PPT 第 21-22 页）：
  验证 HSTU scaling law 的中小数据段边界——
  ① 数据不足时盲目加大模型过拟合（10% 数据 L 反而低于 XS）
  ② 最优尺寸随数据增长右移（10%→S，50%→M，100%→L）
  ③ 蒸馏可部分替代数据（小数据+大模型+蒸馏从过拟合变可用）

产出：results/scaling.csv → 画曲线（log 横轴 + 3 seeds 误差带 + 最优点标注）
对应文档：M3 笔记 §2 / 项目公式全解.md §3.2
"""
import itertools
import json
import os

# ── 实验网格（正文第 7 章）───────────────────────────────────────────────
MODEL_SIZES = {
    #  name  参数量   dim / layers
    "XS": dict(dim=128, n_layers=4),
    "S":  dict(dim=256, n_layers=8),
    "M":  dict(dim=512, n_layers=12),
    "L":  dict(dim=1024, n_layers=16),   # 工业版此处换 Sparse MoE top-2
}
DATA_FRACTIONS = [0.1, 0.5, 1.0]         # Beauty 的 10% / 50% / 100%
SEEDS = [42, 43, 44]

GRID = [
    dict(model=m, data=d, seed=s)
    for m, d, s in itertools.product(MODEL_SIZES, DATA_FRACTIONS, SEEDS)
]                                        # 4×3×3 = 36 个实验点


def run_one(model_name, data_frac, seed, train_fn, eval_fn):
    """单次训练+评估（train_fn/eval_fn 由调用方注入——复用 run_m2 的管线）

    控制变量纪律：训练策略（M3 最优）/序列长度/评估口径全部固定，
    只变 模型尺寸 × 数据规模 × seed。
    """
    import torch
    torch.manual_seed(seed)
    cfg = MODEL_SIZES[model_name]
    metrics = train_fn(model_cfg=cfg, data_frac=data_frac, seed=seed)
    return {"model": model_name, "data": data_frac, "seed": seed,
            **metrics}


def sweep(train_fn, eval_fn, out_path="results/scaling.csv"):
    """全网格扫描 → CSV（每点 3 seeds，报告均值±标准差）"""
    rows = []
    for cfg in GRID:
        r = run_one(cfg["model"], cfg["data"], cfg["seed"],
                    train_fn, eval_fn)
        rows.append(r)
        print(f"[scaling] {r['model']} data={r['data']} "
              f"seed={r['seed']} → {r}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    keys = rows[0].keys()
    with open(out_path, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r.values()) + "\n")
    return rows


def summarize(rows):
    """聚合：每 (model, data) 组的均值±标准差 + 最优尺寸判定

    输出三行结论（面试"数据量不够怎么办"的答案素材）：
      10% 数据最优是 S / 50% 数据 M 饱和 / 100% 数据 L 进入 scaling law 区
    """
    from collections import defaultdict
    import statistics as st
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["model"], r["data"])].append(r["recall@100"])

    table = {}
    for (m, d), vals in sorted(grouped.items()):
        table[f"{m}@{int(d*100)}%"] = {
            "mean": st.mean(vals),
            "std": st.stdev(vals) if len(vals) > 1 else 0.0,
        }

    # 每个数据规模下的最优尺寸
    best = {}
    for d in DATA_FRACTIONS:
        cands = {m: grouped[(m, d)] for m in MODEL_SIZES if (m, d) in grouped}
        if cands:
            best[f"{int(d*100)}%"] = max(
                cands, key=lambda m: st.mean(cands[m]))
    return {"table": table, "best_size_per_data": best}


if __name__ == "__main__":
    # 占位入口：train_fn/eval_fn 接 run_m2 管线后启用
    print(f"实验网格：{len(GRID)} 个点（4 尺寸 × 3 数据 × 3 seeds）")
    print(json.dumps({k: v for k, v in MODEL_SIZES.items()}, indent=2))
