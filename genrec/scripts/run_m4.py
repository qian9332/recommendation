# -*- coding: utf-8 -*-
"""genrec · M4 列表级生成 + 约束解码实验（EXP-004）

用法：cd 01-项目代码/genrec && python scripts/run_m4.py [--epochs 3 --n-test 200]

五组对照（同一 HSTU，唯一变量 = 生成方式——消融可比的前提）：
  A  约束生成：constrained_beam_search（列表感知 + trie + checker 三约束）
  B  无约束生成：constrained_beam_search(checker=None)（beam=10，同 A）
  B' 无约束生成 beam=20：与 C 组 beam 对齐——B' vs C 才是干净的
     列表感知单变量对照（B vs C 混着 beam 宽度变量，审查修正）
  C  传统检索：generate_semantic_id top-30 截断 top-10（单物品生成，
     无列表感知——M2 召回口径，beam=20）
  C' 传统两阶段完整形态：C 的 top-30 → DPP 外挂重排 top-10——
     「生成即重排 vs 检索+外挂重排」叙事的对照终点

消融逻辑（变量隔离）：
  A vs B  = 业务约束净效果（同 beam=10：违反率 0% vs 事后审计，hit 代价）
  B' vs C = 列表感知净效果（同 beam=20：前 N-1 物品在上下文）
  A vs C' = 生成即重排 vs 传统两阶段完整形态（约束内生 vs 外挂 DPP）

下播模拟（D-108 缺口 1 实证，OneRec 前缀树工程 arXiv:2502.18965）：
  随机摘除 50 个非 target 物品 → A 组 trie 摘除后重新生成（banned 曝光率
  硬保证 0%）；B/C/C' 组复用主评估列表统计——口径：模拟「trie 静态部署」
  （传统模式无动态约束集能力，下播事件发生在生成之后无法感知）。
  对照点是 trie 动态 vs 静态，不是有 vs 无（B 组生成时也走 trie 剪枝）。

指标（与 M1/M2 同口径，eval/metrics.py 唯一实现）：
  hit@10（leave-one-out，target 在生成列表中）
  违反率（evaluate_violations 事后审计，三组统一口径）
  类目熵（全路径口径，与 M1 rerank.category_entropy 可比）
  延迟 P50/P99（M6 投机解码的对照基线）

微博直播业务映射（D-108，代码口径）：
  author = brand（品牌 → 主播，同主播打散：窗口 5 内最多 2）
  category = 二级类目（体裁配额 40%——一级 100% 是 Beauty 实测不可行，
    二级 6 类分布才有"有约束力但可行"的语义；微博口径：直播/图文/视频混排）
  下播 = trie.remove_item（推已下播 = 事故，直播场景约束违反代价最高）

设备：默认 CPU——MPS 死锁未解（环境踩坑手册），可复现性优先；
     --device mps 可选（死锁修复后）。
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
_GENREC = os.path.dirname(_HERE)
sys.path.insert(0, _GENREC)
sys.path.insert(0, _HERE)              # import run_m2（scripts/ 本身）

from models.constrained_decode import (  # noqa: E402
    SemanticTrie, ConstraintChecker, constrained_beam_search,
    evaluate_violations)
from models.dpp import dpp_rerank  # noqa: E402
from eval.metrics import category_entropy  # noqa: E402

DATA_DIR = os.path.join(_GENREC, "data", "beauty")
RESULTS_DIR = os.path.join(_GENREC, "results")


# ---------------------------------------------------------------- 数据
def load_all():
    train = pd.read_parquet(os.path.join(DATA_DIR, "train_l1o.parquet"))
    test = pd.read_parquet(os.path.join(DATA_DIR, "test_l1o.parquet"))
    sem_ids = np.load(os.path.join(DATA_DIR, "semantic_ids.npy"))
    meta = pd.read_parquet(os.path.join(DATA_DIR, "item_meta.parquet"))
    return train, test, sem_ids, meta


def build_constraint_meta(meta):
    """Beauty → 微博直播约束口径（D-108）

    author = brand（主播）：空 brand → NaN（缺信息 ≠ 同一主播——
      空 brand 物品互相匹配会误触发 MaxPerAuthor，checker 内 dropna）
    category = 二级类目（体裁）：一级类目 100% 是 "Beauty"（12101/12101，
      实测验证），quota=0.4 下第 2 个物品必被拦——约束不可行；
      二级类目 6 类分布（Skin Care 31.5%/Hair Care 27%/Makeup 21.6%...），
      配额才有"有约束力但可行"的语义（微博口径：直播/图文/视频混排）
    """
    m = meta[["item_id"]].copy()
    m["author"] = meta["brand"].replace("", np.nan)
    m["category"] = (meta["categories"].fillna("")
                     .str.split("/").str[1].replace("", np.nan))
    return m


# ---------------------------------------------------------------- 评估
@torch.no_grad()
def eval_group(name, gen_fn, test_rows, sem_ids, checker, item_cat,
               item_seq_to_token_seq, k=10):
    """通用评估：gen_fn(hist_toks) -> 物品列表（三组同一把尺子）

    返回 (指标 dict, 每用户生成列表)——列表供下播模拟复用（B/C 组
    零额外计算查 banned 曝光率）。
    """
    print(f"\n[eval] {name}（{len(test_rows)} 用户）")
    hits, mrrs = [], []
    viols = {"seen": [], "author": [], "category": []}
    ents, lats, lists = [], [], []
    for row in test_rows.itertuples(index=False):
        hist_toks = item_seq_to_token_seq(row.history, sem_ids)
        t0 = time.time()
        items = gen_fn(hist_toks)[:k]
        lats.append((time.time() - t0) * 1000)
        lists.append(items)
        hits.append(1.0 if row.target in items else 0.0)
        # MRR：列表级生成的"顺序也是生成的"——排位携带相关性信号
        mrrs.append(1.0 / (items.index(row.target) + 1)
                    if row.target in items else 0.0)
        v = evaluate_violations(items, checker)
        for key in viols:
            viols[key].append(v[key])
        if item_cat and items and all(i in item_cat for i in items):
            ents.append(category_entropy(items, item_cat))
    res = {
        "hit@10": float(np.mean(hits)),
        "mrr@10": float(np.mean(mrrs)),
        "violations": {key: float(np.mean(v)) for key, v in viols.items()},
        "category_entropy": float(np.mean(ents)) if ents else None,
        "latency_ms": {"p50": float(np.percentile(lats, 50)),
                       "p99": float(np.percentile(lats, 99))},
    }
    ent_s = (f"{res['category_entropy']:.3f}"
             if res["category_entropy"] is not None else "N/A")
    v = res["violations"]
    print(f"  hit@10={res['hit@10']:.4f}  mrr@10={res['mrr@10']:.4f}  "
          f"违反 seen/author/cat={v['seen']:.3f}/{v['author']:.3f}/"
          f"{v['category']:.3f}  熵={ent_s}  "
          f"P50={res['latency_ms']['p50']:.0f}ms")
    return res, lists


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3,
                    help="HSTU 训练 epochs（快速验证 3，正式数字 10+）")
    ap.add_argument("--n-test", type=int, default=200,
                    help="test 抽样用户数（全量 22K 太慢，抽样看对照结构）")
    ap.add_argument("--beam", type=int, default=10,
                    help="A/B 组 beam 宽度（C 组固定 20 与 M2 口径一致）")
    ap.add_argument("--list-len", type=int, default=10)
    ap.add_argument("--device", default="cpu",
                    help="默认 cpu（MPS 死锁未解，环境踩坑手册）")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    # ---- 数据 ----
    train, test, sem_ids, meta = load_all()
    cmeta = build_constraint_meta(meta)
    item_cat = dict(zip(meta["item_id"], meta["categories"]))  # 全路径熵（M1 口径）
    print(f"[data] train {len(train)} / test {len(test)} / "
          f"语义 ID {sem_ids.shape} / 约束元数据 {len(cmeta)}")

    rng = np.random.RandomState(42)
    idx = rng.choice(len(test), min(args.n_test, len(test)), replace=False)
    test_sub = test.iloc[idx].reset_index(drop=True)
    print(f"[sample] test 抽样 {len(test_sub)} 用户（seed=42）")

    # ---- HSTU 训练（复用 run_m2——同数据同序列构造，口径可比的生命线）----
    import run_m2
    run_m2.DEVICE = args.device        # monkey-patch：规避 MPS 死锁
    from run_m2 import (item_seq_to_token_seq,  # noqa: E402
                        build_train_samples, train_hstu,
                        generate_semantic_id)
    samples = build_train_samples(train, sem_ids)
    model = train_hstu(samples, epochs=args.epochs)

    # ---- trie + checker（约束参数：微博直播口径）----
    trie = SemanticTrie(sem_ids)
    checker = ConstraintChecker(max_per_author=2, author_window=5,
                                category_quota=0.4, item_meta=cmeta)
    print(f"[constraint] author 覆盖 {len(checker.author_of)} / "
          f"category 覆盖 {len(checker.category_of)} 物品"
          f"（缺元数据物品不参与对应约束）")

    # ---- 五组生成函数（闭包捕获 trie/checker/model）----
    def gen_a(hist_toks):
        items, _ = constrained_beam_search(
            model, hist_toks, trie, checker,
            list_len=args.list_len, beam_width=args.beam,
            device=args.device)
        return items

    def gen_b(hist_toks):
        items, _ = constrained_beam_search(
            model, hist_toks, trie, None,          # 消融：无业务约束
            list_len=args.list_len, beam_width=args.beam,
            device=args.device)
        return items

    def gen_b2(hist_toks):
        items, _ = constrained_beam_search(
            model, hist_toks, trie, None,          # beam=20 与 C 对齐
            list_len=args.list_len, beam_width=20,
            device=args.device)
        return items

    def gen_c(hist_toks):
        return generate_semantic_id(model, hist_toks, sem_ids, top_k=30)

    def gen_c2(hist_toks):
        """C' 传统两阶段完整形态：检索 top-30 → DPP 外挂重排 top-10

        DPP 核矩阵输入（dpp.py 口径）：ctr_scores = HSTU 对候选的
        生成概率（相关性），item_embs = 语义 ID 向量（多样性）。
        DPP 优化 embedding 相似度多样性，不感知业务约束——
        违反率 >0 正是「软优化 vs 硬保证」的实证点。
        """
        cands = generate_semantic_id(model, hist_toks, sem_ids, top_k=30)
        if not cands:
            return []
        # 相关性分：候选物品语义 ID 的生成 logprob（HSTU 单次前向）
        # 注意口径：sem_ids 存全局偏移 token（semantic_id.py 的
        # indices+offsets），t 已是 vocab 位置，+1 是 pad 偏移——不加层基址
        toks = hist_toks + [int(t) + 1 for t in sem_ids[cands[0]]]
        x = torch.tensor([toks], device=args.device)
        logits = model(x)[0, -1, :]
        logp = torch.log_softmax(logits, dim=-1)
        scores = []
        for c in cands:
            codes = sem_ids[c]
            lp = sum(logp[int(t) + 1].item() for t in codes)
            scores.append(lp)
        scores = np.array(scores)
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
        embs = np.array([sem_ids[c] for c in cands], dtype=np.float64)
        sel = dpp_rerank(scores, embs, top_k=args.list_len)
        return [cands[i] for i in sel]

    # ---- 主评估（A/B/B'/C/C'）----
    res_a, lists_a = eval_group(
        "A 约束生成（列表感知 + 三约束，beam=10）", gen_a, test_sub, sem_ids,
        checker, item_cat, item_seq_to_token_seq, k=args.list_len)
    res_b, lists_b = eval_group(
        "B 无约束生成（列表感知，checker=None，beam=10）", gen_b, test_sub,
        sem_ids, checker, item_cat, item_seq_to_token_seq, k=args.list_len)
    res_b2, lists_b2 = eval_group(
        "B' 无约束生成（beam=20，与 C 对齐——列表感知单变量对照）",
        gen_b2, test_sub, sem_ids, checker, item_cat,
        item_seq_to_token_seq, k=args.list_len)
    res_c, lists_c = eval_group(
        "C 传统检索（top-30 截断 top-10，无列表感知，beam=20）", gen_c,
        test_sub, sem_ids, checker, item_cat, item_seq_to_token_seq,
        k=args.list_len)
    res_c2, lists_c2 = eval_group(
        "C' 传统两阶段（检索 top-30 → DPP 外挂重排 top-10）", gen_c2,
        test_sub, sem_ids, checker, item_cat, item_seq_to_token_seq,
        k=args.list_len)

    # ---- 下播模拟（D-108 缺口 1：推已下播 = 事故）----
    print(f"\n[sim] 下播模拟：随机摘除 50 个非 target 物品（trie 动态约束）")
    targets = set(test_sub["target"])
    pool = [i for i in range(1, len(sem_ids)) if i not in targets]
    banned = [int(b) for b in rng.choice(pool, 50, replace=False)]
    for b in banned:
        trie.remove_item(b, sem_ids)   # 主评估已完成，同一 trie 安全摘除
    banned_set = set(banned)

    res_a2, lists_a2 = eval_group(
        "A' 约束生成（下播摘除后重新生成）", gen_a, test_sub, sem_ids,
        checker, item_cat, item_seq_to_token_seq, k=args.list_len)

    def exposure(lists):
        return float(np.mean(
            [len(set(l) & banned_set) > 0 for l in lists]))

    a2_exp = exposure(lists_a2)
    b_exp = exposure(lists_b)
    c_exp = exposure(lists_c)
    c2_exp = exposure(lists_c2)
    print(f"  banned 曝光率：A'={a2_exp:.1%}（硬保证 0%）  "
          f"B={b_exp:.1%}  C={c_exp:.1%}  C'={c2_exp:.1%}")
    if a2_exp > 0:
        print("  [WARN] A' 组 banned 曝光率非 0——trie 摘除实现有 bug！")

    # ---- 结果落盘 ----
    out = {
        "config": {
            "epochs": args.epochs, "n_test": len(test_sub),
            "beam": args.beam, "list_len": args.list_len,
            "device": args.device,
            "constraints": {"max_per_author": 2, "author_window": 5,
                            "category_quota": 0.4},
            "note": "A/B/C 共享同一 HSTU，唯一变量=生成方式；"
                    "C 组 beam=20 与 M2 评估口径一致",
        },
        "A_constrained": res_a,
        "B_unconstrained": res_b,
        "B2_unconstrained_beam20": res_b2,
        "C_retrieval": res_c,
        "C2_dpp_rerank": res_c2,
        "banned_sim": {
            "n_banned": len(banned),
            "A_after_removal": {"hit@10": res_a2["hit@10"],
                                "banned_exposure": a2_exp},
            "B_exposure": b_exp,
            "C_exposure": c_exp,
            "C2_exposure": c2_exp,
        },
    }
    m1_path = os.path.join(RESULTS_DIR, "m1_baseline.json")
    if os.path.exists(m1_path):
        with open(m1_path, encoding="utf-8") as f:
            out["m1_ref"] = json.load(f).get("funnel_hit@10", {})

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "m4_constrained.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # ---- 对照表 ----
    print("\n" + "=" * 72)
    print("M4 五组对照（同一 HSTU，唯一变量 = 生成方式）")
    print("=" * 72)
    for name, res in [("A  约束生成    ", res_a),
                      ("B  无约束 b=10 ", res_b),
                      ("B' 无约束 b=20 ", res_b2),
                      ("C  传统检索    ", res_c),
                      ("C' 检索+DPP    ", res_c2)]:
        v = res["violations"]
        ent_s = (f"{res['category_entropy']:.2f}"
                 if res["category_entropy"] is not None else "N/A")
        print(f"  {name}: hit@10={res['hit@10']:.4f}  "
              f"mrr@10={res['mrr@10']:.4f}  "
              f"违反 s/a/c={v['seen']:.2f}/{v['author']:.2f}/"
              f"{v['category']:.2f}  熵={ent_s}  "
              f"P50={res['latency_ms']['p50']:.0f}ms")
    print(f"\n  下播模拟（摘除 {len(banned)} 物品，B/C/C' 模拟 trie 静态部署）：")
    print(f"    A' banned 曝光率={a2_exp:.1%}（trie 动态摘除硬保证 0%）  "
          f"B={b_exp:.1%}  C={c_exp:.1%}  C'={c2_exp:.1%}")
    print(f"    A' hit@10={res_a2['hit@10']:.4f}"
          f"（vs A {res_a['hit@10']:.4f}——下播摘除的 hit 代价）")
    print(f"\n  消融解读（变量隔离）：")
    print(f"    A-B   = 业务约束净效果（同 beam=10）")
    print(f"    B'-C  = 列表感知净效果（同 beam=20）")
    print(f"    A-C'  = 生成即重排 vs 传统两阶段完整形态")
    print(f"\n[done] → {out_path}")


if __name__ == "__main__":
    main()
