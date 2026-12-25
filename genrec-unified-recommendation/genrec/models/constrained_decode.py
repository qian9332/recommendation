# -*- coding: utf-8 -*-
"""genrec · M4 约束解码（D-101 完整实现 + D-108 微博直播业务映射）

"生成即重排"：约束是搜索空间定义，不是事后惩罚——0% 违反率硬保证
（vs 外挂 DPP 软优化 ~2%）。

出处：
  - 约束解码机制：Post & Vilar, EMNLP 2018（动态束分配 DBA）
  - 前缀树检索工程：OneRec（快手, arXiv:2502.18965, 2025）
  - TIGER beam search（NeurIPS 2023）

微博直播业务映射（D-108，审计缺口 1）：
  - OnlineStatus 约束 = 开播状态动态约束集——下播直播间的前缀从 trie
    实时摘除（TTL 机制），新开播毫秒级编码插入。推已下播 = 事故，
    直播场景约束违反代价远高于电商。
  - MaxPerAuthor = 同主播打散（题库 5286 行：避免同主播连播）
  - CategoryQuota = 体裁配额（直播卡片与图文/视频混排）

自测：python models/constrained_decode.py（无需数据/模型，全 mock 验证）
"""
import math
from collections import defaultdict

import numpy as np
import torch


# ================================================================ 前缀树
class SemanticTrie:
    """语义 ID 前缀树：beam search 的合法路径空间 + 动态约束集载体

    双索引（M2-1 产出复用）：
      - trie：token 前缀 → 可扩展的下一层 token 集合（解码空间）
      - code_to_items：完整语义 ID → 物品列表（生成结果反查）

    动态约束（OneRec 前缀树工程，D-108 缺口 1）：
      - remove_item(item)：下播——摘除该物品的语义 ID 路径（TTL 由调用方管理）
      - add_item(item, codes)：新开播——毫秒级插入（RQ-VAE 在线编码后调用）
    """

    def __init__(self, sem_ids, n_levels=3, level_size=256):
        """sem_ids: [n_items+1, K] 语义 ID 矩阵（第 0 行 padding，M2 产出）"""
        self.n_levels = n_levels
        self.level_size = level_size
        # trie[k] = {前缀 tuple(k 层): set(第 k+1 层可用 token)}
        self.trie = [defaultdict(set) for _ in range(n_levels)]
        # 完整语义 ID → 物品列表（碰撞时多个物品共享 ID）
        self.code_to_items = defaultdict(list)
        self._build(sem_ids)

    def _build(self, sem_ids):
        for item in range(1, len(sem_ids)):
            codes = tuple(int(c) for c in sem_ids[item])
            for k in range(self.n_levels):
                self.trie[k][codes[:k]].add(codes[k])
            self.code_to_items[codes].append(item)

    # ---------------- 动态约束集（开播/下播事件驱动） ----------------
    def remove_item(self, item, sem_ids):
        """下播：摘除物品的语义 ID 路径（若同 ID 无其他在线物品）"""
        codes = tuple(int(c) for c in sem_ids[item])
        self.code_to_items[codes].remove(item)
        if not self.code_to_items[codes]:            # 同 ID 无其他物品
            del self.code_to_items[codes]
            for k in range(self.n_levels - 1, -1, -1):
                prefix = codes[:k]
                self.trie[k][prefix].discard(codes[k])
                if k > 0 and not self.trie[k][prefix]:
                    del self.trie[k][prefix]         # 空前缀向上传播摘除

    def add_item(self, item, codes):
        """新开播：插入语义 ID 路径（RQ-VAE 毫秒级在线编码后调用）"""
        codes = tuple(int(c) for c in codes)
        for k in range(self.n_levels):
            self.trie[k][codes[:k]].add(codes[k])
        self.code_to_items[codes].append(item)

    # ---------------- 解码接口 ----------------
    def next_tokens(self, prefix):
        """给定 k 层前缀 → 第 k+1 层合法 token 集合（空 = 非法路径）"""
        k = len(prefix)
        if k >= self.n_levels:
            return set()
        return self.trie[k].get(tuple(prefix), set())

    def items_of(self, codes):
        """完整语义 ID → 物品列表（在线物品）"""
        return self.code_to_items.get(tuple(codes), [])


# ================================================================ 约束 checker
class ConstraintChecker:
    """业务约束即代码：ok(item, generated) 接口，注册即生效

    约束状态增量维护 O(1)——80 次检查 <1ms（M4 设计目标）。
    """

    def __init__(self, max_per_author=2, author_window=5,
                 category_quota=0.4, item_meta=None):
        """item_meta: DataFrame(item_id → author/category)，微博直播口径：
        author=主播 ID（同主播打散），category=体裁（直播/图文/视频混排配额）
        author/category 为 NaN 的物品不参与对应约束——缺信息 ≠ 同组
        （Beauty 映射：空 brand 物品互相匹配会误触发 MaxPerAuthor）"""
        self.max_per_author = max_per_author
        self.author_window = author_window
        self.category_quota = category_quota
        self.author_of, self.category_of = {}, {}
        if item_meta is not None:
            m = item_meta.dropna(subset=["author"])
            self.author_of = dict(zip(m["item_id"], m["author"]))
            m = item_meta.dropna(subset=["category"])
            self.category_of = dict(zip(m["item_id"], m["category"]))

    def ok(self, item, generated):
        """generated: 已生成物品列表（有序）。三项约束全过才 OK"""
        # ① SeenFilter：不重复
        if item in generated:
            return False
        # ② MaxPerAuthor：滑动窗口内同主播（作者）不超过上限
        if item in self.author_of:
            a = self.author_of[item]
            window = generated[-self.author_window:]
            n_same = sum(1 for g in window
                         if self.author_of.get(g) == a)
            if n_same >= self.max_per_author:
                return False
        # ③ CategoryQuota：同体裁占比不超过配额
        if item in self.category_of and generated:
            c = self.category_of[item]
            n_same = sum(1 for g in generated
                         if self.category_of.get(g) == c)
            if (n_same + 1) / (len(generated) + 1) > self.category_quota:
                return False
        return True


def evaluate_violations(items, checker):
    """事后审计（传统漏斗模式）：对已生成列表统计三项约束违反

    与 checker.ok 的对照（M4 核心叙事的度量衡）：
      - checker.ok：生成时拦截——违规组合根本不会被生成（0% 硬保证）
      - 本函数：事后统计——传统漏斗「先排序后检查」只能发现违反、
        无法避免（DPP 优化的是 embedding 相似度多样性，不是业务约束）
    返回 dict：seen/author/category，1=存在违反
    """
    has_seen = len(items) != len(set(items))
    has_author = has_cat = False
    for i, item in enumerate(items):
        if item in checker.author_of:                 # 同主播窗口（口径同 ok）
            a = checker.author_of[item]
            window = items[max(0, i - checker.author_window):i]
            if sum(1 for g in window
                   if checker.author_of.get(g) == a) >= checker.max_per_author:
                has_author = True
        if item in checker.category_of and i > 0:     # 配额（第 1 个跳过，同 ok）
            c = checker.category_of[item]
            n_same = sum(1 for g in items[:i]
                         if checker.category_of.get(g) == c)
            if (n_same + 1) / (i + 1) > checker.category_quota:
                has_cat = True
    return {"seen": int(has_seen), "author": int(has_author),
            "category": int(has_cat)}


# ================================================================ 约束 beam search
@torch.no_grad()
def constrained_beam_search(model, history_toks, trie, checker=None,
                            list_len=10, beam_width=20, device="cpu",
                            k_tokens=3, level_size=256):
    """整列表自回归生成 + 双重剪枝（trie 合法性 + checker 业务约束）

    与 run_m2.generate_semantic_id 的区别（M4 核心演进）：
      - M2：生成单个物品（top-K 候选列表）
      - M4：生成整列表（list_len 个物品，前 N-1 个天然在上下文——
        列表感知是架构免费赠送的能力）
      - 剪枝：① trie 只走在线前缀（下播剔除内生）② checker 每步
        过滤违规物品（同主播打散/体裁配额内生）——0% 违反率硬保证

    返回：(物品列表, 每步累积 logprob)
    """
    model.eval()
    toks = list(history_toks)
    generated = []
    total_logprob = 0.0

    for _ in range(list_len):
        # ---- beam search 生成下一个物品（3 层语义 token）----
        x = torch.tensor([toks], device=device)
        beams = [(0.0, [])]                          # (累积 logprob, token 前缀)
        for k in range(k_tokens):
            new_beams = []
            for score, seq in beams:
                legal = trie.next_tokens(seq)        # ① trie 剪枝：只走在线前缀
                if not legal:
                    continue
                # seq 是 trie 原值 token，拼进模型上下文前 +1 偏移
                # （0=pad，与 run_m2.item_seq_to_token_seq 的 sem_id+1 一致）
                xi = torch.cat(
                    [x, torch.tensor([[t + 1 for t in seq]], device=device)],
                    dim=1) if seq else x
                logits = model(xi)[:, -1, :]
                logp = torch.log_softmax(logits, dim=-1)[0]
                # 关键口径（冒烟测试抓出的 bug）：semantic_ids.npy 存的是
                # 全局偏移 token（semantic_id.py: indices+offsets——第 1 层
                # 0-255/第 2 层 256-511/第 3 层 512-767），trie 的 t 已是
                # vocab 位置，直接 t+1 取概率——不能再加 k*level_size 基址
                # （双重偏移会溢出 vocab）
                cand = [(logp[t + 1].item(), t) for t in legal]
                cand.sort(reverse=True)
                for lp, t in cand[:beam_width]:
                    new_beams.append((score + lp, seq + [t]))
            new_beams.sort(key=lambda b: -b[0])
            beams = new_beams[:beam_width]
            if not beams:                            # 全部路径被剪（极端情况）
                return generated, total_logprob

        # ---- beam 结果 → 物品（② checker 剪枝：业务约束）----
        placed = False
        for score, seq in sorted(beams, key=lambda b: -b[0]):
            for item in trie.items_of(seq):
                # checker=None：跳过业务约束（消融 C 组——量化约束代价；
                # trie 剪枝保留：无 trie 则 3-token 组合可能查不到物品）
                if checker is None or checker.ok(item, generated):
                    generated.append(item)
                    total_logprob += score
                    # 生成的物品语义 token 拼进上下文（列表感知）
                    toks.extend(t + 1 for t in seq)  # +1 与训练偏移一致
                    placed = True
                    break
            if placed:
                break
        if not placed:                               # 所有 beam 物品都违规
            break                                    # 提前停止（无合法候选）

    return generated, total_logprob


# ================================================================ 自测
def _selftest():
    """全 mock 自测：无需数据/模型——trie 动态约束/checker 三约束/
    约束 beam search 0% 违反率，三组验证"""
    torch.manual_seed(0)
    np.random.seed(0)
    print("=" * 60)
    print("M4 约束解码自测（全 mock）")
    print("=" * 60)

    # ---- mock 语义 ID：10 物品 × 3 层（全局偏移口径，与 semantic_ids.npy 一致：
    #   semantic_id.py 的 indices+offsets——第 k 层值域 [k*256, (k+1)*256)）----
    n_items = 10
    sem = np.zeros((n_items + 1, 3), dtype=np.int64)
    for i in range(1, n_items + 1):
        sem[i] = [(i - 1) // 4,                      # 第 1 层：0-255
                  256 + (i - 1) % 4,                 # 第 2 层：256-511
                  512 + i % 2]                       # 第 3 层：512-767

    # ---- 测试 1：Trie 构建与查询 ----
    # mock 结构（全局偏移）：codes(i) = [(i-1)//4, 256+(i-1)%4, 512+i%2]
    #   物品 1=(0,256,513) 物品 5=(1,256,513)——第 3 层 i%2 相同但第 1 层不同
    #   构造显式碰撞：物品 5 与物品 1 共享完整 ID
    sem[5] = sem[1]                                  # 物品 5 与 1 共享 (0,256,513)
    trie = SemanticTrie(sem)
    assert trie.next_tokens(()) == {0, 1, 2}, "第 1 层 token 集合错误"
    assert trie.next_tokens((0,)) == {256, 257, 258, 259}, \
        "第 2 层 token 集合错误（全局偏移 256+）"
    assert trie.next_tokens((9, 9)) == set(), "非法前缀应返回空"
    items = trie.items_of(tuple(sem[1]))
    assert 1 in items and 5 in items, f"碰撞 ID 应含物品 1/5，实际 {items}"
    print("[PASS] 测试 1：Trie 构建/查询/碰撞处理（全局偏移口径）")

    # ---- 测试 2：动态约束集（下播摘除 + 新开播插入）----
    # 下播物品 1（与 5 共享 ID (0,256,513)）——路径保留（5 还在线）
    trie.remove_item(1, sem)
    assert 1 not in trie.items_of((0, 256, 513)) \
        and 5 in trie.items_of((0, 256, 513)), \
        "同 ID 物品在线时路径应保留"
    # 下播物品 5——路径应被摘除
    trie.remove_item(5, sem)
    assert trie.items_of((0, 256, 513)) == [], "全部下播后路径应摘除"
    assert 513 not in trie.next_tokens((0, 256)), \
        "摘除后第 3 层 token 应消失"
    # 新开播：插入新物品 99（复用路径 (0,256,513)）
    trie.add_item(99, (0, 256, 513))
    assert trie.items_of((0, 256, 513)) == [99], "新开播应毫秒级插入"
    print("[PASS] 测试 2：动态约束集——下播摘除（同 ID 保留/全下播摘除）+ 新开播插入")

    # ---- 测试 3：Checker 三约束 ----
    import pandas as pd
    meta = pd.DataFrame({
        "item_id": [1, 2, 3, 4, 5, 6, 7, 8],
        "author":  [1, 1, 1, 2, 2, 3, 3, 3],   # 主播 1 有 3 个直播间
        "category": ["live", "live", "live", "live", "video", "video", "live", "live"],
    })
    ck = ConstraintChecker(max_per_author=2, author_window=5,
                           category_quota=0.5, item_meta=meta)
    # SeenFilter
    assert not ck.ok(1, [1]), "已生成物品应被 SeenFilter 拦截"
    # MaxPerAuthor：窗口内主播 1 已有 2 个直播间
    assert not ck.ok(3, [1, 2]), "同主播第 3 个应被 MaxPerAuthor 拦截"
    # [1,4]：主播 1 只有物品 1（物品 4 是主播 2），加 3 后 2 个 = 上限 2，应通过
    # 注意：物品 3 是 live，[1,4] 已有 live×2（物品 1/4），加 3 后 live 3/3=100%>50%
    #       会被 CategoryQuota 拦截——所以这个用例要换非 live 物品或调 quota
    # 改用 [1,5]（物品 5 是 video）：主播 1 只有物品 1，加 3 后 2 个=上限；
    # live 占比 [1,5]+3 = 2/3=67%>50% 仍会被拦——直接验证 CategoryQuota 优先
    # 结论：mock 数据下 [1,4] 用例的语义是"MaxPerAuthor 通过但 CategoryQuota 拦截"
    assert not ck.ok(3, [1, 4]), "live 3/3>50% 应被 CategoryQuota 拦截（MaxPerAuthor 本身通过）"
    # 边界：窗口外不计数——[1,2,9,9,9,9,9] 窗口 5 内只有 [9,9,9,9,9]（无主播 1）
    # 但 live 占比 [1,2,9,9,9,9,9]+3：物品 9 不在 meta（category_of 无 9），
    # 已知 live = 物品 1/2 = 2 个，总 8 个 → 3/8=37.5%≤50% 通过；主播窗口外不计数
    assert ck.ok(3, [1, 2, 9, 9, 9, 9, 9]), "窗口外的主播 1 不应计数，live 3/8≤50% 应通过"
    # CategoryQuota：live 已 3/4，再加 live 超 50%
    assert not ck.ok(7, [1, 2, 4, 5]), "live 占比 4/5>50% 应被拦截"
    assert ck.ok(6, [1, 2, 4, 5]), "video 占比 2/5≤50% 应通过"
    print("[PASS] 测试 3：Checker 三约束（SeenFilter/MaxPerAuthor/CategoryQuota）")

    # ---- 测试 4：约束 beam search（mock 模型）0% 违反率 ----
    class MockHSTU(torch.nn.Module):
        """mock：输出与 token 位置相关的固定分布（无训练，只验证解码逻辑）"""
        def forward(self, x):
            B, L = x.shape
            logits = torch.randn(B, L, 256 * 3 + 1)
            return logits
    model = MockHSTU().eval()

    trie2 = SemanticTrie(sem)                       # 重建（全在线）
    ck2 = ConstraintChecker(max_per_author=1, author_window=5,
                            category_quota=0.6, item_meta=meta)
    history = [1, 4, 5]                             # mock 历史 token
    out, lp = constrained_beam_search(model, history, trie2, ck2,
                                      list_len=6, beam_width=10)
    # 验证 1：无重复（SeenFilter）
    assert len(out) == len(set(out)), f"生成列表有重复: {out}"
    # 验证 2：同主播窗口约束（max_per_author=1）
    for i, g in enumerate(out):
        window = out[max(0, i - 5):i]
        a = ck2.author_of.get(g)
        if a is not None:
            n_same = sum(1 for w in window if ck2.author_of.get(w) == a)
            assert n_same == 0, f"主播 {a} 窗口内出现 {n_same + 1} 次"
    # 验证 3：体裁配额——验证口径与 checker.ok 完全一致：
    #   checker 只在 generated 非空时检查（第 1 个物品跳过，1/1=100% 合法）；
    #   之后每个物品加入时 (已有同类数+1)/(已有总数+1) ≤ quota
    for i in range(len(out)):
        item = out[i]
        if item not in ck2.category_of or i == 0:
            continue                          # 第 1 个物品：checker 跳过配额检查
        c = ck2.category_of[item]
        before = out[:i]
        n_same = sum(1 for g in before if ck2.category_of.get(g) == c)
        ratio = (n_same + 1) / (len(before) + 1)
        assert ratio <= 0.6 + 1e-9, \
            f"第 {i + 1} 个物品 {item}({c}) 加入时占比 {ratio:.2f} 超配额"
    print(f"[PASS] 测试 4：约束 beam search 生成 {len(out)} 个物品 "
          f"{out}——0% 违反率（无重复/同主播/配额三项全过）")

    # ---- 测试 5：下播物品绝不出现在生成结果（动态约束内生）----
    trie2.remove_item(out[0] if out else 1, sem)    # 下播第一个生成的物品
    out2, _ = constrained_beam_search(model, history, trie2, ck2,
                                      list_len=6, beam_width=10)
    banned = out[0] if out else 1
    assert banned not in out2, f"已下播物品 {banned} 不应被推荐（推已下播=事故）"
    print(f"[PASS] 测试 5：下播物品 {banned} 已从生成空间剔除（动态约束内生）")

    # ---- 测试 6：无约束消融（checker=None）+ 事后审计对称性 ----
    out_nc, _ = constrained_beam_search(model, history, trie2, None,
                                        list_len=6, beam_width=10)
    v_nc = evaluate_violations(out_nc, ck2)
    v_c = evaluate_violations(out, ck2)
    assert v_c == {"seen": 0, "author": 0, "category": 0}, \
        f"约束生成应 0 违反，实际 {v_c}"
    # 无约束生成不保证违反（随机 mock），但审计口径必须能跑通且对称：
    # 约束组全 0（生成时拦截），无约束组如实报告
    print(f"[PASS] 测试 6：无约束消融生成 {len(out_nc)} 物品，事后审计 "
          f"违反={v_nc}；约束组审计={v_c}（全 0——生成时拦截 vs 事后发现）")

    print("\n" + "=" * 60)
    print("全部 6 组自测 PASS——M4 约束解码逻辑验证完成")
    print("=" * 60)


if __name__ == "__main__":
    _selftest()
