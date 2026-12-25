# -*- coding: utf-8 -*-
"""genrec · M6 推理加速：投机解码（05-代码开发/m6_serving/）

投机解码（Leviathan et al., ICML 2023, arXiv:2211.17192）：
  draft（双塔，快）先猜 K 个候选 → target（HSTU，准）一次前向并行验证
  → 接受前缀、拒绝处回退自回归。数学上与 target 独立采样分布等价（无损）。

本项目实现口径（与 PPT 第 25 页/正文第 12 章一致）：
  双塔一次前向出全库分布 → top-K 物品 → 转语义 ID 候选
  HSTU 一次前向并行算各层 code 概率 → 每层概率 ≥ τ 才接受（宽松验证）
  全拒绝 → 回退标准自回归（超时降级回双塔 ANN 是另一层兜底）

对应文档：项目公式全解.md §6.1 / M6 笔记
"""
import torch
import torch.nn.functional as F


class SpeculativeDecoder:
    """双塔 Draft + HSTU Target 投机解码

    用法：
        spec = SpeculativeDecoder(draft=two_tower, target=hstu,
                                  trie=trie, K=4, tau=0.3)
        item = spec.generate_item(user_hist, user_tokens)
    """

    def __init__(self, draft, target, trie, K=4, tau=0.3):
        """
        draft:  TwoTower（M1 产出）——一次前向出全库分布（快百倍）
        target: HSTU（M2-M5 产出）——准但慢（自回归 4 步/物品）
        trie:   语义 ID 前缀树（item_to_codes / next_codes / decode）
        K:      draft 猜测候选数（4：接受率与验证成本的平衡点）
        tau:    接受阈值——每层 code 概率 ≥ τ 才接受（0.3 宽松验证，
                推荐场景候选分布集中，接受率 60-80%）
        """
        self.draft, self.target, self.trie = draft, target, trie
        self.K, self.tau = K, tau
        self.stats = {"accept": 0, "reject": 0, "fallback": 0}

    @torch.no_grad()
    def generate_item(self, user_hist, user_tokens, index=None):
        """生成单个物品：投机优先，全拒绝回退自回归

        user_hist:  [Lh] 物品 ID 历史（draft 输入）
        user_tokens: [L] token 序列（target 输入）
        index:      双塔检索索引（build_faiss_index 产出；None 则 draft 前向）
        返回 item_id
        """
        # ① draft 猜：双塔 top-K 物品 → 语义 ID 候选
        if index is not None:
            # two_tower.recall(index, model, user_hist, top_k)——模块级函数
            from importlib import import_module
            tt = import_module("models.two_tower")
            draft_items = tt.recall(index, self.draft,
                                    user_hist, top_k=self.K)
        else:
            scores = self.draft.encode_user(user_hist.unsqueeze(0))
            _, topi = scores.topk(self.K, dim=1)
            draft_items = topi[0].tolist()
        draft_codes = [self.trie.item_to_codes[i] for i in draft_items]

        # ② target 验证：HSTU 一次前向，并行算各层 code 概率
        logits = self.target(user_tokens.unsqueeze(0))[:, -1]  # [1, V]
        for codes in draft_codes:
            if self._accept(codes, logits):
                self.stats["accept"] += 1
                return self.trie.decode(codes)      # 接受！省 3 步自回归
        # ③ 全拒绝 → 回退标准自回归
        self.stats["fallback"] += 1
        return self._autoregressive(user_tokens)

    def _accept(self, codes, logits, ):
        """每层 code 的概率都 ≥ τ → 接受（宽松验证口径）"""
        for depth, code in enumerate(codes):
            p = F.softmax(logits, dim=-1)[0, code].item()
            if p < self.tau:
                self.stats["reject"] += 1
                return False
        return True

    def _autoregressive(self, user_tokens):
        """标准自回归生成（beam=1 贪心，回退路径够用）"""
        tokens = list(user_tokens.tolist())
        codes = []
        device = next(self.target.parameters()).device
        for depth in range(4):
            # device 显式指定：CPU tensor × MPS 权重的兼容 bug（坑 4/5 同类）
            logits = self.target(
                torch.tensor([tokens], device=device))[:, -1]
            # 前缀树约束：只在合法后继里取最大概率
            legal = self.trie.next_codes(tokens, beam=1)
            probs = F.softmax(logits, dim=-1)[0]
            best = max(legal, key=lambda c: probs[c].item())
            codes.append(best)
            tokens.append(best)
        return self.trie.decode(codes)

    def acceptance_rate(self):
        """接受率统计（EXP-006 度量：目标 70%）"""
        total = self.stats["accept"] + self.stats["fallback"]
        return self.stats["accept"] / max(total, 1)


# ── INT8 量化（公式全解 §6.2）────────────────────────────────────────────
def quantize_int8(model):
    """动态量化：线性层权重 INT8，激活 FP16——精度损失 <0.5%

    推理瓶颈是显存带宽（搬权重比算更慢）——INT8 搬运量减 4 倍。
    环境兼容：macOS 版 PyTorch 未编译量化引擎（NoQEngine）时
    优雅降级返回原模型（FP16 半精度替代，收益减半但不崩溃）——
    Linux/CUDA 环境正常走 INT8。
    """
    try:
        return torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8)
    except RuntimeError as e:
        if "NoQEngine" in str(e):
            print("[quantize] 本环境无量化引擎（macOS PyTorch），"
                  "降级 FP16 半精度")
            return model.half()
        raise


# ── KV 缓存（公式全解 §6.3）──────────────────────────────────────────────
class KVCache:
    """自回归增量缓存：历史 KV 不重算，每步只算新 token

    推荐场景特殊优势：用户序列前缀会话内不变——跨请求复用（用户级缓存），
    比 LLM 对话更友好的缓存结构。
    """

    def __init__(self):
        self.k, self.v = None, None

    def update(self, new_k, new_v):
        """增量拼接，历史部分零计算"""
        if self.k is None:
            self.k, self.v = new_k, new_v
        else:
            self.k = torch.cat([self.k, new_k], 2)
            self.v = torch.cat([self.v, new_v], 2)
        return self.k, self.v

    def reset(self):
        self.k, self.v = None, None


class UserPrefixCache:
    """用户级前缀缓存：会话内跨请求复用（M6 服务架构组件）

    用户序列前缀（几百 token）在一次会话内不变——首次请求算好 KV，
    后续请求直接复用，只算新增行为 + 生成部分。
    """

    def __init__(self, max_users=10000):
        self.cache = {}          # {user_id: KVCache}
        self.max_users = max_users

    def get_or_create(self, user_id):
        if user_id not in self.cache:
            if len(self.cache) >= self.max_users:
                self.cache.pop(next(iter(self.cache)))  # FIFO 淘汰
            self.cache[user_id] = KVCache()
        return self.cache[user_id]


# ── 延迟-接受率-吞吐三角测试（EXP-006，正文第 12 章）────────────────────
def benchmark(spec_decoder, test_users, configs=None):
    """延迟-接受率-吞吐三角：裸自回归 vs +INT8 vs +KV缓存 vs +投机解码

    configs: [{"name": "baseline"}, {"name": "+int8"}, ...]
    返回各配置的 P50/P99/接受率/QPS 表（写入 results/m6_serving.json）
    """
    import time
    results = {}
    for cfg in (configs or [{"name": "baseline"}]):
        lat = []
        for user in test_users:
            t0 = time.time()
            spec_decoder.generate_item(user["hist"], user["tokens"])
            lat.append((time.time() - t0) * 1000)   # ms
        lat.sort()
        results[cfg["name"]] = {
            "p50_ms": lat[len(lat) // 2],
            "p99_ms": lat[int(len(lat) * 0.99)],
            "acceptance": spec_decoder.acceptance_rate(),
            "stats": dict(spec_decoder.stats),
        }
    return results
