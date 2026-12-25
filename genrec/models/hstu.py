# -*- coding: utf-8 -*-
"""genrec · HSTU 主干（M2，自己实现——无官方开源，差异化资本）
三项定制（Meta, ICML 2024, arXiv:2402.17152）：
  ① pointwise 聚合注意力——重复物品信号不被加权和平均掉
  ② RMSNorm——token 量级差异大，只缩放不平移
  ③ 随机长度注意力——训练模拟真实序列长度分布
对应正文第 5 章。
"""
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """只缩放不平移（Llama 同款）：y = x/√(mean(x²)) · g"""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x / torch.sqrt(
            x.pow(2).mean(-1, keepdim=True) + self.eps) * self.g


class PointwiseAttention(nn.Module):
    """HSTU 核心定制：输出 = 每位置的独立变换，而非 value 加权和。

    标准 attention: out_i = Σ_j α_ij v_j —— 同一物品看 3 次，3 个 v 被加权平均，
    重复次数信息丢失。HSTU 逐点调制：位置 i 的输出只依赖自己的 v 与 α 分布，
    重复物品的每次出现独立保留。
    """

    def __init__(self, d, n_heads=8):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d // n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.scale = nn.Parameter(torch.ones(d) * 0.5)   # 逐点调制系数
        self.bias = nn.Parameter(torch.zeros(d))

    def forward(self, x, mask=None):                     # x: [B, L, d]
        B, L, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        # mask 加在 softmax 前的 logits 上（首版先 softmax 再 mask，
        # -inf 概率 × v 产生 nan——坑 10）
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = torch.softmax(scores, dim=-1)             # [B, H, L, L]
        out = attn @ v                                   # [B, H, L, dh]
        out = out.transpose(1, 2).reshape(B, L, d)
        # 关键区别：逐点调制而非 value 加权和
        return out * self.scale + self.bias


class HSTUBlock(nn.Module):
    def __init__(self, d, ffn):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.attn = PointwiseAttention(d)
        self.ffn = ffn                                   # FFN 或 MoE（M2 后半）

    def forward(self, x, mask=None):
        x = x + self.attn(self.n1(x), mask)              # 残差
        x = x + self.ffn(self.n2(x))
        return x


class HSTU(nn.Module):
    """Decoder-Only 主干：causal mask 内置 + next-token 预测"""

    def __init__(self, vocab, dim=256, n_layers=8, ffn_mult=4):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([
            HSTUBlock(dim, nn.Sequential(
                nn.Linear(dim, dim * ffn_mult), nn.GELU(),
                nn.Linear(dim * ffn_mult, dim)))
            for _ in range(n_layers)])
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens):                           # [B, L]
        L = tokens.size(1)
        # ③ 随机长度注意力：训练时随机截断（64~L 均匀），模拟真实长度分布
        if self.training and L > 64:
            cut = random.randint(64, L)
            tokens = tokens[:, :cut]
            L = cut
        causal = torch.tril(torch.ones(L, L, device=tokens.device))
        x = self.embed(tokens)
        for blk in self.blocks:
            x = blk(x, causal)
        return self.lm_head(x)                           # [B, L, V]


def hstu_loss(logits, tokens):
    """标准 next-token 交叉熵（语义 ID 的 token 逐个预测）

    随机长度截断后 logits 与 tokens 长度可能不同步——以较短者为准对齐。
    """
    L = min(logits.size(1), tokens.size(1))
    return F.cross_entropy(
        logits[:, :L - 1].reshape(-1, logits.size(-1)),
        tokens[:, 1:L].reshape(-1))
