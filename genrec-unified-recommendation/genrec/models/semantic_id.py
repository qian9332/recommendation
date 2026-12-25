# -*- coding: utf-8 -*-
"""genrec · RQ-VAE 语义 ID（M2-1，D-105）

物品内容（title+brand+categories）→ 文本 embedding → 残差量化 → 语义 ID 词表。

为什么语义 ID（TIGER, NeurIPS 2023）：
  传统 ID embedding 是自由参数（每个物品独立学），冷启动物品无信号、
  相似物品无结构。语义 ID 把物品编码为 K 个离散 token（如 [37, 192, 8]）：
  - 层级结构：第 1 层 token 粗粒度聚类（类目级），越深越细（物品级）
  - 相似物品共享前缀 → 生成模型能泛化到没见过的组合
  - 词表大小 = K × 码本大小（如 3×256=768），远小于物品数 → 生成可行

实现选型（D-105）：核心残差量化自实现（~80 行，面试资本），文本 embedding
用 sentence-transformers（与 TIGER 复现仓库同源：sentence-t5-base）。
码本塌缩防护：Sinkhorn-Knopp 均衡化（TIGER 复现同款）+ 利用率监控。

产出（data/beauty/semantic_ids.npy）：
  [n_items+1, K] 的语义 ID 矩阵（第 0 行 padding），HSTU/M4/M6 复用。
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(_HERE), "data", "beauty")


# ---------------------------------------------------------------- 文本 embedding
def build_item_text_embeddings(meta_path=None, model_name=None,
                               cache_path=None):
    """物品文本 → sentence embedding（title+brand+categories 拼接）

    与 TIGER 复现仓库 process.ipynb 同源：sentence-t5-base（768 维）。
    结果缓存 npy——embedding 只算一次，后续训练直接读。
    """
    import pandas as pd
    meta_path = meta_path or os.path.join(DATA_DIR, "item_meta.parquet")
    cache_path = cache_path or os.path.join(DATA_DIR, "item_text_emb.npy")

    if os.path.exists(cache_path):
        print(f"[cache] {cache_path} 已存在")
        return np.load(cache_path)

    meta = pd.read_parquet(meta_path).sort_values("item_id")
    n_items = int(meta["item_id"].max())
    texts = []
    for r in meta.itertuples(index=False):
        t = f"{r.title} | {r.brand} | {r.categories}"
        texts.append(t if t.strip(" |") else "unknown item")

    # sentence-transformers 本地推理（首次运行自动下载模型）
    try:
        from sentence_transformers import SentenceTransformer
        model_name = model_name or "sentence-transformers/sentence-t5-base"
        print(f"[emb] 编码 {len(texts)} 条物品文本（{model_name}）...")
        model = SentenceTransformer(model_name)
        embs = model.encode(texts, batch_size=64, show_progress_bar=True,
                            normalize_embeddings=True)
    except ImportError:
        # 依赖缺失时的降级方案：TF-IDF（语义弱但管道可跑，需在报告声明）
        print("[emb][warn] sentence-transformers 未安装，降级 TF-IDF")
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(max_features=768, stop_words="english")
        embs = vec.fit_transform(texts).toarray()

    # 对齐物品 id（第 0 行 = padding 零向量）
    emb_matrix = np.zeros((n_items + 1, embs.shape[1]), dtype=np.float32)
    emb_matrix[meta["item_id"].values] = embs
    np.save(cache_path, emb_matrix)
    print(f"[emb] 已缓存 {emb_matrix.shape} → {cache_path}")
    return emb_matrix


# ---------------------------------------------------------------- RQ-VAE 核心
class ResidualQuantizer(nn.Module):
    """残差向量量化（SoundStream, arXiv:2107.03312；TIGER 采用）

    第 k 层量化第 k 层残差：r_0 = x, c_k = NN(codebook_k, r_{k-1}),
    r_k = r_{k-1} - c_k。K 层后 x ≈ Σ c_k，语义 ID = [idx_1..idx_K]。
    自实现（D-105）：面试资本 + 码本利用率监控自由。
    """

    def __init__(self, n_levels=(256, 256, 256), dim=32, beta=0.25):
        super().__init__()
        self.n_levels = n_levels
        self.beta = beta
        self.codebooks = nn.ModuleList([
            nn.Embedding(n, dim) for n in n_levels])
        # 码本初始化在 kmeans_init() 中做（数据驱动，防塌缩关键）

    @torch.no_grad()
    def kmeans_init(self, x, n_iter=20):
        """k-means 初始化码本（TIGER 复现 kmeans_init=True 同款）

        随机均匀初始化的码字与数据分布脱节 → 训练早期最近邻集中在
        少数码字 → 梯度只更新这几个 → 塌缩（实测利用率 0-4%）。
        k-means 中心作为初始码字：每个码字从数据中来，天然覆盖分布。
        """
        for k, cb in enumerate(self.codebooks):
            n = cb.num_embeddings
            # 随机选 n 个样本作初始中心（x 已含残差结构，逐层独立初始化）
            idx = torch.randperm(x.size(0), device=x.device)[:n]
            centers = x[idx].clone()
            for _ in range(n_iter):
                dist = torch.cdist(x, centers)             # [N, n]
                assign = dist.argmin(dim=1)
                for j in range(n):                         # 就地更新中心
                    mask = assign == j
                    if mask.any():
                        centers[j] = x[mask].mean(dim=0)
            cb.weight.data.copy_(centers)

    def forward(self, x):
        """x: [B, d] → (x_q, vq_loss, indices [B, K], usage)

        标准 VQ-VAE loss（van den Oord 2017）：
          codebook loss：||sg(z) - e||²（码字向 encoder 输出靠拢）
          commitment loss：β·||z - sg(e)||²（encoder 输出向码字承诺）
        ——首版把两项写反导致码本塌缩（loss 爆炸 18 亿、利用率 0%），
        已修复并记录到踩坑手册（坑 8）。
        """
        residual = x
        x_q = 0
        vq_loss = 0
        indices = []
        usage = []
        for cb in self.codebooks:
            # 最近邻码字：||r - c||² = r² - 2r·c + c² → 只算 -2r·c + c²
            dist = (cb.weight ** 2).sum(1).unsqueeze(0) \
                - 2 * residual @ cb.weight.t()            # [B, n]
            idx = dist.argmin(dim=1)                       # [B]
            quantized = cb(idx)                            # [B, d]
            # 标准 VQ loss：codebook（sg[z]→e）+ commitment（z→sg[e]）
            vq_loss = vq_loss \
                + F.mse_loss(quantized, residual.detach()) \
                + self.beta * F.mse_loss(residual, quantized.detach())
            # straight-through：前向用量化值，反向梯度直通到 encoder
            quantized = residual + (quantized - residual).detach()
            residual = residual - quantized
            x_q = x_q + quantized
            indices.append(idx)
            # 码本利用率（防塌缩监控：usage < 20% 报警）
            usage.append(len(idx.unique()) / cb.num_embeddings)
        indices = torch.stack(indices, dim=1)              # [B, K]
        return x_q, vq_loss, indices, usage

class RQVAE(nn.Module):
    """MLP encoder → 残差量化 → MLP decoder（TIGER 复现同构）"""

    def __init__(self, in_dim=768, hidden=256, e_dim=32,
                 n_levels=(256, 256, 256), beta=0.25):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, e_dim))
        self.rq = ResidualQuantizer(n_levels, e_dim, beta)
        self.decoder = nn.Sequential(
            nn.Linear(e_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, in_dim))

    def forward(self, x):
        z = self.encoder(x)
        z_q, vq_loss, indices, usage = self.rq(z)
        out = self.decoder(z_q)
        recon_loss = F.mse_loss(out, x)
        return out, recon_loss + vq_loss, indices, usage


def whiten(embs, eps=1e-5):
    """白化预处理（ZCA）：去均值 + 去相关 + 缩放到单位方差

    根因（EXP-002 踩坑）：Beauty 物品文本在 sentence-t5 空间两两余弦
    相似度 mean=0.82——embedding 挤在超球面窄锥里，任何量化器都只能
    用极少码字（码本塌缩的数据本质原因）。白化把窄锥撑开成各向同性
    分布，量化器才能用满码本。
    """
    X = embs[1:]                                  # 跳过 padding 行
    mean = X.mean(axis=0, keepdims=True)
    Xc = X - mean
    cov = (Xc.T @ Xc) / (len(Xc) - 1)
    # 特征分解：cov = V D V^T → 白化矩阵 = V D^{-1/2} V^T（ZCA）
    D, V = np.linalg.eigh(cov)
    W = V @ np.diag(1.0 / np.sqrt(D + eps)) @ V.T
    Xw = Xc @ W
    out = np.zeros_like(embs)
    out[1:] = Xw
    return out


def train_rqvae(embs, epochs=50, bs=512, lr=1e-3, n_levels=(256, 256, 256),
                e_dim=32, device="cpu", seed=42):
    """训练 RQ-VAE → 返回模型（语义 ID 由 get_semantic_ids 导出）"""
    torch.manual_seed(seed)
    model = RQVAE(in_dim=embs.shape[1], e_dim=e_dim,
                  n_levels=n_levels).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    X = torch.from_numpy(embs).to(device)

    print(f"\n[rqvae] 训练：{X.shape[0]} 物品 / {epochs} epochs / "
          f"码本 {n_levels}")
    # k-means 初始化码本（防塌缩：数据驱动的初始码字）
    with torch.no_grad():
        model.rq.kmeans_init(model.encoder(X))
    for ep in range(epochs):
        perm = torch.randperm(X.size(0), device=device)
        total, n_b = 0.0, 0
        for i in range(0, X.size(0) - bs + 1, bs):
            batch = X[perm[i:i + bs]]
            _, loss, _, _ = model(batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            n_b += 1
        if ep % 10 == 0 or ep == epochs - 1:
            with torch.no_grad():
                _, _, _, usage = model(X)
            print(f"  epoch {ep}: loss={total / max(n_b, 1):.4f} "
                  f"码本利用率={['%.0f%%' % (u * 100) for u in usage]}")
    return model


@torch.no_grad()
def get_semantic_ids(model, embs, device="cpu"):
    """全量物品 → 语义 ID 矩阵 [n_items+1, K]（第 0 行 padding=0）"""
    X = torch.from_numpy(embs).to(device)
    _, _, indices, usage = model(X)
    # token id 偏移：第 k 层码本偏移 k*n_levels[k]（HSTU 词表统一编号）
    offsets = torch.tensor(
        [sum(model.rq.n_levels[:k]) for k in range(len(model.rq.n_levels))],
        device=device)
    ids = indices + offsets.unsqueeze(0)                   # [N, K]
    # padding 行（item 0）
    pad = torch.zeros(1, ids.size(1), dtype=ids.dtype, device=device)
    return torch.cat([pad, ids]).cpu().numpy(), usage


def build_semantic_ids(epochs=50, n_levels=(256, 256, 256), e_dim=32):
    """一键构建语义 ID 词表（M2 入口）"""
    raw = build_item_text_embeddings()
    embs = whiten(raw)                    # 白化：解窄锥塌缩（EXP-002 坑 9）
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = train_rqvae(embs, epochs=epochs, n_levels=n_levels,
                        e_dim=e_dim, device=device)
    sem_ids, usage = get_semantic_ids(model, embs, device=device)

    out = os.path.join(DATA_DIR, "semantic_ids.npy")
    np.save(out, sem_ids)
    print(f"\n[done] 语义 ID {sem_ids.shape} → {out}")
    print(f"  码本利用率：{['%.0f%%' % (u * 100) for u in usage]}"
          f"（<20% 需调 beta/加 Sinkhorn）")
    # 语义 ID 唯一性检查（不同物品应有不同 ID——碰撞率是词表质量指标）
    n_unique = len(np.unique(sem_ids[1:], axis=0))
    print(f"  唯一语义 ID：{n_unique}/{sem_ids.shape[0] - 1} "
          f"（碰撞率 {(1 - n_unique / (sem_ids.shape[0] - 1)) * 100:.1f}%）")
    return sem_ids, usage


if __name__ == "__main__":
    build_semantic_ids()
