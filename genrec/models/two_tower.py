# -*- coding: utf-8 -*-
"""genrec · 双塔召回（M1）
in-batch 负采样 + 温度系数 + faiss 全库检索。
三重角色：对照组 / M6 投机解码 draft / 超时降级兜底。
对应正文第 2.2 节。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoTower(nn.Module):
    """双塔：用户塔（历史 mean pooling + MLP）× 物品塔（embedding 直出）"""

    def __init__(self, n_items, dim=128):
        super().__init__()
        self.item_emb = nn.Embedding(n_items, dim)
        self.user_tower = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))

    def encode_user(self, user_hist):                # [B, L]
        u = self.item_emb(user_hist).mean(dim=1)     # [B, d]
        return self.user_tower(u)

    def encode_item(self, items):                    # [B]
        return self.item_emb(items)                  # [B, d]

    def forward(self, user_hist, target_items):
        u = self.encode_user(user_hist)              # [B, d]
        v = self.encode_item(target_items)           # [B, d]
        return u @ v.t()                             # [B, B] in-batch 两两打分


def two_tower_loss(logits, batch_item_ids, sampler, tau=0.05):
    """CE + logQ 纠偏 + 温度（τ=0.05：分布锐化，难负样本获得有效梯度）"""
    corrected = sampler.corrected_logits(logits, batch_item_ids)
    B = logits.size(0)
    # device 显式指定：MPS 后端对 CPU arange + MPS logits 的 CE 有兼容 bug
    labels = torch.arange(B, device=logits.device)
    return F.cross_entropy(corrected / tau, labels)
@torch.no_grad()
def build_faiss_index(model, n_items, batch=4096):
    """物品塔全库离线编码 → 检索索引

    优先 faiss HNSW（M=32, efSearch=64，10 万级物品 Recall@100 > 95%）；
    faiss 不可用（macOS libomp 冲突段错误）时回退 torch 暴力检索——
    万级物品精确全库打分 <5ms，且无 ANN 近似误差（基线指标更干净）。
    离线编码在 CPU 上做：规避 MPS 的 CPU 索引 × MPS 权重兼容 bug。
    """
    model.eval()
    device = next(model.parameters()).device
    model.cpu()                                  # 临时切 CPU 编码
    embs = []
    for start in range(0, n_items, batch):
        ids = torch.arange(start, min(start + batch, n_items))
        e = model.encode_item(ids)
        embs.append(F.normalize(e, dim=1).numpy())
    model.to(device)                             # 恢复原设备
    embs = np.concatenate(embs).astype("float32")

    try:
        import faiss
        index = faiss.IndexHNSWFlat(embs.shape[1], 32)
        index.hnsw.efSearch = 64
        index.add(embs)
        return {"type": "faiss", "index": index}
    except Exception:                            # libomp 冲突 / 未安装
        print("[recall] faiss 不可用，回退 torch 暴力检索（万级物品精确）")
        return {"type": "torch", "embs": torch.from_numpy(embs)}


@torch.no_grad()
def recall(index, model, user_hist, top_k=200):
    """线上检索：用户塔一次前向 + top-K（draft 接口同此，M6 复用）"""
    u = model.encode_user(user_hist.unsqueeze(0))
    q = F.normalize(u, dim=1)
    if index["type"] == "faiss":
        q_np = q.cpu().numpy().astype("float32")
        _, I = index["index"].search(q_np, top_k)
        return I[0]
    # torch 暴力：全库内积（embedding 已归一化 = 余弦）→ topk
    scores = q.cpu() @ index["embs"].t()         # [1, n_items]
    _, topi = scores.topk(top_k, dim=1)
    return topi[0].tolist()
    _, I = index.search(q, top_k)
    return I[0]          # 物品 id 列表


import numpy as np  # noqa: E402  (build_faiss_index 使用)
