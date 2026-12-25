# -*- coding: utf-8 -*-
"""genrec · Amazon Beauty 数据接入（M1-1，D-103）

2014 版 Beauty 5-core（TIGER 论文标准数据集，与工作区 TIGER-复现-XiaoLongtaoo 版本对齐）：
  22,363 用户 / 12,101 物品 / 198,502 交互
  指标锚点：TIGER (NeurIPS 2023) Recall@5 ≈ 0.0003 量级（leave-one-out 全库排序口径）

两种切分口径并存（重要设计决策，报告必须注明）：
  1. leave-one-out（TIGER 口径）：每用户最后 1 个交互做测试、倒数第 2 个做验证
     → 与 TIGER 论文指标直接可比（学术锚点）
  2. 时间切分（工业口径，复用 RecDataset）：全局 80/10/10 按时间
     → 模拟工业「未来数据验证」，无未来信息泄漏
  两者数字不可直接比：leave-one-out 测试集是每用户 1 个正样本（全库排序），
  时间切分测试集是时间窗内全部交互。

多行为字段（D-103，HSTU token 化输入，M2 使用）：
  - rating：1-5 分 → 行为类型 token（评分等级）
  - 时间间隔：相邻交互的 Δt → 分桶 token（会话/长时兴趣区分）
"""
import gzip
import json
import os
import urllib.request

import numpy as np
import pandas as pd

# McAuley 2014 版官方源（snap.stanford.edu，TIGER 论文同源）
REVIEW_URL = ("http://snap.stanford.edu/data/amazon/productGraph/"
              "categoryFiles/reviews_Beauty_5.json.gz")
META_URL = ("http://snap.stanford.edu/data/amazon/productGraph/"
            "categoryFiles/meta_Beauty.json.gz")

# 工作区 TIGER 复现仓库的映射文件（对齐 ID 映射，保证指标可比）
# 从工作区根目录解析（脚本位置向上三级 = 项目实践目录的上级）
_HERE = os.path.dirname(os.path.abspath(__file__))
_WS_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", "..", ".."))
TIGER_ITEM_MAP = os.path.join(
    _WS_ROOT, "官方开源代码", "TIGER-复现-XiaoLongtaoo",
    "data", "Beauty", "item_mapping.npy")
TIGER_USER_MAP = os.path.join(
    _WS_ROOT, "官方开源代码", "TIGER-复现-XiaoLongtaoo",
    "data", "Beauty", "user_mapping.npy")

# 数据目录锚定到脚本所在目录（genrec/data/），与运行位置无关
RAW_DIR = os.path.join(_HERE, "raw")
OUT_DIR = os.path.join(_HERE, "beauty")


def _download(url: str, path: str):
    """下载（带本地缓存：文件已存在则跳过）"""
    if os.path.exists(path):
        print(f"[cache] {path} 已存在，跳过下载")
        return
    print(f"[download] {url} -> {path}")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    urllib.request.urlretrieve(url, path)


def load_beauty_reviews(raw_dir=RAW_DIR):
    """读取 2014 版 Beauty 5-core 评论 → DataFrame
    列：user_raw, item_raw, ts, rating, review_text
    （5-core 已由官方预处理：用户和物品均 ≥5 次交互，无需再过滤）"""
    gz = os.path.join(raw_dir, "reviews_Beauty_5.json.gz")
    _download(REVIEW_URL, gz)
    rows = []
    with gzip.open(gz, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows.append({
                "user_raw": r["reviewerID"],
                "item_raw": r["asin"],
                "ts": int(r["unixReviewTime"]),
                "rating": float(r["overall"]),
                "review_text": r.get("reviewText", ""),
            })
    return pd.DataFrame(rows)


def load_beauty_meta(raw_dir=RAW_DIR):
    """读取物品元数据（title/brand/categories/price）→ DataFrame
    M2 语义 ID 的 RQ-VAE 输入（title+brand+categories 拼接文本）

    ⚠️ 2014 版 meta 是 Python dict 字面量（单引号），不是标准 JSON——
    与 TIGER 复现仓库 process.ipynb 一致用 eval() 解析（官方数据格式如此）。
    """
    gz = os.path.join(raw_dir, "meta_Beauty.json.gz")
    _download(META_URL, gz)
    rows = []
    with gzip.open(gz, "rt", encoding="utf-8") as f:
        for line in f:
            m = eval(line)  # noqa: S307（官方数据是 Python 字面量，非 JSON）
            cats = m.get("categories", [[]])
            # categories 是嵌套列表 [['Beauty','Makeup',...]]，取最深层路径拼接
            cat_str = "/".join(cats[0]) if cats and cats[0] else ""
            rows.append({
                "item_raw": m.get("asin"),
                "title": m.get("title", "") or "",
                "brand": m.get("brand", "") or "",
                "categories": cat_str,
                "price": m.get("price"),
            })
    return pd.DataFrame(rows)


def build_interactions(reviews: pd.DataFrame):
    """原始 ID → 连续整数 ID（从 1 开始，0 保留给 padding）

    对齐策略（D-103）：优先加载工作区 TIGER 复现仓库的映射文件，
    保证 item_id 与 TIGER 复现完全一致（指标可比的前提）；
    映射文件缺失时按首次出现顺序重建（与 TIGER process.ipynb 逻辑一致）。
    """
    if os.path.exists(TIGER_ITEM_MAP) and os.path.exists(TIGER_USER_MAP):
        item_map = np.load(TIGER_ITEM_MAP, allow_pickle=True).item()
        user_map = np.load(TIGER_USER_MAP, allow_pickle=True).item()
        print(f"[align] 已加载 TIGER 复现仓库映射："
              f"{len(user_map)} users / {len(item_map)} items")
    else:
        item_map, user_map = {}, {}
        for u in reviews["user_raw"]:
            if u not in user_map:
                user_map[u] = len(user_map) + 1
        for i in reviews["item_raw"]:
            if i not in item_map:
                item_map[i] = len(item_map) + 1
        print("[warn] TIGER 映射文件缺失，按首次出现顺序重建")

    df = reviews.copy()
    df["user_id"] = df["user_raw"].map(user_map)
    df["item_id"] = df["item_raw"].map(item_map)
    # 映射后可能有少量 asin 不在映射内（5-core 边界），丢弃并报告
    n_before = len(df)
    df = df.dropna(subset=["user_id", "item_id"])
    if len(df) < n_before:
        print(f"[warn] 丢弃 {n_before - len(df)} 条映射外交互")
    df["user_id"] = df["user_id"].astype(int)
    df["item_id"] = df["item_id"].astype(int)
    return df, user_map, item_map


def leave_one_out_split(interactions: pd.DataFrame):
    """TIGER 口径切分：每用户按时间排序，最后 1 个 → test，倒数第 2 个 → val

    返回 (train_df, val_df, test_df)，每个是 [user, history, target]：
      train: history = 序列[:-3], target = 序列[-3]
      val:   history = 序列[:-2], target = 序列[-2]
      test:  history = 序列[:-1], target = 序列[-1]
    （与 TIGER process.ipynb 的 prepare_data 逐字对齐）
    """
    seqs = {}
    for user, group in interactions.sort_values("ts").groupby("user_id"):
        seqs[user] = group["item_id"].tolist()

    def _make(cut: int):
        rows = []
        for user, seq in seqs.items():
            if len(seq) < cut + 1:      # 序列太短，该 phase 无样本
                continue
            rows.append({"user": user,
                         "history": seq[:-cut - 1] if cut > 0 else seq[:-1],
                         "target": seq[-cut - 1]})
        return pd.DataFrame(rows)

    return _make(2), _make(1), _make(0)


def build_multibehavior_tokens(interactions: pd.DataFrame,
                               dt_bins=(3600, 86400, 7 * 86400)):
    """多行为 token 化（D-103，M2 HSTU 输入）

    每条交互附加两个 token id：
      - rating_token：int(rating)（1-5，行为类型：评分等级）
      - dt_token：与上一交互的时间间隔分桶（0:同会话<1h / 1:当日 / 2:周内 / 3:更久）
    与 HSTU 论文「动作类型 + 时间戳」token 化对齐（arXiv:2402.17152 §3.1）。
    """
    df = interactions.sort_values(["user_id", "ts"]).copy()
    df["dt"] = df.groupby("user_id")["ts"].diff().fillna(np.inf)
    df["dt_token"] = np.digitize(df["dt"], dt_bins)          # 0..3
    df["rating_token"] = df["rating"].astype(int)            # 1..5
    return df


def prepare_beauty(raw_dir=RAW_DIR, out_dir=OUT_DIR):
    """一键预处理：下载 → 交互表 → 双口径切分 → 多行为 token → 落盘 parquet"""
    os.makedirs(out_dir, exist_ok=True)
    reviews = load_beauty_reviews(raw_dir)
    interactions, user_map, item_map = build_interactions(reviews)

    # 数据报告（基尼系数/序列长度，EXP-001 第一张表）
    n_users = interactions.user_id.nunique()
    n_items = interactions.item_id.nunique()
    print(f"[stats] {n_users} users / {n_items} items / {len(interactions)} events")

    # leave-one-out（TIGER 口径）
    train, val, test = leave_one_out_split(interactions)
    train.to_parquet(os.path.join(out_dir, "train_l1o.parquet"), index=False)
    val.to_parquet(os.path.join(out_dir, "val_l1o.parquet"), index=False)
    test.to_parquet(os.path.join(out_dir, "test_l1o.parquet"), index=False)
    print(f"[l1o] train {len(train)} / val {len(val)} / test {len(test)}")

    # 多行为 token（M2 输入）
    mb = build_multibehavior_tokens(interactions)
    mb.to_parquet(os.path.join(out_dir, "interactions_multibehavior.parquet"),
                  index=False)

    # 物品元数据（M2 语义 ID 输入）
    meta = load_beauty_meta(raw_dir)
    meta = meta[meta["item_raw"].isin(item_map)].copy()
    meta["item_id"] = meta["item_raw"].map(item_map)
    meta.to_parquet(os.path.join(out_dir, "item_meta.parquet"), index=False)
    print(f"[meta] {len(meta)} items with metadata")

    return {"n_users": n_users, "n_items": n_items,
            "n_events": len(interactions),
            "l1o": (len(train), len(val), len(test))}


if __name__ == "__main__":
    stats = prepare_beauty()
    print(json.dumps(stats, indent=2))
