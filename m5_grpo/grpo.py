# -*- coding: utf-8 -*-
"""genrec · M5 GRPO 端到端对齐（05-代码开发/m5_grpo/）

GRPO（DeepSeekMath, arXiv:2402.03300 首次提出；DeepSeek-R1 arXiv:2501.12948 发扬）：
  去掉 PPO 的 value model（参数减半），用"同一上下文采样 G 个输出的组内均值"当基线。
  组内相对优势天然适配推荐："同一用户采 G 个列表"——列表间比好坏。

本项目落地（D-102）：trl GRPOTrainer 改造为主；本文件是自研轻量实现，
接口与 trl 对齐（reward 函数注入式），小规模实验用自研、大规模换 trl。

对应文档：项目公式全解.md §5.1/§5.2 / M5 笔记
对应 PPT：L4 之 GRPO 模块（第 20 页）
"""
import torch
import torch.nn.functional as F


# ── Reward 模拟器（公式全解 §5.2）────────────────────────────────────────
class RewardSimulator:
    """多目标加权 reward：CTR + 多样性 + 新颖性（业务旋钮 w）

    Beauty 无线上环境——模拟是唯一选择；权重扫描本身是消融素材。
    """

    def __init__(self, ctr_w=0.5, div_w=0.3, nov_w=0.2):
        self.w = (ctr_w, div_w, nov_w)

    def __call__(self, user, item_list, item_meta):
        """user: 用户历史物品集合（算新颖性）
        item_list: 生成的物品 ID 列表 [K]
        item_meta: {item_id: {"category": c}} 类目元信息
        返回标量 reward
        """
        ctr_w, div_w, nov_w = self.w
        # CTR 分量：模拟点击（相关性 × 位置衰减，正文第 14 章用户反应模型）
        ctr = sum(1.0 / (r + 1) for r in range(len(item_list))) / len(item_list)
        # 多样性分量：类目熵（归一化到 [0,1]）
        cats = [item_meta[i]["category"] for i in item_list]
        import math
        from collections import Counter
        cnt = Counter(cats)
        H = -sum((c / len(cats)) * math.log2(c / len(cats)) for c in cnt.values())
        H_max = math.log2(max(len(set(cats)), 2))
        div = H / H_max
        # 新颖性分量：未看过比例
        nov = sum(1 for i in item_list if i not in user.history) / len(item_list)
        return ctr_w * ctr + div_w * div + nov_w * nov


# ── GRPO 训练器（公式全解 §5.1）──────────────────────────────────────────
class GRPOTrainer:
    """组内相对策略优化：A_i = (r_i − mean) / std，clip + KL 双保险

    用法：
        grpo = GRPOTrainer(policy=hstu, ref=copy(hstu), reward=RewardSimulator())
        for batch in loader:
            loss = grpo.loss(batch)   # 内部完成 G 个列表采样+reward+优势+更新
    """

    def __init__(self, policy, ref, reward_fn, gen_fn,
                 group_size=8, clip_eps=0.2, kl_beta=0.05,
                 list_len=10, beam=8):
        """
        policy:   待训策略（HSTU，SFT 后的 checkpoint）
        ref:      参考策略（SFT checkpoint 冻结副本——KL 锚定防 reward hacking）
        reward_fn: RewardSimulator 实例
        gen_fn:   生成函数 gen_fn(model, user_tokens) -> item_list
                  （用 m4 的 ListDecoder.generate，约束解码在采样内完成）
        group_size G: 每用户采样的列表数（G<4 方差大，取 8）
        """
        self.policy, self.ref = policy, ref
        self.reward_fn = reward_fn
        self.gen = gen_fn
        self.G, self.eps, self.beta = group_size, clip_eps, kl_beta
        self.K = list_len

    @torch.no_grad()
    def _sample_group(self, user_tokens, item_meta):
        """同一用户上下文采样 G 个列表 + 算 reward → [G]"""
        rewards = []
        for _ in range(self.G):
            items = self.gen(self.policy, user_tokens)      # 约束解码采样
            rewards.append(self.reward_fn(user_tokens, items, item_meta))
        return torch.tensor(rewards)

    def _sequence_logprob(self, model, tokens):
        """列表 token 序列的 log 概率（策略梯度的重要性采样比用）"""
        logits = model(tokens)                              # [1, L, V]
        lp = F.log_softmax(logits[:, :-1], dim=-1)
        tgt = tokens[:, 1:]
        return lp.gather(-1, tgt.unsqueeze(-1)).sum()

    def loss(self, batch):
        """batch: 单用户样本（GRPO 逐用户更新——组内比较的单位是用户）
        返回 GRPO 损失（含 clip 与 KL 项）
        """
        user = batch["user"]
        tokens = batch["tokens"]                            # [1, L]

        # ① 组内采样 + reward → 组内相对优势
        rewards = self._sample_group(user, batch["item_meta"])   # [G]
        adv = (rewards - rewards.mean()) / (rewards.std() + 1e-8)  # [G]

        # ② 策略梯度：ρ = π_θ(序列)/π_old(序列)，clip 防单步突变
        # 轻量实现：对组内最优/最差序列做对比更新（正优势推、负优势拉）
        best, worst = adv.argmax(), adv.argmin()
        loss_pg = 0.0
        for idx, sign in ((best, +1), (worst, -1)):
            seq = batch["group_tokens"][idx]                # 该列表的 token 序列
            logp_new = self._sequence_logprob(self.policy, seq)
            logp_old = self._sequence_logprob(
                self.ref, seq).detach() if sign > 0 else None
            if sign > 0:
                rho = torch.exp(logp_new - logp_old)
                clipped = torch.clamp(rho, 1 - self.eps, 1 + self.eps)
                loss_pg = loss_pg - torch.min(
                    rho * adv[idx], clipped * adv[idx])
            else:
                loss_pg = loss_pg + adv[idx].abs() * (-logp_new) * 0.5

        # ③ KL 锚定：π_θ 与 π_ref 的序列分布不能漂太远（防 reward hacking）
        logp_ref = self._sequence_logprob(self.ref, batch["group_tokens"][best])
        logp_pol = self._sequence_logprob(self.policy, batch["group_tokens"][best])
        kl = logp_pol - logp_ref                            # KL 的蒙特卡洛估计

        return loss_pg + self.beta * kl


# ── 对齐方式 ablation（SFT-only vs DPO vs GRPO，正文第 11 章）────────────
def alignment_ablation(eval_fn, configs):
    """三组对照：SFT-only / DPO / GRPO 同口径受控对比

    configs: [{"name": "sft", "run": fn}, ...]——返回各配置的模拟指标表
    （DPO 实现从 trl DPOTrainer 改造，此处只留接口——实验时补）
    """
    results = {}
    for cfg in configs:
        results[cfg["name"]] = cfg["run"]()
    return results
