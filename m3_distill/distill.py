# -*- coding: utf-8 -*-
"""genrec · M3 蒸馏与多阶段训练（05-代码开发/m3_distill/）

知识蒸馏（Hinton 2015, arXiv:1503.02531）+ OneRec 多阶段路线（arXiv:2502.18965）：
  教师 = M1 精排 DIN+MMoE（ranking.py，重训合格后）
  学生 = M2 HSTU（hstu.py，统一架构 v1）
  蒸馏在候选子空间：教师只对 200 候选打分，学生 logits 抽对应列做 KL
  L = α·KL(教师软化分布 ‖ 学生候选分布) + (1-α)·CE(学生, 真实下一物品)

对应文档：04-深度探讨/蒸馏SFT-内容汇总.md（含数字例子）/ 项目公式全解.md §3.1
对应 PPT：L4 蒸馏收敛（第 19-22 页）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillTrainer:
    """蒸馏 SFT 训练器：学生同时学教师分布（KL）与真实标签（CE）

    用法：
        trainer = DistillTrainer(student_hstu, teacher_dinmmoe, temp=2.0, alpha=0.5)
        for batch in loader:
            loss = trainer.loss(batch)
            loss.backward(); optimizer.step()
    batch 字段（与 run_m1/run_m2 的样本构造对齐）：
        tokens          [B, L]    多行为 token 序列（学生输入）
        user_hist       [B, Lh]   物品 ID 历史（教师输入，0=padding）
        hist_mask       [B, Lh]
        candidate_items [B, C]    候选物品 ID（召回 top-C，C=200）
        target_token    [B]       真实下一物品的语义 ID 首 token（CE 监督）
    """

    def __init__(self, student, teacher, temp=2.0, alpha=0.5):
        """
        temp:  蒸馏温度 T——2.0 起调（太小教师分布近 one-hot 退化硬标签；
               太大分布太平学不到排序。手算例见蒸馏汇总文档 §2.2）
        alpha: KL 权重（= 公式 λ）——0.5 起调，扫描至 0.7（M3 笔记口径）
        """
        self.student, self.teacher = student, teacher
        self.T, self.alpha = temp, alpha
        self.teacher.eval()                       # 教师永远 eval（BN/dropout 关）

    def loss(self, batch):
        B, C = batch["candidate_items"].shape

        # ── 1. 学生前向：HSTU 自回归，取最后位置的下一 token 分布 ──
        s_logits = self.student(batch["tokens"])        # [B, L, V]
        s_logits = s_logits[:, -1]                      # [B, V]

        # ── 2. 教师前向（no_grad）：DIN+MMoE 对 C 个候选逐个打分 ──
        # 教师接口是单候选 [B]，候选维展开成 [B*C] 批量前向
        with torch.no_grad():
            cand = batch["candidate_items"]             # [B, C]
            hist = batch["user_hist"].unsqueeze(1).expand(B, C, -1)   # [B,C,Lh]
            mask = batch["hist_mask"].unsqueeze(1).expand(B, C, -1)
            ctr_logits, _ = self.teacher(
                hist.reshape(B * C, -1), mask.reshape(B * C, -1),
                cand.reshape(-1))                       # [B*C]
            t_scores = ctr_logits.view(B, C)            # [B, C] 教师原始分
            t_dist = torch.softmax(t_scores / self.T, dim=-1)  # 软化教师分布

        # ── 3. KL 蒸馏项（候选子空间）──
        # 学生词表 V 很大（码本+行为 token），教师只对 C 个候选有判断——
        # 用候选的语义 ID 首 token 从学生词表抽出对应 C 列再比
        cand_first_tokens = batch["cand_first_tokens"]  # [B, C] 候选首 token id
        s_cand_logits = torch.gather(
            s_logits, 1, cand_first_tokens)             # [B, C]
        # KL(t ‖ s)：教师分布在前（目标），学生 log 在后——方向不能反（T1 图）
        kd = F.kl_div(
            F.log_softmax(s_cand_logits / self.T, dim=-1),
            t_dist, reduction="batchmean")

        # ── 4. CE 监督项（真实行为目标）──
        ce = F.cross_entropy(s_logits, batch["target_token"])

        # ── 5. 加权总损失（T² 补偿：温度软化让 KL 梯度缩小 1/T²，乘回平衡）──
        return self.alpha * (self.T ** 2) * kd + (1 - self.alpha) * ce


# ── 多阶段训练调度（OneRec 路线：预训练→蒸馏 SFT→GRPO 对齐）──────────────
STAGES = [
    # name        epochs  lr     distill  说明
    ("pretrain",  3,      3e-4,  False),  # 全量 next-token CE，学共现与热度
    ("sft",       2,      1e-4,  True),   # 蒸馏+监督联合（本文件 DistillTrainer）
    ("align",     1,      5e-5,  False),  # GRPO（m5_grpo/grpo.py 接管）
]


def run_stage(stage_cfg, student, teacher, loader, optimizer):
    """执行一个训练阶段——lr 逐阶段递减（粗知识大步快学，精细模仿小步微调）"""
    name, epochs, lr, use_distill = stage_cfg
    trainer = (DistillTrainer(student, teacher)
               if use_distill else None)
    for g in optimizer.param_groups:
        g["lr"] = lr
    student.train()
    step_log = []
    for epoch in range(epochs):
        for batch in loader:
            optimizer.zero_grad()
            if use_distill:
                loss = trainer.loss(batch)
            else:
                logits = student(batch["tokens"])
                loss = F.cross_entropy(
                    logits[:, -1], batch["target_token"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            step_log.append(loss.item())
    return step_log


def steps_to_target(eval_fn, target, max_steps=50000, check_every=500):
    """EXP-003 收敛曲线实验：记录达到目标指标所需步数

    eval_fn: 无参函数返回当前指标（如 Recall@100）
    target:  目标值（如基线的 1.05 倍）
    返回达标步数（未达标返回 None）——三组对照（从零/阶段化lr/蒸馏）的核心度量
    """
    for step in range(check_every, max_steps + 1, check_every):
        if eval_fn() >= target:
            return step
    return None
