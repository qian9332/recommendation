# genrec · 统一生成式推荐系统（个人实现）

> 单模型替代全漏斗：语义 ID + 多行为序列 → HSTU 主干 → 列表级生成 → 投机解码
> 硬件：单张 24GB GPU（RTX 4090 / A10 级）| 数据：MovieLens-10M（时间切分 80/10/10）

## 目录结构（对应正文 0.5 节）

```
genrec/
├── configs/            # 全部实验配置（YAML，一处改处处生效）
├── data/               # 数据管道：样本构建、负采样、多行为序列
├── models/             # 语义ID、HSTU、MoE、列表解码器、双塔、精排
├── training/           # 训练循环、蒸馏、GRPO
├── serving/            # 量化、投机解码、模拟服务、A/B框架
├── eval/               # Recall@K / GAUC / 模拟指标 / ablation汇总
└── scripts/            # 一键运行脚本
```

## 快速开始（M1 基线漏斗）

```bash
pip install torch faiss-cpu pandas numpy

# 1. 数据报告（长尾曲线/序列长度分布）
python scripts/data_report.py

# 2. 双塔召回训练 + faiss 检索评估
python scripts/train_two_tower.py

# 3. 精排（DIN+MMoE）训练
python scripts/train_ranking.py

# 4. 全链路：双塔 top-200 → 精排 → DPP 选 10
python scripts/run_funnel.py
```

## 实现进度

- [ ] M1 data/（时间切分/logQ/next-item）+ 双塔 + 精排 + DPP
- [ ] M2 语义 ID（RQ-VAE 多分辨率）+ 多行为 token 化 + HSTU + MoE
- [ ] M3 蒸馏训练器 + scaling 扫描
- [ ] M4 列表解码器 + 约束解码
- [ ] M5 reward + GRPO（改造 trl）
- [ ] M6 量化/KV缓存/投机解码 + 模拟 A/B

## 依赖的官方代码（不复制，引用）

- `官方开源代码/DeepCTR-Torch`——DIN/MMoE 参考
- `官方开源代码/faiss`——ANN 检索
- `官方开源代码/trl`——GRPOTrainer 改造
- `官方开源代码/vector-quantize-pytorch`——RQ-VAE 参考
- HSTU/OneRec 路线：**自己实现**（无官方开源——差异化资本）
