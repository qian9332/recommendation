# genrec · Unified Generative Recommendation

End-to-end implementation of a **unified generative recommendation system** — a single HSTU-based autoregressive model that replaces the traditional multi-stage funnel (retrieval → ranking → re-ranking), built from scratch on Amazon Beauty.

## Architecture (Six Layers)

```
L1 Semantic ID      RQ-VAE residual quantization + ZCA whitening + trie index
       ↓
L2 Multi-Behavior   expose/click/duration/time unified tokenization
       ↓
L3 HSTU Backbone    pointwise attention / RMSNorm / stochastic length (self-implemented)
       ↓
L4 Distillation     candidate-subspace KD (T²-compensated) + multi-stage schedule + scaling sweep
       ↓
L5 List Generation  whole-list autoregressive + constrained decoding (diversity built-in)
       ↓
L6 Speculative      two-tower draft + HSTU target verification + INT8 + KV cache
```

Each layer solves the previous layer's leftover problem — the six layers form a non-interchangeable dependency chain.

## Layer-to-Code Mapping (six layers, all included)

| Layer | What it does | Code file | Status |
|---|---|---|---|
| L1 Semantic ID | RQ-VAE residual quantization + ZCA whitening + trie | `genrec/models/semantic_id.py` | verified (EXP-002, codebook 0%→100%) |
| L2 Multi-behavior tokens | expose/click/duration/time tokenization | `genrec/data/beauty.py` + `genrec/scripts/run_m2.py --mb` | implemented |
| L3 HSTU backbone | pointwise attention / RMSNorm / stochastic length (self-implemented) | `genrec/models/hstu.py` | verified (m2_hstu.json) |
| L4 Distillation + scaling | candidate-subspace KD (T²) + multi-stage schedule + 36-point sweep | `m3_distill/distill.py` + `m3_distill/scaling_sweep.py` | integration-tested |
| L5 List generation + constraints | whole-list autoregressive + author/category/seen checkers | `genrec/models/constrained_decode.py` | verified (m4_constrained.json) |
| L6 Speculative decoding | two-tower draft + HSTU verify + INT8 + KV cache + benchmark | `m6_serving/speculative.py` | 3-path verified |
| GRPO alignment | group-relative advantage + reward simulator | `m5_grpo/grpo.py` | mechanism-verified |
| Baseline funnel | dual-tower + DIN/MMoE + DPP (comparison / teacher / draft) | `genrec/models/two_tower.py` + `ranking.py` + `dpp.py` | measured (EXP-001) |
| E2E test | data → distill → GRPO → speculative, real data real models | `integration_test.py` | 3.3s all-pass |

## Repository Layout

```
genrec/                    # M1 baseline funnel + M2/M4 (implemented & verified)
├── models/
│   ├── two_tower.py       # dual-tower retrieval (in-batch negatives + logQ correction)
│   ├── ranking.py         # DIN + MMoE ranking (distillation teacher)
│   ├── dpp.py             # DPP greedy MAP re-ranking (baseline for L5 comparison)
│   ├── semantic_id.py     # RQ-VAE + whitening + k-means init (L1)
│   ├── hstu.py            # HSTU backbone, self-implemented (L3, no official code exists)
│   └── constrained_decode.py  # list generation + constraint checkers (L5)
├── data/beauty.py         # Amazon Beauty pipeline (leave-one-out + multi-behavior tokens)
├── scripts/               # run_m1 / run_m2 / run_m4
├── eval/metrics.py        # Recall@K / GAUC / entropy / Gini
└── results/               # measured metrics (JSON)

m3_distill/                # L4: DistillTrainer + STAGES schedule + scaling sweep
m5_grpo/                   # GRPO trainer (group-relative advantage) + reward simulator
m6_serving/                # L6: SpeculativeDecoder + quantize + KV cache + benchmark
integration_test.py        # end-to-end smoke test (real data, real models, ~3s)
docs/实验作业手册.md        # experiment handbook: baselines, per-layer ablation design
```

## Quick Start

```bash
pip install torch pandas numpy pyarrow

# 1. Baseline funnel (M1) — dual-tower + DIN/MMoE + DPP
cd genrec && python scripts/run_m1.py

# 2. HSTU v1 (M2) — semantic ID + next-token pretraining + beam search
python scripts/run_m2.py --epochs 10        # add --mb for multi-behavior tokens

# 3. Constrained list generation (M4)
python scripts/run_m4.py

# 4. End-to-end integration test (distill → GRPO → speculative decoding)
cd .. && python integration_test.py
```

Data (Amazon Beauty) is downloaded automatically on first run of `run_m1.py`.

## Key Results (measured)

| Experiment | Metric | Value |
|---|---|---|
| M1 baseline | Recall@10/100 | 0.0102 / 0.0529 (same magnitude as TIGER paper baseline) |
| Semantic ID | codebook utilization | 0% → 100% (ZCA whitening fix — engineering finding not in the paper) |
| Beam search | Recall@10 vs greedy | 3.5× (greedy wastes 2/3 of hierarchical tokens) |
| Distillation (smoke) | 20-step loss | 3.44 → 1.67, teacher gradients frozen |
| Speculative decoding | accept/reject/fallback paths | all verified, no crash |

Full experiment plan (7 experiments with control-variable design): see `docs/实验作业手册.md`.

## Implementation Notes

- **HSTU is self-implemented** — Meta has not open-sourced it; the three customizations (pointwise aggregation, RMSNorm, stochastic-length attention) follow arXiv:2402.17152.
- **ZCA whitening before RQ-VAE** is a project-specific finding: Beauty embeddings cluster in a narrow cone (mean cosine 0.82), causing codebook collapse; whitening fixes utilization from 0% to 100%. Not mentioned in the TIGER paper.
- **Teacher quality gate**: the initial DIN+MMoE teacher *hurt* the funnel (hit@10 halved — hard-negative training conflicts with retrieval). Must retrain with next-item labels before distillation.
- macOS notes: MPS device requires explicit `device=` on tensor creation; PyTorch quantization engine unavailable on macOS (falls back to FP16).

## References

- HSTU: *Actions Speak Louder than Words* (Meta, ICML 2024, arXiv:2402.17152)
- TIGER: *Recommender Systems with Generative Retrieval* (NeurIPS 2023, arXiv:2305.05065)
- OneRec (Kuaishou, 2025, arXiv:2502.18965) — multi-stage post-training route
- Knowledge Distillation (Hinton et al., 2015, arXiv:1503.02531)
- GRPO (DeepSeekMath, arXiv:2402.03300)
- Speculative Decoding (ICML 2023, arXiv:2211.17192)

## License

MIT
