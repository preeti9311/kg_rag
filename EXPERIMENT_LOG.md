# Experiment Log

All experimental runs are tracked here with exact execution status, configuration, hardware, and verified outputs only.

---

## Executed Runs (Verified from Kaggle Notebook `btp-main_(4).ipynb`)

| Exp ID | Method | Dataset / Split | N | Context Budget | A (Any Gold) | Strict Gold | H (Hallucination) | M (Missed) | T (A - H) | Mean F1 | Gold in Ctx | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `EXP-000` | QLoRA 10-step smoke test | Synthetic / Phase 0 | 10 steps | seq=1024 | — | — | — | — | — | — | — | COMPLETED (loss=2.2165, trainable=0.0848%; peak VRAM not logged) |
| `EXP-001` | Naive 1-hop KG-RAG (Pilot) | WebQSP `val` (subset) | 5 | 800 tok | 60.0% | 60.0% | 0.0% | 40.0% | +60.0% | — | — | COMPLETED (pilot only) |
| `EXP-002` | Naive 2-hop KG-RAG (Alphabetical) | WebQSP `val` | 246 | 800 tok | 23.17%* | 8.54% | 11.79% | 65.04% | +11.38% | — | — | COMPLETED (*8.54% Correct + 14.63% Partial) |
| `EXP-003` | Ranked 2-hop v2 (Old Prompt) | WebQSP `val` | 246 | 3000 tok | 62.20% | 41.90% | 31.30% | 6.50% | +30.90% | 52.10% | 86.60% | COMPLETED (Cell 45 mutually-exclusive metrics; peak GPU 5.55 GB) |
| `EXP-004` | Ranked 2-hop v3 (Improved Prompt) | WebQSP `val` (subset) | 30 | 3000 tok | 80.00% | 56.67% | 16.67% | 3.33% | +63.33% | 63.70% | — | COMPLETED (paired comparison vs v2) |
| `EXP-005` | Ranked 2-hop v3 (Improved Prompt) | WebQSP `val` | 246 | 3000 tok | 71.54% | 49.59% | 22.76% | 5.69% | +48.78% | 54.67% | 86.59% | COMPLETED (Cell 56; 41 reasoning + 15 retrieval hallucinations) |
| `EXP-EL-001` | Exact Substring EL Baseline | WebQSP `val` | 246 | — | 67.07% Top-1 | — | — | — | — | — | — | COMPLETED (165/246) |
| `EXP-EL-002` | Token Match EL V1.1 + Alias Seed | WebQSP `val` | 246 | — | 67.89% Exact / 71.95% Alias-Norm | — | — | — | — | — | — | COMPLETED (Cand Recall 77.64%) |

---

## Pending Runs (Queued for Kaggle T4 Execution)

- `EXP-BASE-WEBQSP-TEST`: Naive 1-hop/2-hop, Ranked v3, Tool-Calling, KERAG, ToG on WebQSP `test` (1,628)
- `EXP-BASE-H2T`: Baselines on Head2Tail (DBpedia) Head/Torso/Tail strata
- `EXP-BASE-CRAG`: Baselines on CRAG (KG/API-answerable subset)
- `EXP-M1-*`: Module 1 (Hybrid Entity Linker) evaluation & ablations
- `EXP-M2-*`: Module 2 (Confidence-Aware Expansion) evaluation & $\alpha/\beta/\gamma/\tau$ tuning on `val`
- `EXP-M3-*`: Module 3 (QLoRA CoT Summarizer) training + evaluation
- `EXP-FULL-*`: Full pipeline (`M1 + M2 + M3`) & component ablations across WebQSP, Head2Tail, CRAG
