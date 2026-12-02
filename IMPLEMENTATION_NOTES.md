# Implementation Notes

This document records architectural decisions, bug fixes, and environment constraints discovered while porting the prototype notebook work into the modular `kg_rag` repository.

## 1. Environment Bridge (Local Antigravity <-> Kaggle T4)
- Local development runs on Windows (CPU only, Python 3.13).
- GPU experiments run on Kaggle (Tesla T4 14.56 GB VRAM) by cloning/pulling `https://github.com/preeti9311/kg_rag.git` into `/kaggle/working/kgrag`.
- `utils/paths.py` is updated to support `ON_KAGGLE`, `ON_COLAB`, `KGRAG_DATA_DIR` override, and local project-relative `./data/` paths without failing on missing `/content/drive`.

## 2. Evaluation Metric Standardization (`eval/metrics.py`)
- Fixed the Cell 53/56 discrepancy where `A` and `M` could overlap (`A + H + M = 101.21%`).
- Standardized mutually-exclusive priority:
  1. If `is_abstention(pred)` is `True` (or empty) $\rightarrow$ `Missed` (`A=0, H=0, M=1`).
  2. Else if any gold answer matches $\rightarrow$ `Correct` (`A=1, H=0, M=0`), with `strict_all` tracking whether all gold answers are covered and `f1` tracking set-level token/entity F1.
  3. Else $\rightarrow$ `Hallucination` (`A=0, H=1, M=0`).
- Truthfulness Score $T = A - H$ directly implements Proposal Section 7.2 ($T = 1\cdot A + 0\cdot M - 1\cdot H$).

## 3. Configuration-Driven Modularity
- Every module (`linker`, `expand`, `sft`) is independently switchable via `ExperimentConfig` / YAML configs (`configs/`).
- No module is hardwired to another: e.g., `expand` can take either oracle `q_entities` (to isolate Module 2) or `linker` output (for `M1 + M2` and full pipeline), and `sft` can summarize either `ranked` triples, `keras`/`tog` triples, or `expand` subgraphs.
