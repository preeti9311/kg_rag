# BTP Progress Tracker

**Project:** Trustworthy Knowledge Graph Retrieval-Augmented Generation (KG-RAG)  
**Allowed Statuses:** `NOT STARTED` | `IN PROGRESS` | `BLOCKED` | `NEEDS VALIDATION` | `COMPLETED`

| Phase | Task | Status | Notes |
|---|---|---|---|
| Phase 0 | Repository & dependency setup (`requirements.txt`, `configs/base.yaml`, `utils/`) | COMPLETED | `utils/paths.py`, `utils/seed.py`, `utils/config.py`, `utils/llm.py` updated for local + Kaggle portability |
| Phase 0 | QLoRA 10-step smoke test | NEEDS VALIDATION | Logged in `NOTES.md`, peak GPU memory capture added in `sft/trainer.py` |
| Phase 1 | Full project audit (`PROJECT_AUDIT.md`, `BTP_PROGRESS.md`) | COMPLETED | Audited repo, proposal PDF, architecture PDF, and 80-cell notebook |
| Phase 1 | WebQSP SQLite edge store & `FreebaseAdapter` | COMPLETED | Verified in Kaggle + enhanced `degree()`/`subgraph_entities()`/`entity_info()` tested locally |
| Phase 1 | WebQSP split verification (`splits/webqsp_split.json`) | COMPLETED | Zero leakage confirmed (`2826 / 246 / 1628`) |
| Phase 2 | Research methodology specification (`RESEARCH_METHODOLOGY.md`) | COMPLETED | Recovered exact Modules 1, 2, 3, baselines, datasets, metrics |
| Phase 3 | Standardized evaluation metrics & error analysis (`eval/`) | COMPLETED | Mutual-exclusivity bug fixed; verified by `tests/test_eval_metrics.py` |
| Phase 3 | Baselines (`baselines/`: Naive 1/2-hop, Ranked v2/v3, Tool-Calling, KERAG, ToG) | NEEDS VALIDATION | Implemented & tested with MockLLM locally; WebQSP `test` GPU run pending on Kaggle |
| Phase 4 | Head2Tail (`adapters/dbpedia.py` + loader + splits) | NEEDS VALIDATION | Implemented & tested offline; requires Head2Tail dataset file + Kaggle evaluation |
| Phase 5 | CRAG (`adapters/crag.py` + loader + splits) | NEEDS VALIDATION | Implemented & tested on mock-API records; requires CRAG dataset file + Kaggle evaluation |
| Phase 6 | Module 1: Hybrid Entity Linker (`linker/`) | NEEDS VALIDATION | Implemented & tested locally; full Contriever/FAISS + Llama-3.1-8B eval pending on Kaggle T4 |
| Phase 6 | Module 2: Confidence-Aware Multi-Hop Expansion (`expand/`) | NEEDS VALIDATION | Implemented & tested locally; $(\alpha,\beta,\gamma,\tau)$ val tuning + eval pending on Kaggle T4 |
| Phase 6 | Module 3: Noise-Resilient CoT Summarizer & QLoRA SFT (`sft/`) | NEEDS VALIDATION | Implemented & tested locally (leakage guard, CVT bridging, CoT parser); QLoRA training pending on Kaggle T4 |
| Phase 7 | Experiment framework, registry, & Kaggle runner notebook (`experiments/`, `notebooks/`) | COMPLETED | Verified end-to-end with MockLLM; `kaggle_experiment_runner.ipynb` ready |
| Phase 8 | Full comparative evaluation (WebQSP test, Head2Tail, CRAG) | BLOCKED | Blocked on Kaggle T4 GPU runtime (no local GPU or Kaggle CLI configured) |
| Phase 9 | Error analysis & module ablation studies | IN PROGRESS | V3 val error analysis done; automated `summarize_errors()` ready; full ablations await Kaggle T4 run |
| Phase 10 | Code organization, type hints, & unit tests (`tests/`) | COMPLETED | All unit & integration tests passing locally |
| Phase 11 | Final BTP Research Report (23 chapters) | NOT STARTED | Awaits verified Kaggle T4 experimental results across baselines & modules |
| Phase 12 | BTP Presentation slides & `VIVA_PREPARATION.md` | NOT STARTED | Awaits verified Kaggle T4 experimental results |
