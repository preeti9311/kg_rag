# Project Audit: Trustworthy Knowledge Graph RAG (KG-RAG)

**Audit Date:** 2026-12-02  
**Repository:** `https://github.com/preeti9311/kg_rag.git` (local workspace: `c:\Users\preet\Downloads\btp\kg_rag`)  
**Notebook Inspected:** `btp-main_(4).ipynb` (80 cells, executed on Kaggle Tesla T4)  
**Proposal & Architecture Specs:** BTP Proposal Report & KG-RAG Architecture Diagram

---

## 1. Project Title and Objectives

**Title:** *Trustworthy Knowledge Graph Retrieval-Augmented Generation (KG-RAG): Enhancing Entity Linking and Confidence-Aware Noise Pruning for Hallucination Reduction*

**Team Members:**
1. 2023UCA1812 — Minaksi
2. 2023UCA1824 — Jyotsna
3. 2023UCA1825 — Preeti

**Core Objectives (from Proposal Report):**
1. **Design & Implement a Hybrid Entity Linker (Module 1):** Combine zero-shot LLM entity candidate extraction with dense vector index lookup (FAISS + DPR / Contriever over alias tables) and ontology-constrained re-ranking to reduce entity linking failure propagation.
2. **Develop a Confidence-Aware Multi-Hop Expansion Module (Module 2):** Formulate an edge-confidence scoring metric combining semantic query similarity, LLM relevance evaluation, and graph centrality, followed by dynamic threshold pruning ($\tau$) to suppress multi-hop retrieval noise.
3. **Fine-tune a Noise-Resilient Chain-of-Thought (CoT) Summarizer (Module 3):** Construct an SFT dataset with step-by-step CoT rationales, noisy-context negatives, and explicit `"I don't know"` fallback triggers, and fine-tune `meta-llama/Llama-3.1-8B-Instruct` via LoRA/QLoRA.
4. **Benchmarking & Comparative Evaluation:** Benchmark against baselines (Naive RAG, Tool-calling LLMs, KERAG, ToG) across WebQSP, Head2Tail (DBpedia), and CRAG (Meta / KDD Cup 2024) using Accuracy ($A$), Hallucination Rate ($H$), Miss Rate ($M$), and Truthfulness Score ($T = A - H$).

---

## 2. Research Problem

Two critical limitations in Knowledge Graph-based RAG (highlighted in 2025 KG-RAG literature such as KERAG):
1. **Entity Linking (EL) Sensitivity & Failure Propagation:** Errors in initial topic entity linking (aliases, typos, ambiguous names, out-of-vocabulary mentions) corrupt all downstream multi-hop retrievals.
2. **Retrieval Noise vs. Hallucination Trade-off in Multi-Hop Reasoning:** Expanding from 1-hop to 2-hop/3-hop neighborhoods increases answer coverage (reducing missed answers from ~30% to ~7% in KERAG ablations), but unguided expansion causes exponential triple growth, increasing hallucination rate (from 11.2% to 20.2%) due to context overloading.

---

## 3. Current Architecture

In the GitHub repository (`kg_rag`), the directory scaffold exists:
- `adapters/`: `base.py` (`KGAdapter`, `EntityInfo`), `freebase.py` (`FreebaseAdapter`), `webqsp_store.py` (`build_edge_store`, `hf_rows`), `dbpedia.py` (stub), `crag.py` (stub).
- `splits/`: `make_splits.py` (`three_way`, `check_split`, `save`), `webqsp_split.json`.
- `utils/`: `cache.py` (`SQLiteCache`), `paths.py`, `seed.py` (`set_seed`).
- `configs/`: `base.yaml`.
- `baselines/`, `linker/`, `expand/`, `sft/`, `eval/`: **Empty (`__init__.py` only, 0 bytes)**.
- `tests/`: `test_webqsp_adapter.py` (4 unit tests).

In `btp-main_(4).ipynb`, substantial prototype work was executed interactively in Kaggle (without being refactored into the `kg_rag` Python packages or committed to GitHub).

---

## 4. Existing Implementation (Repo + Notebook)

| Component | Repo (`kg_rag`) Status | Notebook (`btp-main_(4).ipynb`) Status |
|---|---|---|
| Environment & deps | `requirements.txt`, `NOTES.md`, `DEVIATIONS.md`, `configs/base.yaml` | Verified on Kaggle T4 (14.56 GB), PyTorch 2.11.0+cu130, Transformers 5.20.2, bitsandbytes 0.50.2, Llama-3.1-8B-Instruct 4-bit NF4 |
| WebQSP store & adapter | `adapters/webqsp_store.py`, `adapters/freebase.py`, `tests/test_webqsp_adapter.py` | Built `/kaggle/working/kgrag_data/datasets/webqsp.db` (1.0 GB, 4,700 questions, 19,603,209 edges), verified `PRAGMA integrity_check = ok` |
| Splits | `splits/webqsp_split.json` (2826/246/1628) | Verified matching split counts in SQLite (`train=2826, val=246, test=1628`) |
| Naive 1-hop baseline | Not in repo | Pilot on 5 val questions (`naive_kg_rag`, budget=800) |
| Naive 2-hop baseline | Not in repo | Full 246 val run (`naive_kg_rag_2hop`, budget=800, alphabetical ordering) |
| Ranked 2-hop baseline (`v2` & `v3`) | Not in repo | `retrieve_ranked` (`multi-qa-MiniLM-L6-cos-v1`, `N_EXPAND=12`, `MAX_NB=400`, CVT expansion, budget=3000) + `kg_rag_v2` & `kg_rag_v3_prompt` on all 246 val questions |
| Baselines: Tool-calling, KERAG, ToG | Not in repo | Not started |
| Head2Tail (`DBpediaAdapter`) | Stub raising `NotImplementedError` | Not started |
| CRAG (`CRAGAdapter`) | Stub raising `NotImplementedError` | Not started |
| Module 1: Hybrid Entity Linker | Not in repo (`linker/__init__.py` empty) | Lexical matching baselines (`V1`, `V1.1`, `V1.2`), 9 train-derived alias seeds, and `V1.3`/`V1.3.1` diagnostic prototypes on 10 sample questions. Missing LLM extraction, FAISS+Contriever/DPR dense index, and ontology-constrained re-ranking. |
| Module 2: Confidence Expansion | Not in repo (`expand/__init__.py` empty) | Not started (only simple `Sim(Q, r)` ranking in `retrieve_ranked` baseline) |
| Module 3: CoT Summarizer (SFT) | Not in repo (`sft/__init__.py` empty) | Only Phase 0 10-step QLoRA smoke test noted in `NOTES.md` |
| Evaluation module | Not in repo (`eval/__init__.py` empty) | Inline functions in notebook (`normalize_answer`, `is_abstention`, `contains_answer`, `f1_set`, `score_df`, `categorize`) |

---

## 5. Completed Phases

- **Phase 0 (Infrastructure Setup):** Repo initialized, `requirements.txt` pinned, `utils/paths.py`, `utils/seed.py`, `utils/cache.py`, `configs/base.yaml`, `NOTES.md` (10-step QLoRA smoke test), `DEVIATIONS.md`.
- **Phase 1 (WebQSP Data Pipeline):** `adapters/base.py`, `adapters/webqsp_store.py`, `adapters/freebase.py`, `splits/make_splits.py`, `splits/webqsp_split.json`, `tests/test_webqsp_adapter.py` implemented; SQLite database built and verified in Kaggle.
- **Phase 2 (Partial — WebQSP Validation Baselines):** Naive 2-hop (alphabetical, budget=800) and Ranked 2-hop (`v2` and `v3`, budget=3000) evaluated on WebQSP `val` (246 questions) in Kaggle notebook.

---

## 6. Incomplete Phases

- **Baseline Consolidation & Reproducibility:** Notebook baselines (`naive_kg_rag`, `naive_kg_rag_2hop`, `retrieve_ranked` v2/v3) are not yet packaged into `baselines/`, have not been run on WebQSP `test` (1,628 questions), and KERAG / ToG / Tool-calling LLM baselines are missing.
- **Multi-Dataset Adapters:** `DBpediaAdapter` (Head2Tail) and `CRAGAdapter` (CRAG) are unimplemented stubs.
- **Module 1 (Hybrid Entity Linker):** Only lexical candidate generation (`V1.1`, `V1.3.1`) explored; LLM mention extraction, FAISS + Contriever/DPR dense retrieval, and ontology-constrained re-ranking are incomplete.
- **Module 2 (Confidence-Aware Expansion):** Completely unimplemented in code.
- **Module 3 (Noise-Resilient CoT Summarizer):** SFT dataset construction, QLoRA fine-tuning, and CoT evaluation not yet built.
- **Experiment Management, Ablations, Error Analysis, Final Report, Viva Prep:** Incomplete.

---

## 7. Missing Components

1. `eval/metrics.py` & `eval/error_analysis.py` (centralized, bug-free evaluation).
2. `baselines/naive_rag.py`, `baselines/ranked_rag.py`, `baselines/tool_calling.py`, `baselines/kerag.py`, `baselines/tog.py`.
3. `adapters/dbpedia.py` (Head2Tail loader + cached SPARQL) and `adapters/crag.py` (CRAG KG/mock-API adapter).
4. `linker/` (Module 1: LLM extraction, FAISS+Contriever dense alias index, ontology-constrained re-ranker).
5. `expand/` (Module 2: 1-hop/2-hop expansion with duplicate relation merging, $\alpha\cdot\text{Sim}(Q,r) + \beta\cdot\text{LLM\_Eval}(Q,e_2) + \gamma\cdot\text{Centrality}(e_2)$, dynamic pruning $\tau$).
6. `sft/` (Module 3: SFT CoT + refusal + noisy-negative dataset generator, QLoRA trainer capturing peak VRAM, CoT inference).
7. `experiments/` (Config-driven experiment registry, CLI runner, Kaggle runner notebook).
8. `tests/` (Unit tests for metrics, baselines, Module 1, Module 2, Module 3, splits/leakage, adapters).
9. Results directory in repo (`results/` was only on Kaggle `/kaggle/working/kgrag/results/phase2/`, not pushed to GitHub).

---

## 8. Existing Errors and Bugs Found

1. **Metric Mutual-Exclusivity Bug in Notebook Cell 53 / Cell 56 (`score_df`):**
   - In Cell 45 (`evaluate`), abstentions were assigned `"Missed"` first, ensuring $A + H + M = 100\%$.
   - In Cell 53/56 (`score_df`), `A = any_gold_match(pred, gold)` was computed independently of `M = abstained(pred)`, and `abstained` only checked `"i don't know"` (narrower than `ABSTAIN` regex). Consequently, in Cell 56 for `Ranked v2`: `A=63.41% + H=31.30% + M=6.50% = 101.21%` (>100%!).
   - **Fix:** Enforce mutually exclusive classification: if `is_abstention(pred)` $\rightarrow$ `Missed` ($A=0, H=0, M=1$); else if match $\rightarrow$ `Correct` ($A=1, H=0, M=0$); else $\rightarrow$ `Hallucination` ($A=0, H=1, M=0$).
2. **Duplicate-check / `val` bug in Cell 77:**
   - Cell 77 queried `WHERE split = 'validation'` and returned 0 rows because `webqsp_store.py` normalizes `"validation"` to `"val"` (fixed in Cell 78).
3. **Tokenization Sequence Length Warning in Cell 36 (`naive_kg_rag_2hop`):**
   - Full context string of 4,600+ triples was tokenized before slicing `[:800]`, producing `Token indices sequence length is longer than the specified maximum sequence length (143520 > 131072)`.
   - **Fix:** Tokenize line-by-line (as done in `retrieve_ranked` Cell 41) and stop once budget is reached.
4. **Environment Path Portability (`utils/paths.py`):**
   - `utils/paths.py` only checks `ON_KAGGLE` and defaults to `/content/drive/MyDrive/kgrag_data` (Colab), calling `os.makedirs` at import time. On local Windows/Linux environments, importing `utils.paths` tries to create `/content/drive/...`.
   - **Fix:** Detect `ON_KAGGLE`, `ON_COLAB`, else default to `<repo_root>/data` (or `KGRAG_DATA_DIR` env var).
5. **Performance & Interface Gaps in `adapters/freebase.py`:**
   - `degree(eid)` fetches all neighbor rows via `_NB` and computes `len(...)` instead of a SQL `COUNT(*)`.
   - No helper for entity ontology types (`common.topic.notable_types` / relation domain prefixes) needed by Module 1's ontology-constrained re-ranking.
   - `FreebaseAdapter.aliases()` iterates over all entities across all splits (`train/val/test`). Note: while KG entities are shared world knowledge, alias dictionaries/training pairs extracted from questions must strictly use the `train` split only (as done in Cell 65–67) to prevent test leakage.
6. **CSV Boolean Parsing Fragility (`gold_in_context`):**
   - Cell 57 needed a manual `parse_bool` workaround because `pd.read_csv` mixed strings/bools across checkpoints.
7. **CVT IDs Leaking into Generated Answers:**
   - Observed in Cell 55 (`[120/246]`, `[128/246]`): model outputs opaque Freebase MIDs like `m.010g6vfx` when CVT intermediate nodes are included directly as flat triples without bridging/resolution.
8. **Missing Local Test Runner & Dependencies:**
   - Local Windows environment has Python 3.13.15 without `pytest`, `torch`, `transformers`, `faiss-cpu`, `sentence-transformers`, or NVIDIA GPU. Kaggle CLI is not configured locally.

---

## 9. Dataset and Data Split Details

- **WebQSP (`rmanluo/RoG-webqsp`):**
  - Total: 4,700 questions (`train`: 2,826, `val`: 246, `test`: 1,628).
  - SQLite store (`webqsp.db`): 1,298,306 entities; 6,094 relations; 19,603,209 deduplicated edges; avg 4,170.9 triples/question (min 0, max 10,714, 1 empty graph).
  - Answer coverage in full question graph: `train` 96.07% (2715/2826), `val` 95.53% (235/246), `test` 95.64% (1557/1628).
  - Questions with empty `q_entities`: `train` 0, `val` 1 (`WebQTrn-1466`), `test` 0.
  - Splits verified in `splits/webqsp_split.json`: zero overlap across `train`/`val`/`test`, exact union = 4,700.
- **Head2Tail (DBpedia):** Defined in proposal & `DEVIATIONS.md`; `adapters/dbpedia.py` currently stubbed. Needs dataset loader + cached SPARQL adapter + 70/10/20 stratified split via `splits/make_splits.py` (`three_way`).
- **CRAG (Meta / KDD Cup 2024):** Defined in proposal & `DEVIATIONS.md` (KG/mock-API-answerable questions across Movie, Finance, Sports, Music, Encyclopedia); `adapters/crag.py` currently stubbed. Needs loader + adapter + 70/10/20 stratified split.

---

## 10. Baseline Methodology (Observed in `btp-main_(4).ipynb`)

1. **Naive 1-hop (`naive_kg_rag`):** Uses oracle `q_entity`, retrieves 1-hop neighbors, truncates to 800 tokens, prompts `Llama-3.1-8B-Instruct` (`max_new_tokens=40`, `do_sample=False`).
2. **Naive 2-hop (`naive_kg_rag_2hop`):** Uses oracle `q_entity`, retrieves sorted 1-hop + 2-hop triples, truncates to 800 tokens.
3. **Ranked 2-hop v2 (`kg_rag_v2`):** Encodes question and relation names with `multi-qa-MiniLM-L6-cos-v1`, ranks 1-hop edges by cosine `Sim(Q, r)`, expands top `N_EXPAND=12` entities + up to 40 CVT neighbors (`MAX_NB=400`), scores 2-hop edges as `0.5 * (parent_score + Sim(Q, r2))`, packs top triples into `BUDGET=3000` tokens (`head | relation | tail`), generates with `Llama-3.1-8B-Instruct` (`max_new_tokens=64`, `do_sample=False`).
4. **Ranked 2-hop v3 (`kg_rag_v3_prompt`):** Identical retrieval to v2, paired with structured grounding prompt `SYSTEM_V3`.

---

## 11. Experimental Setup (from `configs/base.yaml` & Notebook)

- **Generator LLM:** `meta-llama/Llama-3.1-8B-Instruct` (4-bit NF4, double quant, `float16` compute).
- **Config (`configs/base.yaml`):** `embedding_model: facebook/contriever`, `seed: 42`, `hops: 2`, `top_k: 10`, `M: 20`, `K_max: 50`, `alpha: 0.4`, `beta: 0.3`, `gamma: 0.3`, `entity_linking: 0.7`, `confidence: 0.5`.
- **Notebook Ranked Retrieval Params:** `multi-qa-MiniLM-L6-cos-v1`, `BUDGET=3000`, `MAX_NEW=64`, `N_EXPAND=12`, `MAX_NB=400`.

---

## 12. Hardware / Software Setup

- **Target Execution Environment (Kaggle):** NVIDIA Tesla T4 (14.56 GB VRAM), 32 GB RAM, 20 GB disk, PyTorch `2.11.0+cu130`, Transformers `5.20.2`, Accelerate `1.15.0`, bitsandbytes `0.50.2`, PEFT `0.21.2`, TRL `1.19.0`, `HF_TOKEN` via `kaggle_secrets`.
- **Local Antigravity Workspace (Windows):** Python `3.13.15` (CPU only; `numpy`, `pandas`, `scikit-learn`, `scipy`, `nltk`, `gensim`, `tqdm`), Git `2.55.0` connected to `origin/main` (`preeti9311/kg_rag.git`). No local GPU or Kaggle CLI configured.

---

## 13. Existing Verified Results (Verbatim from `btp-main_(4).ipynb`)

### QA Results on WebQSP Validation (`N=246`)
| System | Context Budget | A (Any Gold) | Strict (All Gold) | H (Hallucination) | M (Missed) | Mean F1 | Gold in Context | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Naive 1-hop Pilot (`N=5`) | 800 tok | 60.0% | 60.0% | 0.0% | 40.0% | — | — | Pilot only (Cell 23) |
| Naive 2-hop (sorted, `N=246`) | 800 tok | 23.17%* | 8.54% | 11.79% | 65.04% | — | — | *8.54% Correct + 14.63% Partial (Cell 39) |
| Ranked v2 (Old Prompt, `N=246`) | 3000 tok | 62.2%* | 41.9%* | 31.3%* | 6.5%* | 52.1%* | 86.6% | *Cell 45 mutually-exclusive eval; Cell 56 had `A+H+M=101.21%` bug |
| Ranked v3 (Improved Prompt, `N=246`) | 3000 tok | 71.54% | 49.59% | 22.76% | 5.69% | 54.67% | 86.59% | Cell 56 (max peak GPU 5.55 GB in v2) |

### Entity Linking Baseline Results on WebQSP Validation (`N=246`)
| Method | Exact Top-1 | Normalized Top-1 | Alias-Norm Top-1 | Candidate Recall | Alias Cand. Recall |
|---|---:|---:|---:|---:|---:|
| Exact Substring (Cell 62) | 67.07% (165/246) | — | — | — | — |
| Token Match V1.1 (Cell 63/73) | 67.89% (167/246) | 71.14% (175/246) | 71.95% (177/246) | 76.83% (189/246) | 77.64% (191/246) |

---

## 14. Risks and Limitations

1. **Kaggle Runtime Boundary:** Antigravity cannot execute GPU workloads directly on Kaggle; GPU experiments must be packaged cleanly into `kg_rag`, pushed/synced to GitHub (or copied), and executed in Kaggle T4 sessions, with results synced back.
2. **Kaggle Disk & Session Limits:** Kaggle `/kaggle/working` has ~20 GB free disk (`webqsp.db` = 1.0 GB + Llama-3.1-8B 4-bit weights + QLoRA checkpoints). Must manage caches cleanly and checkpoint per-question.
3. **Evaluation Edge Cases:** Normalization stripping hyphens (`1971-10-13` $\rightarrow$ `19711013`) and demonym mismatches (`Bulgaria`/`Bulgarian`) can undercount true matches; any evaluation improvement must be applied uniformly across all baselines and proposed models.
4. **CRAG & Head2Tail Data Access:** CRAG KDD Cup 2024 dataset and DBpedia SPARQL availability require internet/HF/download access inside Kaggle/local setup.

---

## 15. Exact Next Steps

1. Preserve `btp-main_(4).ipynb` under `notebooks/`, fix `utils/paths.py`, add config/logging helpers.
2. Implement `eval/metrics.py` & `eval/error_analysis.py` (fixing the mutual-exclusivity bug and standardizing `A, H, M, T=A-H, F1, Strict`).
3. Refactor and complete `baselines/` (`naive_rag.py`, `ranked_rag.py`, `tool_calling.py`, `kerag.py`, `tog.py`).
4. Implement `adapters/dbpedia.py` (Head2Tail) and `adapters/crag.py` (CRAG) + tests.
5. Implement Module 1 (`linker/`), Module 2 (`expand/`), and Module 3 (`sft/`) with independent config flags.
6. Build `experiments/` registry & runner + turnkey Kaggle notebook (`notebooks/kaggle_experiment_runner.ipynb`) and comprehensive local unit tests.
7. Run all local unit/smoke tests, push/sync to GitHub, and execute GPU evaluations on Kaggle T4.
