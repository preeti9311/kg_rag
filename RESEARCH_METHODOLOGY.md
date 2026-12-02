# Research Methodology: Trustworthy Knowledge Graph RAG (KG-RAG)

*(Recovered directly from the BTP Proposal Report, Architecture Diagram, `configs/base.yaml`, `DEVIATIONS.md`, `NOTES.md`, and `btp-main_(4).ipynb`.)*

---

## 1. Problem Statement

Knowledge Graph Retrieval-Augmented Generation (KG-RAG) systems ground Large Language Model (LLM) answers in structured knowledge graphs (KGs). However, existing KG-RAG pipelines suffer from two coupled failure modes:
1. **Entity Linking (EL) Sensitivity & Failure Propagation:** Errors during initial topic entity linking—caused by aliases, abbreviations, typos, partial mentions, or out-of-vocabulary surface forms—propagate directly into downstream graph traversal, retrieving irrelevant subgraphs and causing QA failure or hallucination.
2. **Retrieval Noise vs. Hallucination Trade-off in Multi-Hop Reasoning:** Complex multi-hop queries require 2-hop or 3-hop neighborhood exploration. While unguided multi-hop expansion reduces missed answers (e.g., from ~30% down to ~7% in KERAG ablations), it causes exponential subgraph growth, increasing hallucination rates (e.g., from 11.2% to 20.2%) due to context overloading.

---

## 2. Research Objectives & Questions

**Objectives:**
1. Build a **Hybrid Entity Linker (Module 1)** combining zero-shot LLM mention extraction, dense alias retrieval (FAISS + DPR/Contriever), and ontology-constrained re-ranking.
2. Build a **Confidence-Aware Multi-Hop Expansion Module (Module 2)** that scores edges via semantic relation similarity, single-forward-pass LLM entity relevance, and graph centrality, followed by dynamic threshold pruning ($\tau$).
3. Fine-tune a **Noise-Resilient Chain-of-Thought (CoT) Summarizer (Module 3)** on `Llama-3.1-8B-Instruct` (QLoRA) using step-by-step CoT rationales, noisy-context negatives, and explicit `"I don't know"` abstention triggers.
4. Conduct rigorous comparative benchmarking and ablations across WebQSP, Head2Tail (DBpedia), and CRAG.

**Research Questions:**
- **RQ1:** To what extent does hybrid dense + ontology-constrained entity linking reduce downstream multi-hop retrieval failure compared to lexical/exact matching?
- **RQ2:** Can confidence-scored multi-hop pruning preserve multi-hop answer recall while significantly reducing hallucination rate ($H$) and increasing truthfulness ($T = A - H$)?
- **RQ3:** Does QLoRA CoT fine-tuning with explicit abstention triggers and noisy negatives improve grounded accuracy and abstention calibration over zero-shot prompting?
- **RQ4:** How do individual modules and their combinations generalize across Freebase (WebQSP), DBpedia popularity strata (Head/Torso/Tail in Head2Tail), and API/KG domains (CRAG)?

---

## 3. Hypotheses

- **H1:** Adding Module 1 improves Entity Linking Top-1 accuracy over lexical baselines (67.89% on WebQSP val) and recovers alias/paraphrase failures (e.g., `JFK` $\rightarrow$ `John F. Kennedy`, `farsi` $\rightarrow$ `Persian Language`).
- **H2:** Adding Module 2 reduces reasoning/grounding hallucinations ($H$) relative to unpruned or relation-only ranked retrieval by filtering irrelevant high-degree hub neighbors before generation.
- **H3:** Adding Module 3 increases Truthfulness ($T = A - H$) by teaching the generator to trace multi-hop paths step-by-step and abstain (`"I don't know"`) when evidence is insufficient or corrupted by noise.

---

## 4. Datasets

| Dataset | KG / Source | Scope & Splits | Deviation / Access Note (`DEVIATIONS.md`) |
|---|---|---|---|
| **WebQSP** | Freebase (`rmanluo/RoG-webqsp`) | 4,700 questions (`train`: 2,826, `val`: 246, `test`: 1,628) stored in SQLite `webqsp.db` | Preprocessed per-question Freebase subgraphs (~4,171 avg triples/question) |
| **Head2Tail** | DBpedia | Open-domain SPARQL QA stratified by Head, Torso, and Tail entity popularity; 70/10/20 split via `splits/make_splits.py` | Public SPARQL endpoint + local `SQLiteCache` (`utils/cache.py`), restricted to entities needed by Head2Tail |
| **CRAG** | Meta / KDD Cup 2024 | 5 domains (Movie, Finance, Sports, Music, Encyclopedia) with simple, multi-hop, set, and comparison questions; 70/10/20 split | KG/mock-API-answerable questions only |

---

## 5. Baselines

1. **Naive KG-RAG (1-hop & 2-hop):** Oracle/baseline EL + unranked neighbor retrieval truncated to token budget.
2. **Ranked KG-RAG (`v2` / `v3`):** Dense relation similarity ranking (`Sim(Q, r)`) + CVT-aware 2-hop expansion + zero-shot `Llama-3.1-8B-Instruct` (established in notebook).
3. **Tool-Calling LLM:** ReAct / structured KG tool-calling baseline (`search_entity`, `get_neighbors`, `filter_relation`) with `Llama-3.1-8B-Instruct`.
4. **KERAG (Neighborhood KG-RAG, 2025):** Entity-level 1-hop/2-hop neighborhood retrieval + LLM relation/triple filtering before answer generation.
5. **ToG (Think-on-Graph):** Iterative beam search on KG reasoning paths (width $W$, depth $D$) guided by LLM relation & entity scoring.

---

## 6. Proposed Architecture & Three Modules

```text
Natural Language Question (Q)
  ├──► [Module 1: Hybrid Entity Linker] ──► Linked Entity Node(s) E*
  ├──► [Module 2: Confidence-Aware Multi-Hop Expansion] ──► Clean Subgraph G_sub
  └──► [Module 3: Noise-Resilient CoT Summarizer] ──► Grounded Answer or "I don't know"
```

### Module 1: Hybrid Entity Linker (`linker/`)
1. **Zero-shot LLM Mention Extraction:** Prompts LLM to extract candidate surface mentions (handling aliases, typos, OOV phrases) and expected answer/entity ontology type constraint.
2. **Dense Alias Retrieval:** FAISS (`IndexFlatIP`) over normalized alias embeddings using `facebook/contriever` (or configured dense encoder) returning top-$k$ candidate KG nodes ($k=10$). Also integrates the `train`-derived alias dictionary and lexical IDF signals.
3. **Ontology-Constrained Re-Ranking:** Scores each candidate $c$ using dense similarity, lexical/alias match, and ontology type compatibility (extracted from KG `notable_types` / relation domain prefixes against expected question answer type), selecting $E^*$ above threshold $\theta_{\text{EL}} = 0.7$ (with top-1 fallback or multi-entity support).

### Module 2: Confidence-Aware Multi-Hop Expansion (`expand/`)
1. **Iterative 1-hop & 2-hop Expansion:** Expands from $E^*$ up to $h=2$ hops; **merges duplicate relations** between entity pairs and bridges CVT/unnamed intermediate nodes before scoring.
2. **Edge Confidence Scoring:**
   $$\text{Score}(e_1, r, e_2) = \alpha \cdot \text{Sim}(Q, r) + \beta \cdot \text{LLM\_Eval}(Q, e_2) + \gamma \cdot \text{Centrality}(e_2)$$
   - Default weights (`configs/base.yaml`): $\alpha = 0.4, \beta = 0.3, \gamma = 0.3$ (tunable on `val`).
   - $\text{Sim}(Q, r)$: Cosine similarity between $Q$ and verbalized relation $r$.
   - $\text{LLM\_Eval}(Q, e_2)$: **Single forward pass** over digit-token probabilities (`0`–`9` or `1`–`5` normalized to $[0, 1]$) per `DEVIATIONS.md`, avoiding slow autoregressive generation per edge.
   - $\text{Centrality}(e_2)$: Normalized inverse/log-degree centrality in the local subgraph to balance informative connectors vs. hub flooding.
3. **Dynamic Threshold Pruning:** Retains edges with $\text{Score}(e_1, r, e_2) \ge \tau$ (default $\tau = 0.5$, or adaptive top-$K_{\max}=50$ / quantile fallback if empty), producing clean subgraph $G_{\text{sub}}$.

### Module 3: Noise-Resilient CoT Summarizer (`sft/`)
1. **Subgraph Verbalization:** Serializes $G_{\text{sub}}$ triples cleanly (resolving CVT hops where possible) into structured text prompted with $Q$.
2. **Offline SFT Data Construction (strictly from `train` split):**
   - Positive CoT examples: step-by-step reasoning path over supporting triples $\rightarrow$ grounded answer.
   - `"I don't know"` refusal examples: questions whose retrieved subgraph lacks sufficient evidence (negative sampling / perturbed subgraphs).
   - Noisy-context negatives: gold triples mixed with distracting high-score false edges so the model learns to ignore noise.
3. **QLoRA Fine-Tuning:** `meta-llama/Llama-3.1-8B-Instruct` with 4-bit NF4 + LoRA (`peft`, `trl`), logging peak VRAM (`torch.cuda.max_memory_allocated()`).
4. **CoT Inference:** Generates brief step-by-step rationale followed by final grounded answer or `"I don't know"`.

---

## 7. Evaluation Metrics & Ablation Strategy

**Primary Metrics (Proposal Section 7.2 + Notebook):**
- **Accuracy ($A$):** Proportion of predictions matching gold answer (report both `Any Gold Match` and `Strict All Gold`, plus `Mean F1`).
- **Hallucination Rate ($H$):** Proportion of non-abstained predictions that fail to match any gold answer.
- **Miss Rate ($M$):** Proportion of abstained/refusal predictions (`"I don't know"` or empty). Note: $A + H + M = 1$ (mutually exclusive).
- **Truthfulness Score ($T$):** $T = 1 \times A + 0 \times M - 1 \times H = A - H$.
- **Auxiliary Metrics:** Entity Linking Top-1 / Recall@K, Context Gold Recall, Mean Context Tokens, Latency (sec/q), Peak GPU Memory (GB).

**Ablation Matrix:**
1. Baselines: Naive 1-hop, Naive 2-hop, Ranked v2/v3, Tool-Calling, KERAG, ToG.
2. Single-module additions: `+Module 1`, `+Module 2`, `+Module 3`.
3. Pairwise & Full system: `+M1+M2`, `+M1+M3`, `+M2+M3`, `+M1+M2+M3` (Full Trustworthy KG-RAG).
4. Component ablations: Module 1 (w/o LLM extraction, w/o dense FAISS, w/o ontology re-ranking); Module 2 ($\alpha/\beta/\gamma$ weights, w/o `LLM_Eval`, w/o `Centrality`, varying $\tau$); Module 3 (w/o refusal triggers, w/o noisy negatives).
