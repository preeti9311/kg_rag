# Trustworthy Knowledge Graph RAG (KG-RAG)

**Project Title:** *Trustworthy Knowledge Graph Retrieval-Augmented Generation (KG-RAG): Enhancing Entity Linking and Confidence-Aware Noise Pruning for Hallucination Reduction*

## Architecture Overview

1. **Module 1 — Hybrid Entity Linker (`linker/`):** Zero-shot LLM mention & ontology-type extraction + FAISS dense alias retrieval (`facebook/contriever`) + ontology-constrained re-ranking.
2. **Module 2 — Confidence-Aware Multi-Hop Expansion (`expand/`):** Iterative 1-hop/2-hop expansion with duplicate-relation merging, edge scoring $\text{Score}(e_1,r,e_2) = \alpha \cdot \text{Sim}(Q,r) + \beta \cdot \text{LLM\_Eval}(Q,e_2) + \gamma \cdot \text{Centrality}(e_2)$ (single-forward-pass digit probabilities), and dynamic threshold pruning ($\tau$).
3. **Module 3 — Noise-Resilient CoT Summarizer (`sft/`):** CVT-bridged subgraph verbalization + QLoRA fine-tuned `meta-llama/Llama-3.1-8B-Instruct` trained on CoT rationales, noisy-context negatives, and explicit `"I don't know"` refusal triggers.

## Repository Structure

```text
kg_rag/
  adapters/         # KGAdapter, FreebaseAdapter (WebQSP), DBpediaAdapter (Head2Tail), CRAGAdapter
  baselines/        # Naive (1/2-hop), Ranked (v2/v3), Tool-Calling, KERAG, ToG
  configs/          # base.yaml
  eval/             # Mutually-exclusive QA metrics (A, H, M, T = A - H, F1) & error analysis
  expand/           # Module 2: confidence scoring, expansion, val tuner
  experiments/      # Modular pipeline, registry, CLI runner, Kaggle suite
  linker/           # Module 1: LLM mention extractor, FAISS dense index, ontology reranker
  notebooks/        # Preserved btp-main_existing.ipynb + turnkey kaggle_experiment_runner.ipynb
  sft/              # Module 3: verbalizer, train-only CoT SFT builder, QLoRA trainer, CoT summarizer
  splits/           # Stratified splitting & zero-leakage validation
  tests/            # Unit & integration tests
  utils/            # Environment-aware paths, YAML/dataclass config, LLM wrapper, seed
```

## Quick Start

### Run Local Unit Tests (CPU)
```bash
python -m unittest discover -s tests -t . -v
```

### Run on Kaggle Tesla T4
Open [notebooks/kaggle_experiment_runner.ipynb](notebooks/kaggle_experiment_runner.ipynb) on Kaggle with GPU T4 and `HF_TOKEN` secret enabled, or run:
```bash
python -m experiments.runner --preset full_kgrag --dataset webqsp --split val --limit 20
```

### Run Real-Time Question Answering (Architecture Pipeline)
```bash
python -m experiments.realtime --backend dbpedia_live --question "Which other films did the director of Titanic direct?"
```

## Documentation
- [PROJECT_AUDIT.md](PROJECT_AUDIT.md)
- [BTP_PROGRESS.md](BTP_PROGRESS.md)
- [RESEARCH_METHODOLOGY.md](RESEARCH_METHODOLOGY.md)
- [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)
- [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md)
- [DEVIATIONS.md](DEVIATIONS.md)
