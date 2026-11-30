# Trustworthy Knowledge Graph RAG (KG-RAG)

## Project Overview

This project aims to improve the trustworthiness of Knowledge
Graph Retrieval-Augmented Generation by addressing entity
linking errors and retrieval noise.

## Research Objectives

1. Hybrid Entity Linking
2. Confidence-Aware Multi-Hop Expansion
3. Noise-Resilient Answer Generation
4. Hallucination Reduction through Evidence Grounding

## Proposed Architecture

Question
    ↓
Hybrid Entity Linker
    ↓
Confidence-Aware Knowledge Graph Expansion
    ↓
Noise Pruning
    ↓
Evidence-Grounded Answer Generation
    ↓
Answer or Abstention

## Modules

- Module 1: Hybrid Entity Linker
- Module 2: Confidence-Aware Expansion
- Module 3: Noise-Resilient Summarizer

## Technology Stack

- Python
- PyTorch
- Hugging Face Transformers
- Sentence Transformers
- FAISS
- NetworkX
- PEFT / QLoRA
- Kaggle / Google Colab

## Project Status

Phase 0: Infrastructure Setup
