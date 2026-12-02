"""Configurable Trustworthy KG-RAG pipeline with independently switchable Modules 1, 2, 3."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional, Sequence

from adapters.base import KGAdapter, Triple
from baselines.kerag import KERAGBaseline
from baselines.naive_rag import NaiveKGRAGBaseline
from baselines.ranked_rag import (
    SYSTEM_V3,
    RankedKGRAGBaseline,
    SentenceTransformerRelationScorer,
    retrieve_ranked_triples,
)
from baselines.tog import ToGBaseline
from baselines.tool_calling import ToolCallingKGRAGBaseline
from eval.metrics import contains_answer, normalize_entity
from expand.expander import ConfidenceAwareExpander
from linker.dense_index import BaseDenseEncoder, CharNgramHashEncoder
from linker.hybrid_linker import HybridEntityLinker
from sft.summarizer import CoTSummarizer
from utils.config import ExperimentConfig
from utils.llm import LLMClient, pack_lines_to_budget


class TrustworthyKGRAGPipeline:
    """Modular pipeline supporting baselines, single modules, combinations, and ablations."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        llm: LLMClient,
        rel_scorer: Optional[Callable[[str, Sequence[str]], Dict[str, float]]] = None,
        dense_encoder: Optional[BaseDenseEncoder] = None,
    ):
        self.cfg = cfg
        self.llm = llm
        self.rel_scorer = rel_scorer or SentenceTransformerRelationScorer().score_relations
        self.dense_encoder = dense_encoder or CharNgramHashEncoder()

        self.linker = (
            HybridEntityLinker(
                llm=llm if cfg.modules.m1_use_llm_extraction else None,
                dense_encoder=self.dense_encoder,
                top_k=cfg.retrieval.top_k,
                threshold=cfg.thresholds.entity_linking,
                use_llm_extraction=cfg.modules.m1_use_llm_extraction,
                use_dense_faiss=cfg.modules.m1_use_dense_faiss,
                use_ontology_rerank=cfg.modules.m1_use_ontology_rerank,
            )
            if cfg.modules.use_module1_linker
            else None
        )

        self.expander = (
            ConfidenceAwareExpander(
                rel_scorer=self.rel_scorer,
                llm=llm,
                hops=cfg.retrieval.hops,
                m_preselect=cfg.retrieval.M,
                k_max=cfg.retrieval.K_max,
                alpha=cfg.scoring.alpha,
                beta=cfg.scoring.beta,
                gamma=cfg.scoring.gamma,
                threshold=cfg.thresholds.confidence,
                use_llm_eval=cfg.modules.m2_use_llm_eval,
                use_centrality=cfg.modules.m2_use_centrality,
                merge_duplicates=cfg.modules.m2_merge_duplicate_relations,
                max_neighbors_per_node=cfg.retrieval.max_nb,
            )
            if cfg.modules.use_module2_expand
            else None
        )

        self.cot_summarizer = (
            CoTSummarizer(
                llm=llm,
                budget=cfg.retrieval.context_token_budget,
                max_new_tokens=max(cfg.model.max_new_tokens, 160),
            )
            if cfg.modules.use_module3_cot_sft
            else None
        )

    def run_question(
        self,
        qid: str,
        question: str,
        oracle_entities: Sequence[str],
        adapter: KGAdapter,
        gold_answers: Optional[Sequence[str]] = None,
        candidate_pool: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        method = self.cfg.method
        if method == "naive_1hop":
            return NaiveKGRAGBaseline(self.llm, hops=1, context_token_budget=800, max_new_tokens=40).run_question(
                qid, question, oracle_entities, adapter, gold_answers
            )
        if method == "naive_2hop":
            return NaiveKGRAGBaseline(self.llm, hops=2, context_token_budget=800, max_new_tokens=40).run_question(
                qid, question, oracle_entities, adapter, gold_answers
            )
        if method in ("ranked_v2", "ranked_v3") and not (
            self.cfg.modules.use_module1_linker
            or self.cfg.modules.use_module2_expand
            or self.cfg.modules.use_module3_cot_sft
        ):
            pv = "v2" if method == "ranked_v2" else "v3"
            return RankedKGRAGBaseline(
                self.llm,
                rel_scorer=self.rel_scorer,
                prompt_version=pv,
                budget=self.cfg.retrieval.context_token_budget,
                max_new_tokens=self.cfg.model.max_new_tokens,
                n_expand=self.cfg.retrieval.n_expand,
                max_nb=self.cfg.retrieval.max_nb,
            ).run_question(qid, question, oracle_entities, adapter, gold_answers)
        if method == "tool_calling":
            return ToolCallingKGRAGBaseline(self.llm).run_question(
                qid, question, oracle_entities, adapter, gold_answers
            )
        if method == "kerag":
            return KERAGBaseline(
                self.llm, hops=self.cfg.retrieval.hops, budget=self.cfg.retrieval.context_token_budget
            ).run_question(qid, question, oracle_entities, adapter, gold_answers)
        if method == "tog":
            return ToGBaseline(
                self.llm, depth=self.cfg.retrieval.hops, budget=self.cfg.retrieval.context_token_budget
            ).run_question(qid, question, oracle_entities, adapter, gold_answers)

        # -------- Modular Trustworthy KG-RAG Path (M1 / M2 / M3 independently switchable) --------
        t_start = time.time()
        el_correct: Optional[bool] = None
        if self.linker is not None:
            link_res = self.linker.link(question, adapter, candidate_pool=candidate_pool)
            seeds = link_res.selected_entities
            gold_norm = {normalize_entity(g) for g in oracle_entities if normalize_entity(g)}
            el_correct = any(normalize_entity(s) in gold_norm for s in seeds) if gold_norm else None
        else:
            seeds = list(oracle_entities)

        # Retrieval: Module 2 (Confidence-Aware Expansion) or baseline Ranked retrieval
        if self.expander is not None:
            exp_res = self.expander.expand(question, seeds, adapter)
            triples: list[Triple] = exp_res.clean_triples
            n_cand = exp_res.n_candidates_raw
        else:
            scored = retrieve_ranked_triples(
                adapter=adapter,
                question=question,
                seed_entities=seeds,
                rel_scorer=self.rel_scorer,
                n_expand=self.cfg.retrieval.n_expand,
                max_nb=self.cfg.retrieval.max_nb,
            )
            triples = [t for _, t in scored]
            n_cand = len(scored)

        # Summarization: Module 3 (CoT Summarizer) or V3 Grounded Generator
        if self.cot_summarizer is not None:
            out = self.cot_summarizer.summarize(qid, question, triples, gold_answers=gold_answers)
        else:
            lines = [f"{h} | {r} | {t}" for h, r, t in triples]
            kept, ctx_tokens = pack_lines_to_budget(
                lines, self.llm.count_tokens, self.cfg.retrieval.context_token_budget
            )
            ctx = "\n".join(kept)
            gold_in_ctx = (
                any(contains_answer(ctx, g) for g in gold_answers)
                if gold_answers is not None
                else None
            )
            if not kept:
                out = {
                    "qid": qid,
                    "question": question,
                    "ctx_triples": 0,
                    "ctx_tokens": 0,
                    "input_tokens": 0,
                    "peak_gpu_gb": 0.0,
                    "latency_seconds": 0.0,
                    "answer": "I don't know",
                    "gold_in_context": gold_in_ctx,
                }
            else:
                gen = self.llm.generate(
                    system_prompt=SYSTEM_V3,
                    user_prompt=f"Question: {question}\n\nKnowledge Graph Facts:\n{ctx}\n\nAnswer:",
                    max_new_tokens=self.cfg.model.max_new_tokens,
                    do_sample=False,
                )
                out = {
                    "qid": qid,
                    "question": question,
                    "ctx_triples": len(kept),
                    "ctx_tokens": ctx_tokens,
                    "input_tokens": gen.input_tokens,
                    "peak_gpu_gb": gen.peak_gpu_memory_gb,
                    "latency_seconds": gen.latency_seconds,
                    "answer": gen.text,
                    "gold_in_context": gold_in_ctx,
                }

        out["entities"] = seeds
        out["oracle_entities"] = list(oracle_entities)
        out["el_correct"] = el_correct
        out["n_candidates"] = n_cand
        out["total_pipeline_seconds"] = round(time.time() - t_start, 4)
        return out
