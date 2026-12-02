"""Real-time end-to-end Trustworthy KG-RAG execution engine & CLI.

Executes the full 3-module architecture on any live question:
  Q -> Module 1 (Hybrid Entity Linker) -> E*
    -> Module 2 (Confidence-Aware Expansion) -> G_sub
    -> Module 3 (Noise-Resilient CoT Summarizer) -> Trustworthy Answer or "I don't know"
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from adapters.base import KGAdapter
from adapters.dbpedia import DBpediaAdapter
from adapters.freebase import FreebaseAdapter
from baselines.ranked_rag import SentenceTransformerRelationScorer, lexical_relation_scorer
from expand.expander import ConfidenceAwareExpander
from linker.dense_index import BaseDenseEncoder, CharNgramHashEncoder
from linker.hybrid_linker import HybridEntityLinker
from sft.summarizer import CoTSummarizer
from sft.verbalizer import verbalize_subgraph
from utils.llm import HuggingFaceLLMClient, LLMClient
from utils.paths import CACHE, default_webqsp_db


@dataclass
class RealtimeTrace:
    question: str
    backend: str
    extracted_mentions: List[str]
    expected_types: List[str]
    entity_candidates: List[Dict[str, Any]]
    linked_entities: List[str]
    n_candidates_raw: int
    n_candidates_merged: int
    kept_edges: List[Dict[str, Any]]
    pruned_edges: List[Dict[str, Any]]
    verbalized_subgraph: List[str]
    raw_cot_output: str
    final_answer: str
    latency_seconds: float


def answer_realtime_question(
    question: str,
    adapter: KGAdapter,
    llm: LLMClient,
    rel_scorer: Optional[Callable[[str, Sequence[str]], Dict[str, float]]] = None,
    dense_encoder: Optional[BaseDenseEncoder] = None,
    candidate_pool: Optional[Sequence[str]] = None,
    el_threshold: float = 0.55,
    alpha: float = 0.4,
    beta: float = 0.3,
    gamma: float = 0.3,
    tau: float = 0.5,
    k_max: int = 50,
    max_new_tokens: int = 160,
) -> RealtimeTrace:
    """Run Module 1 -> Module 2 -> Module 3 on a single live question and return full trace."""
    t0 = time.time()
    scorer = rel_scorer or lexical_relation_scorer
    encoder = dense_encoder or CharNgramHashEncoder()

    # If using live DBpedia without pre-built candidate pool, fetch live lookup candidates
    linker = HybridEntityLinker(
        llm=llm,
        dense_encoder=encoder,
        top_k=10,
        threshold=el_threshold,
    )

    pool = list(candidate_pool) if candidate_pool is not None else None
    if pool is None and isinstance(adapter, DBpediaAdapter) and not adapter.offline_only:
        from linker.mention_extractor import extract_mentions_with_llm

        ext = extract_mentions_with_llm(question, llm=llm)
        live_pool: List[str] = []
        for m in ext.mentions:
            live_pool.extend(adapter.search_entities(m, limit=8))
        if live_pool:
            pool = list(dict.fromkeys(live_pool))

    # Module 1: Hybrid Entity Linker
    link_res = linker.link(question, adapter, candidate_pool=pool)
    e_star = link_res.selected_entities

    # Module 2: Confidence-Aware Multi-Hop Expansion
    is_remote = isinstance(adapter, DBpediaAdapter) and not adapter.offline_only
    expander = ConfidenceAwareExpander(
        rel_scorer=scorer,
        llm=llm,
        m_preselect=5 if is_remote else 20,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        threshold=tau,
        k_max=k_max,
    )
    exp_res = expander.expand(question, e_star, adapter)

    # Module 3: Noise-Resilient CoT Summarizer
    verbalized = verbalize_subgraph(exp_res.clean_triples)
    summarizer = CoTSummarizer(llm=llm, max_new_tokens=max_new_tokens)
    sum_res = summarizer.summarize(
        qid="realtime",
        question=question,
        triples=exp_res.clean_triples,
    )

    return RealtimeTrace(
        question=question,
        backend=adapter.name,
        extracted_mentions=link_res.extraction.mentions if link_res.extraction else [],
        expected_types=link_res.extraction.entity_types if link_res.extraction else [],
        entity_candidates=[
            {
                "entity": c.entity_id,
                "score": c.score,
                "ontology_score": c.ontology_score,
                "decision": c.decision,
            }
            for c in link_res.candidates
        ],
        linked_entities=e_star,
        n_candidates_raw=exp_res.n_candidates_raw,
        n_candidates_merged=exp_res.n_candidates_merged,
        kept_edges=[
            {
                "triple": list(e.triple),
                "hop": e.hop,
                "sim": e.sim_score,
                "llm_eval": e.llm_score,
                "centrality": e.centrality_score,
                "score": e.total_score,
            }
            for e in exp_res.kept_edges
        ],
        pruned_edges=[
            {"triple": list(e.triple), "score": e.total_score}
            for e in exp_res.pruned_edges[:15]
        ],
        verbalized_subgraph=verbalized,
        raw_cot_output=sum_res["raw_cot_output"],
        final_answer=sum_res["answer"],
        latency_seconds=round(time.time() - t0, 3),
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Real-Time Trustworthy KG-RAG Query CLI")
    parser.add_argument("--question", default="", help="Natural language question to answer")
    parser.add_argument("--backend", default="dbpedia_live", choices=["dbpedia_live", "webqsp"])
    parser.add_argument("--qid", default=None, help="Question ID when backend=webqsp")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--lora-path", default=None)
    parser.add_argument("--json", action="store_true", help="Print full trace as JSON")
    args = parser.parse_args(argv)

    llm = HuggingFaceLLMClient.from_pretrained(
        model_name=args.model,
        load_in_4bit=True,
        lora_adapter_path=args.lora_path,
    )
    rel_scorer = SentenceTransformerRelationScorer().score_relations

    if args.backend == "webqsp":
        ad = FreebaseAdapter(default_webqsp_db(), qid=args.qid)
        q_text = args.question or ad.question(args.qid)["question"]
    else:
        ad = DBpediaAdapter(cache_path=f"{CACHE}/dbpedia_realtime.sqlite", offline_only=False)
        q_text = args.question

    try:
        trace = answer_realtime_question(question=q_text, adapter=ad, llm=llm, rel_scorer=rel_scorer)
    finally:
        if hasattr(ad, "close"):
            ad.close()

    if args.json:
        print(json.dumps(asdict(trace), indent=2))
    else:
        print(f"Question: {trace.question}")
        print(f"Module 1 Linked E*: {trace.linked_entities}")
        print(f"Module 2 Subgraph G_sub: {len(trace.kept_edges)} kept / {len(trace.pruned_edges)} pruned")
        print(f"\n{trace.raw_cot_output}")
        print(f"\nFinal Answer: {trace.final_answer} ({trace.latency_seconds}s)")


if __name__ == "__main__":
    main()
