"""Stage 3 of Module 1: Ontology-constrained re-ranking of candidate KG entities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from adapters.base import EntityInfo, KGAdapter


@dataclass
class RankedCandidate:
    entity_id: str
    score: float
    dense_score: float
    lexical_score: float
    ontology_score: float
    types: List[str]
    decision: str


ONTOLOGY_SYNONYMS = {
    "film": {"film", "movie", "cinema", "creativework", "director", "starring", "actor", "screenplay"},
    "movie": {"film", "movie", "cinema", "creativework", "director", "starring", "actor"},
    "person": {"person", "people", "human", "actor", "director", "politician", "athlete", "artist", "birthplace"},
    "people": {"person", "people", "human", "actor", "director", "politician", "athlete", "artist"},
    "location": {"location", "place", "populatedplace", "city", "country", "settlement", "airport", "region"},
    "organization": {"organization", "organisation", "company", "university", "college", "band", "group", "government"},
    "music": {"music", "musicalwork", "musicalartist", "band", "album", "song", "artist"},
    "sports": {"sports", "sport", "team", "athlete", "league", "stadium"},
    "book": {"book", "writtenwork", "novel", "author", "literature"},
}


def compute_ontology_compatibility(
    entity_info: EntityInfo,
    expected_types: Sequence[str],
) -> float:
    """Compute [0, 1] compatibility between KG entity types/relations and question type constraints."""
    ent_tokens = set()
    for t in entity_info.types:
        ent_tokens.update(str(t).lower().replace("_", " ").replace(".", " ").replace("/", " ").split())
    for r in entity_info.relations:
        ent_tokens.update(str(r).lower().replace("_", " ").replace(".", " ").split())
    if not ent_tokens:
        # Unlinked or empty KG node with zero relations/types cannot support multi-hop RAG
        return 0.0
    if not expected_types:
        return 0.5

    exp_tokens = set()
    for et in expected_types:
        for tok in str(et).lower().replace("_", " ").split():
            exp_tokens.add(tok)
            exp_tokens.update(ONTOLOGY_SYNONYMS.get(tok, ()))
    if not exp_tokens:
        return 0.5

    overlap = ent_tokens & exp_tokens
    if overlap:
        return min(1.0, 0.70 + 0.30 * min(1.0, len(overlap) / max(1, len(expected_types))))
    return 0.1


def rerank_candidates(
    candidate_ids: Sequence[str],
    adapter: KGAdapter,
    dense_scores: Dict[str, float],
    lexical_scores: Dict[str, float],
    expected_types: Sequence[str],
    threshold: float = 0.7,
    use_ontology: bool = True,
    cross_scores: Optional[Dict[str, float]] = None,
) -> List[RankedCandidate]:
    """Re-rank entity candidates combining dense, lexical, cross-encoder, and ontology signals."""
    ranked: List[RankedCandidate] = []
    seen = set()
    for eid in candidate_ids:
        if eid in seen:
            continue
        seen.add(eid)
        d_sc = max(0.0, min(1.0, float(dense_scores.get(eid, 0.0))))
        l_sc = max(0.0, min(1.0, float(lexical_scores.get(eid, 0.0))))
        info = adapter.entity_info(eid)
        ont_sc = compute_ontology_compatibility(info, expected_types) if use_ontology else 0.5
        x_sc = max(0.0, min(1.0, float((cross_scores or {}).get(eid, max(d_sc, l_sc)))))

        if use_ontology:
            final = 0.35 * d_sc + 0.35 * l_sc + 0.20 * ont_sc + 0.10 * x_sc
        else:
            final = 0.50 * d_sc + 0.50 * l_sc

        decision = "selected" if final >= threshold else ("type_mismatch" if ont_sc < 0.25 else "rejected")
        ranked.append(
            RankedCandidate(
                entity_id=eid,
                score=round(final, 4),
                dense_score=round(d_sc, 4),
                lexical_score=round(l_sc, 4),
                ontology_score=round(ont_sc, 4),
                types=info.types,
                decision=decision,
            )
        )

    ranked.sort(key=lambda c: (-c.score, -c.ontology_score, -c.lexical_score))
    return ranked
