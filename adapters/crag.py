"""CRAG (Meta / KDD Cup 2024) KG & mock-API adapter (per DEVIATIONS.md)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .base import EntityInfo, KGAdapter, Triple


def load_crag_questions(path: str | Path, kg_only: bool = True) -> List[Dict[str, Any]]:
    """Load CRAG JSON/JSONL benchmark questions across Movie/Finance/Sports/Music/Encyclopedia."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    if p.suffix == ".jsonl":
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        data = json.loads(raw)
        items = data if isinstance(data, list) else data.get("questions", data.get("data", []))

    rows: List[Dict[str, Any]] = []
    for idx, item in enumerate(items):
        source_kind = str(item.get("answer_source") or item.get("interaction_type") or "kg").lower()
        if kg_only and source_kind not in ("kg", "mock_api", "kg_and_api", "api", ""):
            continue
        qid = str(item.get("interaction_id") or item.get("qid") or item.get("id") or f"CRAG-{idx}")
        q = str(item.get("query") or item.get("question") or "").strip()
        ans = item.get("answer") or item.get("answers") or []
        if isinstance(ans, str):
            ans = [ans]
        domain = str(item.get("domain") or "unknown").lower()
        qtype = str(item.get("question_type") or "simple").lower()
        entities = item.get("q_entity") or item.get("entities") or []
        if isinstance(entities, str):
            entities = [entities]
        triples = _extract_triples_from_crag_item(item)
        rows.append({
            "qid": qid,
            "question": q,
            "answer": [str(a) for a in ans],
            "q_entity": [str(e) for e in entities],
            "domain": domain,
            "question_type": qtype,
            "stratum": f"{domain}:{qtype}",
            "triples": triples,
        })
    return rows


def _extract_triples_from_crag_item(item: Dict[str, Any]) -> List[Triple]:
    """Convert CRAG mock-API JSON records or explicit KG triples into (h, r, t) triples."""
    triples: List[Triple] = []
    for t in item.get("triples", item.get("kg_triples", [])):
        if isinstance(t, (list, tuple)) and len(t) == 3:
            triples.append((str(t[0]), str(t[1]), str(t[2])))

    for rec in item.get("search_results", item.get("api_results", [])):
        if not isinstance(rec, dict):
            continue
        subj = str(rec.get("entity") or rec.get("name") or rec.get("title") or "").strip()
        if not subj:
            continue
        for k, v in rec.items():
            if k in ("entity", "name", "title") or v is None:
                continue
            if isinstance(v, list):
                for elem in v[:20]:
                    if elem is not None:
                        triples.append((subj, str(k), str(elem)))
            elif isinstance(v, (str, int, float, bool)):
                triples.append((subj, str(k), str(v)))
    return list(dict.fromkeys(triples))


class CRAGAdapter(KGAdapter):
    """Per-question or multi-question KG adapter over CRAG mock-API / structured KG triples."""

    name = "crag"

    def __init__(self, triples: Optional[Iterable[Triple]] = None, domain: str = ""):
        self.domain = domain
        self._adj: Dict[str, List[Triple]] = {}
        self._entities: Dict[str, str] = {}
        if triples:
            self.load_triples(triples)

    def load_triples(self, triples: Iterable[Triple]) -> None:
        self._adj.clear()
        self._entities.clear()
        for h, r, t in triples:
            triple = (str(h), str(r), str(t))
            self._adj.setdefault(triple[0], []).append(triple)
            if triple[2] != triple[0]:
                self._adj.setdefault(triple[2], []).append(triple)
            self._entities[triple[0]] = triple[0]
            self._entities[triple[2]] = triple[2]

    def aliases(self) -> Iterable[Tuple[str, str]]:
        for eid, label in self._entities.items():
            yield eid, label

    def neighbors(self, eid: str) -> List[Triple]:
        return list(dict.fromkeys(self._adj.get(eid, [])))

    def degree(self, eid: str) -> int:
        return len(self.neighbors(eid))

    def entity_info(self, eid: str) -> EntityInfo:
        nbs = self.neighbors(eid)
        rels = sorted({r for _, r, _ in nbs})[:10]
        types = sorted({t for h, r, t in nbs if h == eid and r.lower() in ("type", "category", "domain")})
        if self.domain and self.domain not in types:
            types.append(self.domain)
        return EntityInfo(id=eid, name=eid, types=types, relations=rels)
