"""Head2Tail / DBpedia KG adapter with SQLite caching (per DEVIATIONS.md)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from utils.cache import SQLiteCache
from .base import EntityInfo, KGAdapter, Triple

DEFAULT_DBPEDIA_ENDPOINT = "https://dbpedia.org/sparql"

_ENTITY_NEIGHBOR_SPARQL = """
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
SELECT DISTINCT ?sLabel ?pLabel ?oLabel WHERE {{
  {{
    <{uri}> ?p ?o .
    BIND(<{uri}> AS ?s)
  }}
  UNION
  {{
    ?s ?p <{uri}> .
    BIND(<{uri}> AS ?o)
  }}
  FILTER(!isBlank(?s) && !isBlank(?o))
  FILTER(STRSTARTS(STR(?p), "http://dbpedia.org/ontology/") ||
         STRSTARTS(STR(?p), "http://dbpedia.org/property/") ||
         ?p = rdf:type)
  OPTIONAL {{ ?s rdfs:label ?sl . FILTER(LANG(?sl) = "en") }}
  OPTIONAL {{ ?o rdfs:label ?ol . FILTER(LANG(?ol) = "en") }}
  BIND(COALESCE(STR(?sl), REPLACE(STR(?s), "^.*/", "")) AS ?sLabel)
  BIND(REPLACE(STR(?p), "^.*[/#]", "") AS ?pLabel)
  BIND(COALESCE(STR(?ol), IF(isLiteral(?o), STR(?o), REPLACE(STR(?o), "^.*/", ""))) AS ?oLabel)
}}
LIMIT {limit}
"""


def _uri_from_name(name_or_uri: str) -> str:
    if name_or_uri.startswith("http://") or name_or_uri.startswith("https://"):
        return name_or_uri
    slug = name_or_uri.strip().replace(" ", "_")
    return f"http://dbpedia.org/resource/{slug}"


def _clean_label(s: str) -> str:
    s = re.sub(r"^.*/", "", str(s))
    return s.replace("_", " ").strip()


def load_head2tail_questions(path: str | Path) -> List[Dict[str, Any]]:
    """Load Head2Tail JSON/JSONL records preserving Head/Torso/Tail popularity strata."""
    p = Path(path)
    raw_text = p.read_text(encoding="utf-8")
    if p.suffix == ".jsonl":
        items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    else:
        data = json.loads(raw_text)
        items = data if isinstance(data, list) else data.get("questions", data.get("data", []))

    rows: List[Dict[str, Any]] = []
    for idx, item in enumerate(items):
        qid = str(item.get("qid") or item.get("id") or f"H2T-{idx}")
        q = str(item.get("question") or item.get("query") or "").strip()
        ans = item.get("answer") or item.get("answers") or []
        if isinstance(ans, str):
            ans = [ans]
        q_ent = item.get("q_entity") or item.get("topic_entity") or item.get("entities") or []
        if isinstance(q_ent, str):
            q_ent = [q_ent]
        stratum = str(
            item.get("popularity")
            or item.get("stratum")
            or item.get("tier")
            or item.get("bucket")
            or "unknown"
        ).lower()
        rows.append({
            "qid": qid,
            "question": q,
            "answer": [str(a) for a in ans],
            "q_entity": [str(e) for e in q_ent],
            "stratum": stratum,
            "triples": [tuple(t) for t in item.get("triples", item.get("graph", []))],
        })
    return rows


class DBpediaAdapter(KGAdapter):
    """DBpedia adapter for Head2Tail: supports offline triple stores + cached public SPARQL."""

    name = "dbpedia"

    def __init__(
        self,
        cache_path: Optional[str | Path] = None,
        endpoint: str = DEFAULT_DBPEDIA_ENDPOINT,
        seed_triples: Optional[Iterable[Triple]] = None,
        entity_pool: Optional[Iterable[str]] = None,
        sparql_limit: int = 200,
        offline_only: bool = False,
    ):
        self.endpoint = endpoint
        self.sparql_limit = sparql_limit
        self.offline_only = offline_only
        self.cache = SQLiteCache(cache_path) if cache_path else None
        self._local_adj: Dict[str, List[Triple]] = {}
        self._entities: Dict[str, str] = {}

        if seed_triples:
            for h, r, t in seed_triples:
                self._add_local_triple((str(h), str(r), str(t)))
        if entity_pool:
            for e in entity_pool:
                self._entities[e] = e

    def _add_local_triple(self, triple: Triple) -> None:
        h, _, t = triple
        self._local_adj.setdefault(h, []).append(triple)
        if t != h:
            self._local_adj.setdefault(t, []).append(triple)
        self._entities[h] = h
        self._entities[t] = t

    def _query_sparql_neighbors(self, eid: str) -> Optional[List[Triple]]:
        if self.offline_only:
            return []
        try:
            from SPARQLWrapper import JSON, SPARQLWrapper
        except ImportError:
            return []

        uri = _uri_from_name(eid)
        query = _ENTITY_NEIGHBOR_SPARQL.format(uri=uri, limit=self.sparql_limit)
        try:
            sparql = SPARQLWrapper(self.endpoint)
            sparql.setTimeout(15)
            sparql.setQuery(query)
            sparql.setReturnFormat(JSON)
            res = sparql.query().convert()
            bindings = res.get("results", {}).get("bindings", [])
            triples: List[Triple] = []
            for b in bindings:
                s = _clean_label(b["sLabel"]["value"])
                p = _clean_label(b["pLabel"]["value"])
                o = _clean_label(b["oLabel"]["value"])
                if s and p and o:
                    triples.append((s, p, o))
            return list(dict.fromkeys(triples))
        except Exception:
            # Returning None ensures SQLiteCache._bad() does not poison cache on timeout
            return None

    def aliases(self) -> Iterable[Tuple[str, str]]:
        for eid, label in self._entities.items():
            yield eid, label

    def neighbors(self, eid: str) -> List[Triple]:
        if eid in self._local_adj:
            return list(dict.fromkeys(self._local_adj[eid]))
        if self.offline_only:
            return []
        if self.cache is not None:
            res = self.cache.get_or_compute(
                f"dbpedia::nb::{eid}::{self.sparql_limit}",
                lambda: self._query_sparql_neighbors(eid),
            )
            return res or []
        return self._query_sparql_neighbors(eid) or []

    def degree(self, eid: str) -> int:
        return len(self.neighbors(eid))

    def entity_info(self, eid: str) -> EntityInfo:
        nbs = self.neighbors(eid)
        rels = sorted({r for _, r, _ in nbs})[:10]
        types = sorted({t for h, r, t in nbs if h == eid and r.lower() in ("type", "rdf:type")})[:10]
        return EntityInfo(id=eid, name=_clean_label(eid), types=types, relations=rels)
