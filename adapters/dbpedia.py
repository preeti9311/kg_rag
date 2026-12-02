"""Head2Tail / DBpedia KG adapter with SQLite caching and live SPARQL (urllib fallback)."""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from utils.cache import SQLiteCache
from .base import EntityInfo, KGAdapter, Triple

DEFAULT_DBPEDIA_ENDPOINT = "https://dbpedia.org/sparql"
DEFAULT_DBPEDIA_LOOKUP = "https://lookup.dbpedia.org/api/search"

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
  FILTER(?p != <http://dbpedia.org/ontology/wikiPageWikiLink> &&
         ?p != <http://dbpedia.org/ontology/wikiPageDisambiguates> &&
         ?p != <http://dbpedia.org/ontology/wikiPageRedirects> &&
         ?p != <http://dbpedia.org/ontology/wikiPageID> &&
         ?p != <http://dbpedia.org/ontology/wikiPageLength> &&
         ?p != <http://dbpedia.org/ontology/wikiPageRevisionID>)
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


def _http_sparql_query(endpoint: str, query: str, timeout: int = 15) -> Optional[Dict[str, Any]]:
    """Execute SPARQL query via SPARQLWrapper if available, else stdlib urllib."""
    try:
        from SPARQLWrapper import JSON, SPARQLWrapper  # type: ignore

        sparql = SPARQLWrapper(endpoint)
        sparql.setTimeout(timeout)
        sparql.setQuery(query)
        sparql.setReturnFormat(JSON)
        return sparql.query().convert()
    except ImportError:
        try:
            params = urllib.parse.urlencode({"query": query, "format": "application/sparql-results+json"})
            req = urllib.request.Request(
                f"{endpoint}?{params}",
                headers={"Accept": "application/sparql-results+json", "User-Agent": "kg-rag-btp/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None
    except Exception:
        return None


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
    """DBpedia adapter for Head2Tail and real-time SPARQL QA with SQLite caching."""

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

    def search_entities(self, mention: str, limit: int = 10) -> List[str]:
        """Search live DBpedia Lookup API (or local pool if offline) for candidate entity names."""
        if self.offline_only:
            m = mention.lower().strip()
            return [e for e in self._entities if m in e.lower()][:limit]

        def _fetch() -> Optional[List[str]]:
            try:
                params = urllib.parse.urlencode({"query": mention, "maxResults": limit, "format": "JSON"})
                req = urllib.request.Request(
                    f"{DEFAULT_DBPEDIA_LOOKUP}?{params}",
                    headers={"Accept": "application/json", "User-Agent": "kg-rag-btp/1.0"},
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                docs = payload.get("docs", [])
                names: List[str] = []
                for d in docs:
                    lbl = d.get("label") or []
                    name = lbl[0] if isinstance(lbl, list) and lbl else str(lbl)
                    if not name:
                        res = d.get("resource") or []
                        name = _clean_label(res[0]) if res else ""
                    clean = re.sub(r"<[^>]+>", "", str(name)).strip()
                    if clean:
                        names.append(clean)
                if names:
                    return list(dict.fromkeys(names))
            except Exception:
                pass

            # Fallback: live SPARQL label search on dbpedia.org/sparql
            safe = mention.replace('"', "").strip()
            if not safe:
                return []
            sparql_q = (
                "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> "
                "PREFIX dbo: <http://dbpedia.org/ontology/> "
                f"SELECT DISTINCT ?label WHERE {{ ?s a ?t ; rdfs:label ?label . "
                f"FILTER(LANG(?label) = 'en' && CONTAINS(LCASE(STR(?label)), LCASE(\"{safe}\"))) }} "
                f"LIMIT {limit}"
            )
            res = _http_sparql_query(self.endpoint, sparql_q, timeout=12)
            if not res:
                return None
            bindings = res.get("results", {}).get("bindings", [])
            return list(dict.fromkeys(b["label"]["value"] for b in bindings if b.get("label", {}).get("value")))

        if self.cache is not None:
            res = self.cache.get_or_compute(f"dbpedia::lookup::{mention}::{limit}", _fetch)
            return res or []
        return _fetch() or []

    def _query_sparql_neighbors(self, eid: str) -> Optional[List[Triple]]:
        if self.offline_only:
            return []
        uri = _uri_from_name(eid)
        query = _ENTITY_NEIGHBOR_SPARQL.format(uri=uri, limit=self.sparql_limit)
        res = _http_sparql_query(self.endpoint, query, timeout=15)
        if res is None:
            return None
        bindings = res.get("results", {}).get("bindings", [])
        triples: List[Triple] = []
        for b in bindings:
            s = _clean_label(b["sLabel"]["value"])
            p = _clean_label(b["pLabel"]["value"])
            o = _clean_label(b["oLabel"]["value"])
            if s and p and o:
                triples.append((s, p, o))
        return list(dict.fromkeys(triples))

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
