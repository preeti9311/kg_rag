"""Stage 1 of Module 1: LLM candidate mention extraction + train-derived alias expansion."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

from utils.llm import LLMClient

# High-confidence alias map recovered from train split audit (Notebook Cell 66-67)
DEFAULT_ALIAS_TO_CANONICAL: Dict[str, str] = {
    "jfk": "john f kennedy",
    "pr": "puerto rico",
    "eu": "european union",
    "uk": "united kingdom",
    "lbj": "lyndon b johnson",
    "nz": "new zealand",
    "rfk": "robert f kennedy",
    "hk": "hong kong",
    "fdr": "franklin d roosevelt",
    "usa": "united states of america",
    "us": "united states of america",
    "farsi": "persian language",
    "afl": "american football league",
}

STOP_WORDS: Set[str] = {
    "what", "who", "where", "when", "why", "how", "which", "whom",
    "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "has", "have", "had",
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "from", "by", "with", "and", "or",
    "it", "its", "this", "that", "these", "those", "he", "she", "they", "them", "his", "her",
    "their", "you", "your", "i", "me", "my", "after", "before", "about", "around", "into",
    "than", "then", "as", "during", "through", "over", "under", "up", "down", "can", "could",
    "would", "should", "will", "just", "also", "now", "am",
}

GENERIC_WORDS: Set[str] = STOP_WORDS | {
    "airport", "school", "county", "president", "coach", "head", "currency", "used", "study",
    "speaks", "speak", "played", "play", "won", "winner", "go", "went", "died", "shot",
    "born", "located", "spouse", "parents", "language", "team", "government", "form",
    "field", "major", "degree", "occupation", "position", "office", "role", "member",
    "company", "bank", "university", "college", "city", "state", "country", "nation",
    "episode", "movie", "film", "book", "award", "name", "date", "year", "time", "zone",
    "relation", "property", "class", "topic", "category", "definition", "published",
    "official", "website", "image", "male", "female", "person", "people", "location",
    "place", "entity", "abstract", "non", "agent", "open", "cyc", "nationality", "age", "old",
}

SYSTEM_MENTION_EXTRACTOR = (
    "Extract the main topic entity mentions and expected entity/answer type from the question. "
    "Resolve abbreviations or typos into canonical names when clear (e.g., JFK -> John F. Kennedy). "
    'Return ONLY JSON: {"mentions": ["..."], "entity_types": ["..."], "expected_answer_type": "..."}'
)


@dataclass
class MentionExtraction:
    mentions: List[str] = field(default_factory=list)
    entity_types: List[str] = field(default_factory=list)
    expected_answer_type: str = ""


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFKD", str(text))
    s = s.encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def clean_entity_name(name: str) -> str:
    s = str(name).replace("\\t", " ").replace("\t", " ")
    return re.sub(r"\s+", " ", s).strip()


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    toks = normalize_text(text).split()
    if remove_stopwords:
        return [t for t in toks if t not in STOP_WORDS and len(t) >= 2]
    return toks


def meaningful_tokens(text: str) -> Set[str]:
    return {t for t in tokenize(text) if t not in GENERIC_WORDS and len(t) >= 3}


def infer_heuristic_types(question: str) -> List[str]:
    """Infer coarse Freebase/DBpedia ontology types from question cues."""
    q = normalize_text(question)
    cues = {
        "film": ("film", "movie", "director", "directed", "actor", "actress", "played in", "starred"),
        "location": ("city", "country", "county", "state", "where", "located", "time zone", "airport", "capital", "border"),
        "people": ("who", "born", "died", "married", "spouse", "parents", "president", "coach", "nationality", "old"),
        "music": ("song", "album", "band", "singer", "sing", "music", "composer", "instrument"),
        "sports": ("team", "nba", "nfl", "olympics", "world series", "coach", "play for", "golden boot"),
        "organization": ("company", "university", "college", "school", "airline", "party", "government"),
        "language": ("language", "speak", "speaks", "spoken"),
        "finance": ("currency", "money", "exports", "gdp", "stock"),
        "book": ("book", "novel", "written", "author", "holy book"),
    }
    inferred = [ont for ont, kws in cues.items() if any(f" {kw} " in f" {q} " for kw in kws)]
    return inferred


def extract_mentions_with_llm(question: str, llm: Optional[LLMClient] = None) -> MentionExtraction:
    """Zero-shot LLM mention + ontology type extraction with heuristic fallback."""
    heuristic_types = infer_heuristic_types(question)
    if llm is None:
        return MentionExtraction(
            mentions=_heuristic_mentions(question),
            entity_types=heuristic_types,
            expected_answer_type=heuristic_types[0] if heuristic_types else "",
        )

    gen = llm.generate(
        system_prompt=SYSTEM_MENTION_EXTRACTOR,
        user_prompt=f"Question: {question}\nJSON:",
        max_new_tokens=96,
        do_sample=False,
    )
    match = re.search(r"\{.*\}", gen.text, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            mentions = [str(m).strip() for m in obj.get("mentions", []) if str(m).strip()]
            etypes = [str(t).strip().lower() for t in obj.get("entity_types", []) if str(t).strip()]
            exp_ans = str(obj.get("expected_answer_type", "")).strip().lower()
            if mentions:
                return MentionExtraction(
                    mentions=mentions,
                    entity_types=list(dict.fromkeys(etypes + heuristic_types)),
                    expected_answer_type=exp_ans or (etypes[0] if etypes else ""),
                )
        except Exception:
            pass

    return MentionExtraction(
        mentions=_heuristic_mentions(question),
        entity_types=heuristic_types,
        expected_answer_type=heuristic_types[0] if heuristic_types else "",
    )


def _heuristic_mentions(question: str) -> List[str]:
    norm_q = normalize_text(question)
    words = norm_q.split()
    expanded: List[str] = []
    for alias, canonical in DEFAULT_ALIAS_TO_CANONICAL.items():
        if alias in words:
            expanded.append(canonical)
    core = " ".join(t for t in words if t not in GENERIC_WORDS)
    if core:
        expanded.append(core)
    if not expanded and norm_q:
        expanded.append(norm_q)
    return list(dict.fromkeys(expanded))


def lexical_idf_candidates(
    question: str,
    entity_names: Sequence[str],
    mentions: Sequence[str] = (),
    alias_map: Optional[Dict[str, str]] = None,
    top_k: int = 20,
) -> Dict[str, float]:
    """V1.3.1 IDF-weighted lexical + alias candidate scorer normalized to [0, 1]."""
    aliases = {**DEFAULT_ALIAS_TO_CANONICAL, **(alias_map or {})}
    cleaned = sorted({clean_entity_name(n) for n in entity_names if clean_entity_name(n)})
    if not cleaned:
        return {}

    query_text = " ".join([question, *mentions])
    q_tokens = meaningful_tokens(query_text)
    norm_q = normalize_text(query_text)
    q_words = set(norm_q.split())
    for alias, canonical in aliases.items():
        if set(alias.split()).issubset(q_words):
            q_tokens.update(meaningful_tokens(canonical))

    if not q_tokens:
        q_tokens = set(tokenize(query_text))
    if not q_tokens:
        return {}

    df: Counter = Counter()
    for name in cleaned:
        df.update(meaningful_tokens(name))
    total = max(len(cleaned), 1)
    idf = {tok: math.log(1.0 + total / (1.0 + freq)) for tok, freq in df.items()}

    scores: Dict[str, float] = {}
    q_seq = norm_q.split()
    for name in cleaned:
        e_tokens = meaningful_tokens(name) or set(tokenize(name))
        if not e_tokens:
            continue
        overlap = q_tokens & e_tokens
        if not overlap:
            continue
        cand_cov = len(overlap) / len(e_tokens)
        q_cov = len(overlap) / len(q_tokens)
        w_ov = sum(idf.get(t, 1.0) for t in overlap)
        w_tot = sum(idf.get(t, 1.0) for t in e_tokens)
        w_cov = w_ov / w_tot if w_tot > 0 else 0.0

        e_seq = normalize_text(name).split()
        phrase_match = False
        if len(e_seq) == 1 and len(e_seq[0]) >= 3 and e_seq[0] not in GENERIC_WORDS:
            phrase_match = e_seq[0] in q_seq
        elif len(e_seq) > 1:
            n = len(e_seq)
            phrase_match = any(q_seq[i:i + n] == e_seq for i in range(len(q_seq) - n + 1))

        e_norm = normalize_text(name)
        alias_match = any(
            set(a.split()).issubset(q_words) and (e_norm == c or e_norm == a)
            for a, c in aliases.items()
        )
        raw = 0.30 * cand_cov + 0.35 * q_cov + 0.35 * w_cov
        if phrase_match:
            raw += 0.15
        if alias_match:
            raw += 0.20
        if len(e_tokens) == 1:
            raw -= 0.03
        scores[name] = max(0.0, min(1.0, raw / 1.35))

    ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
    return dict(ranked)
