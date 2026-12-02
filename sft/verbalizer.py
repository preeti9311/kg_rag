"""Subgraph verbalization with CVT n-ary node bridging for Module 3."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from adapters.base import Triple
from baselines.ranked_rag import CVT_RE


def verbalize_subgraph(
    triples: Sequence[Triple],
    bridge_cvt: bool = True,
) -> List[str]:
    """Convert triples into readable evidence lines, bridging 2-hop CVT nodes when possible."""
    if not triples:
        return []

    if not bridge_cvt:
        return [f"({h}, {r}, {t})" for h, r, t in triples]

    # Collect edges incident to CVT nodes to collapse (e1, r1, cvt) + (cvt, r2, e2)
    cvt_in: Dict[str, List[Tuple[str, str]]] = {}
    cvt_out: Dict[str, List[Tuple[str, str]]] = {}
    direct_lines: List[str] = []

    for h, r, t in triples:
        h_cvt = bool(CVT_RE.match(h))
        t_cvt = bool(CVT_RE.match(t))
        if not h_cvt and not t_cvt:
            direct_lines.append(f"({h}, {r}, {t})")
        elif not h_cvt and t_cvt:
            cvt_in.setdefault(t, []).append((h, r))
        elif h_cvt and not t_cvt:
            cvt_out.setdefault(h, []).append((r, t))
        else:
            direct_lines.append(f"({h}, {r}, {t})")

    bridged: List[str] = []
    used_cvts = set()
    for cvt_id, outs in cvt_out.items():
        ins = cvt_in.get(cvt_id, [])
        if ins and outs:
            used_cvts.add(cvt_id)
            for src, r1 in ins[:3]:
                for r2, dst in outs[:6]:
                    bridged.append(f"({src}, {r1} -> {r2}, {dst})")

    # Keep unbridged CVT edges as fallback so no evidence is silently lost
    for h, r, t in triples:
        if (CVT_RE.match(t) and t not in used_cvts) or (CVT_RE.match(h) and h not in used_cvts):
            direct_lines.append(f"({h}, {r}, {t})")

    return list(dict.fromkeys(direct_lines + bridged))
