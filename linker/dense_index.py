"""Stage 2 of Module 1: Dense Alias Retrieval via FAISS + Contriever/DPR (with CPU fallback)."""

from __future__ import annotations

import hashlib
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


class BaseDenseEncoder:
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError


class ContrieverEncoder(BaseDenseEncoder):
    """Mean-pooled L2-normalized dense encoder (defaults to facebook/contriever)."""

    def __init__(self, model_name: str = "facebook/contriever", device: Optional[str] = None, batch_size: int = 64):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self._model.eval()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        self._ensure_loaded()
        import torch

        if not texts:
            return np.zeros((0, 768), dtype="float32")
        vecs: List[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = list(texts[i : i + self.batch_size])
                enc = self._tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.device)
                out = self._model(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vecs.append(pooled.cpu().numpy().astype("float32"))
        return np.vstack(vecs)


class CharNgramHashEncoder(BaseDenseEncoder):
    """Lightweight deterministic dense encoder (char 3-grams + word tokens) for offline tests."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype="float32")
        for row_idx, text in enumerate(texts):
            s = f" {str(text).lower().strip()} "
            grams = [s[i : i + 3] for i in range(max(0, len(s) - 2))] + s.split()
            for g in grams:
                h = int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=4).digest(), "little")
                mat[row_idx, h % self.dim] += 1.0
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return mat / norms


class DenseAliasIndex:
    """FAISS IndexFlatIP alias index (with NumPy exact dot-product fallback if faiss is absent)."""

    def __init__(self, encoder: Optional[BaseDenseEncoder] = None):
        self.encoder = encoder or CharNgramHashEncoder()
        self.entity_ids: List[str] = []
        self.alias_texts: List[str] = []
        self._vectors: Optional[np.ndarray] = None
        self._faiss_index = None

    def build(self, aliases: Iterable[Tuple[str, str]]) -> None:
        pairs = list(aliases)
        self.entity_ids = [eid for eid, _ in pairs]
        self.alias_texts = [alias for _, alias in pairs]
        if not pairs:
            self._vectors = np.zeros((0, 1), dtype="float32")
            self._faiss_index = None
            return

        vecs = self.encoder.encode(self.alias_texts).astype("float32")
        self._vectors = vecs
        try:
            import faiss  # type: ignore

            idx = faiss.IndexFlatIP(vecs.shape[1])
            idx.add(vecs)
            self._faiss_index = idx
        except ImportError:
            self._faiss_index = None

    def search(self, queries: Sequence[str], top_k: int = 10) -> List[Tuple[str, float]]:
        """Return deduplicated top-k (entity_id, max_cosine_score) across query mentions."""
        if not self.entity_ids or not queries:
            return []
        q_vecs = self.encoder.encode(list(queries)).astype("float32")
        k = min(top_k * 2, len(self.entity_ids))

        best: Dict[str, float] = {}
        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_vecs, k)
            for q_i in range(len(queries)):
                for sc, idx in zip(scores[q_i], indices[q_i]):
                    if 0 <= idx < len(self.entity_ids):
                        eid = self.entity_ids[idx]
                        best[eid] = max(best.get(eid, -1.0), float(sc))
        else:
            assert self._vectors is not None
            sims = q_vecs @ self._vectors.T
            for q_i in range(len(queries)):
                top_idx = np.argsort(-sims[q_i])[:k]
                for idx in top_idx:
                    eid = self.entity_ids[int(idx)]
                    best[eid] = max(best.get(eid, -1.0), float(sims[q_i, int(idx)]))

        return sorted(best.items(), key=lambda x: -x[1])[:top_k]
