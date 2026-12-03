"""FAISS vector index + lightweight semantic/keyword hybrid retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from src.database import SecurityDatabase

try:
    import faiss  # type: ignore

    HAS_FAISS = True
except ImportError:  # pragma: no cover - fallback for environments without faiss-cpu
    faiss = None
    HAS_FAISS = False


SECURITY_SYNONYMS: dict[str, list[str]] = {
    "truck": ["pickup", "f150", "ford", "delivery", "box", "lorry", "van", "semi"],
    "pickup": ["truck", "f150", "ford", "vehicle"],
    "f150": ["truck", "pickup", "ford", "vehicle"],
    "delivery": ["fedex", "dhl", "courier", "van", "box", "truck", "parcel"],
    "van": ["courier", "dhl", "delivery", "vehicle"],
    "car": ["sedan", "camry", "charger", "toyota", "dodge", "vehicle"],
    "sedan": ["car", "camry", "charger", "vehicle"],
    "vehicle": ["car", "truck", "pickup", "van", "sedan", "forklift", "cart"],
    "person": ["pedestrian", "individual", "hoodie", "driver", "guard", "human"],
    "loitering": ["pacing", "standing", "lingering", "waiting", "latch", "midnight"],
    "midnight": ["00:", "00:01", "00:02", "00:03", "night", "after hours"],
    "night": ["midnight", "00:", "22:", "20:", "thermal", "dark"],
    "speeding": ["fast", "46", "barrier", "unauthorized", "charger"],
    "gate": ["main_gate", "checkpoint", "barrier", "turnstile", "intercom"],
    "repeat": ["second", "re-entering", "twice", "returned", "again"],
}

STOPWORDS = {
    "show",
    "all",
    "the",
    "a",
    "an",
    "me",
    "find",
    "what",
    "when",
    "where",
    "which",
    "were",
    "was",
    "are",
    "is",
    "did",
    "do",
    "have",
    "has",
    "any",
    "events",
    "event",
    "frames",
    "frame",
    "near",
    "at",
    "in",
    "on",
    "for",
    "to",
    "of",
    "and",
    "or",
    "about",
    "tell",
    "list",
}


def expand_security_terms(text: str) -> tuple[str, list[str]]:
    """Expand text with domain synonyms so lightweight embeddings bridge terminology gaps."""
    tokens = re.findall(r"[a-zA-Z0-9_:.-]+", text.lower())
    expanded = list(tokens)
    for tok in tokens:
        base = tok.replace("_", " ").split()
        for part in [tok, *base]:
            if part in SECURITY_SYNONYMS:
                expanded.extend(SECURITY_SYNONYMS[part])
    keywords = [t for t in dict.fromkeys(expanded) if t not in STOPWORDS and len(t) >= 2]
    return " ".join(expanded), keywords


class LightweightEmbedder:
    """Stateless 512-dim L2-normalized embedder (zero PyTorch/GPU footprint)."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self._word_vec = HashingVectorizer(
            n_features=dim // 2,
            ngram_range=(1, 2),
            alternate_sign=False,
            norm=None,
        )
        self._char_vec = HashingVectorizer(
            n_features=dim // 2,
            analyzer="char_wb",
            ngram_range=(3, 5),
            alternate_sign=False,
            norm=None,
        )

    def embed(self, text: str) -> np.ndarray:
        """Encode text into an L2-normalized float32 vector of shape (dim,)."""
        expanded_text, _ = expand_security_terms(text)
        w = self._word_vec.transform([expanded_text]).toarray().astype(np.float32)[0]
        c = self._char_vec.transform([expanded_text]).toarray().astype(np.float32)[0]
        vec = np.concatenate([w * 1.4, c * 0.6]).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-9:
            vec /= norm
        return vec


@dataclass
class SearchHit:
    """Ranked frame search result."""

    frame: dict[str, Any]
    score: float
    match_reason: str


class FrameIndexer:
    """FAISS-backed frame index paired with SQLite FTS5 hybrid RRF retrieval."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.embedder = LightweightEmbedder(dim=dim)
        self._index = faiss.IndexFlatIP(dim) if HAS_FAISS else None
        self._vectors: list[np.ndarray] = []
        self._frame_ids: list[str] = []

    @property
    def backend_name(self) -> str:
        return "FAISS (IndexFlatIP)" if HAS_FAISS else "NumPy Cosine Fallback"

    @property
    def count(self) -> int:
        return len(self._frame_ids)

    def clear(self) -> None:
        self._index = faiss.IndexFlatIP(self.dim) if HAS_FAISS else None
        self._vectors.clear()
        self._frame_ids.clear()

    def build_document_text(
        self,
        frame_id: str,
        timestamp: str,
        zone: str,
        description: str,
        entity_tags: str,
        is_repeat_entry: bool,
    ) -> str:
        repeat_tag = "repeat entry second visit returned" if is_repeat_entry else ""
        return (
            f"{frame_id} {timestamp} {zone.replace('_', ' ')} {zone} "
            f"{description} {entity_tags} {repeat_tag}"
        ).strip()

    def add_frame(
        self,
        frame_id: str,
        timestamp: str,
        zone: str,
        description: str,
        entity_tags: str,
        is_repeat_entry: bool = False,
    ) -> int:
        """Index a single frame and return its zero-based FAISS row index."""
        doc = self.build_document_text(
            frame_id, timestamp, zone, description, entity_tags, is_repeat_entry
        )
        vec = self.embedder.embed(doc)
        idx = len(self._frame_ids)
        if HAS_FAISS and self._index is not None:
            self._index.add(vec.reshape(1, -1))
        self._vectors.append(vec)
        self._frame_ids.append(frame_id)
        return idx

    def rebuild_from_db(self, db: SecurityDatabase) -> None:
        """Rebuild in-memory FAISS index from persisted SQLite frames."""
        self.clear()
        for f in db.get_frames(limit=10000):
            self.add_frame(
                frame_id=f["frame_id"],
                timestamp=f["timestamp"],
                zone=f["zone"],
                description=f["description"],
                entity_tags=f.get("entity_tags", ""),
                is_repeat_entry=bool(f.get("is_repeat_entry", False)),
            )

    def search_vectors(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Return [(frame_id, cosine_similarity), ...] from FAISS/NumPy index."""
        if not self._frame_ids:
            return []
        k = min(top_k, len(self._frame_ids))
        q_vec = self.embedder.embed(query)
        if HAS_FAISS and self._index is not None:
            scores, indices = self._index.search(q_vec.reshape(1, -1), k)
            out: list[tuple[str, float]] = []
            for score, idx in zip(scores[0], indices[0]):
                if 0 <= idx < len(self._frame_ids):
                    out.append((self._frame_ids[idx], float(score)))
            return out

        mat = np.vstack(self._vectors)
        sims = mat @ q_vec
        top_idx = np.argsort(-sims)[:k]
        return [(self._frame_ids[int(i)], float(sims[int(i)])) for i in top_idx]

    def hybrid_search(
        self, query: str, db: SecurityDatabase, top_k: int = 6
    ) -> list[SearchHit]:
        """Combine FAISS semantic search + SQLite FTS5 BM25 via Reciprocal Rank Fusion."""
        if not query.strip():
            return []

        _, expanded_keywords = expand_security_terms(query)
        raw_tokens = [
            t.lower()
            for t in re.findall(r"[a-zA-Z0-9_]+", query)
            if t.lower() not in STOPWORDS and len(t) >= 2
        ]

        vec_hits = self.search_vectors(query, top_k=max(top_k * 2, 10))
        fts_hits = db.search_fts(expanded_keywords or raw_tokens, limit=max(top_k * 2, 10))

        rrf_scores: dict[str, float] = {}
        reasons: dict[str, list[str]] = {}
        vec_sim_map: dict[str, float] = {}

        for rank, (fid, sim) in enumerate(vec_hits):
            if sim <= 0.05:
                continue
            rrf_scores[fid] = rrf_scores.get(fid, 0.0) + 1.0 / (40.0 + rank)
            vec_sim_map[fid] = sim
            reasons.setdefault(fid, []).append(f"FAISS sim={sim:.2f}")

        for rank, row in enumerate(fts_hits):
            fid = row["frame_id"]
            rrf_scores[fid] = rrf_scores.get(fid, 0.0) + 1.2 / (40.0 + rank)
            reasons.setdefault(fid, []).append("FTS5 keyword match")

        all_frames = db.get_frames_by_ids(list(rrf_scores.keys()))
        # Boost exact raw-token or midnight/zone matches
        wants_midnight = any(w in query.lower() for w in ("midnight", "00:01", "after hours", "night"))
        for fid, frame in all_frames.items():
            haystack = (
                f"{frame['zone']} {frame['description']} {frame.get('entity_tags', '')}"
            ).lower()
            exact_hits = sum(1 for tok in raw_tokens if tok in haystack)
            if exact_hits > 0:
                rrf_scores[fid] += 0.02 * exact_hits
            if wants_midnight and ("t00:" in frame["timestamp"].lower() or "t01:" in frame["timestamp"].lower()):
                rrf_scores[fid] += 0.03
                reasons[fid].append("midnight time filter")

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            SearchHit(
                frame=all_frames[fid],
                score=round(score, 4),
                match_reason=", ".join(reasons.get(fid, ["matched"])),
            )
            for fid, score in ranked
            if fid in all_frames
        ]
