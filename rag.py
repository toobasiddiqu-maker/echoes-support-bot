"""Retrieval layer for Echoes Of Gratitude support bot.

Hybrid search like the PakAngel class project:
- Semantic: sentence-transformers all-MiniLM-L6-v2 embeddings + FAISS index
  (built once from docs/*.md, cached; also saved to vector_store/ when possible)
- Keyword: simple token-overlap scoring, good for exact product names/prices
If sentence-transformers/faiss are unavailable, keyword search alone is used,
so the app never crashes because of the embedding layer.
"""
import json
import math
import os
import re
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "docs")
VECTOR_DIR = os.path.join(BASE_DIR, "vector_store")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Below this combined score we treat the question as off-topic / not covered
# and give a clean refusal instead of guessing.
SEMANTIC_THRESHOLD = 0.32   # cosine similarity floor for semantic hits
KEYWORD_THRESHOLD = 0.18    # normalised keyword score floor

STOPWORDS = set(
    "a an the is are was were i you he she it we they my your me do does did "
    "how what when where why can could should would to of in on for and or "
    "with without this that these those be been being have has had will "
    "please tell about get got help today tomorrow yesterday want need know "
    "give make use using one also just like really much many".split()
)


def _tokens(text):
    return [t for t in re.findall(r"[a-z0-9$+]+", text.lower()) if t not in STOPWORDS and len(t) > 1]


def load_chunks():
    """Split docs/*.md into heading-aware chunks, each keeping its source file."""
    chunks = []
    if not os.path.isdir(DOCS_DIR):
        return chunks
    for name in sorted(os.listdir(DOCS_DIR)):
        if not name.endswith(".md"):
            continue
        with open(os.path.join(DOCS_DIR, name), encoding="utf-8") as f:
            text = f.read()
        # Split on markdown headings, keep heading with its section
        sections = re.split(r"\n(?=#{1,3} )", text)
        for section in sections:
            section = section.strip()
            if len(section) < 40:
                continue
            # Further split very long sections by paragraph, ~900 chars max
            buf = ""
            for para in section.split("\n\n"):
                if len(buf) + len(para) > 900 and buf:
                    chunks.append({"text": buf.strip(), "source": name})
                    buf = para
                else:
                    buf = (buf + "\n\n" + para) if buf else para
            if len(buf.strip()) >= 40:
                chunks.append({"text": buf.strip(), "source": name})
    return chunks


class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.chunk_tokens = [Counter(_tokens(c["text"])) for c in chunks]
        n = max(len(chunks), 1)
        df = Counter()
        for ct in self.chunk_tokens:
            for tok in ct:
                df[tok] += 1
        self.idf = {tok: math.log(1 + n / (1 + count)) for tok, count in df.items()}
        self.model = None
        self.index = None
        self._build_embeddings()

    def _build_embeddings(self):
        try:
            import faiss
            import numpy as np
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(EMBED_MODEL)
            texts = [c["text"] for c in self.chunks]
            vectors = self.model.encode(texts, normalize_embeddings=True)
            vectors = np.asarray(vectors, dtype="float32")
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)
            # Save like the class project (best effort; read-only FS is fine)
            try:
                os.makedirs(VECTOR_DIR, exist_ok=True)
                faiss.write_index(self.index, os.path.join(VECTOR_DIR, "index.faiss"))
                with open(os.path.join(VECTOR_DIR, "chunks.json"), "w", encoding="utf-8") as f:
                    json.dump(self.chunks, f, ensure_ascii=False, indent=1)
            except Exception:
                pass
        except Exception:
            # Keyword-only fallback; app still works.
            self.model = None
            self.index = None

    @property
    def semantic_ready(self):
        return self.index is not None

    def _keyword_scores(self, query):
        q_tokens = _tokens(query)
        if not q_tokens:
            return [0.0] * len(self.chunks)
        q_set = set(q_tokens)
        denom = sum(self.idf.get(t, 1.0) for t in q_set) or 1.0
        scores = []
        for ct in self.chunk_tokens:
            hit = sum(self.idf.get(t, 1.0) for t in q_set if t in ct)
            scores.append(hit / denom)
        return scores

    def search(self, query, top_k=4):
        """Return (results, covered). results: list of dicts with text/source/score."""
        keyword = self._keyword_scores(query)
        semantic = [0.0] * len(self.chunks)
        if self.semantic_ready:
            import numpy as np

            q_vec = self.model.encode([query], normalize_embeddings=True)
            q_vec = np.asarray(q_vec, dtype="float32")
            scores, idx = self.index.search(q_vec, len(self.chunks))
            for score, i in zip(scores[0], idx[0]):
                if i >= 0:
                    semantic[i] = float(score)

        combined = []
        for i in range(len(self.chunks)):
            if self.semantic_ready:
                score = 0.7 * max(semantic[i], 0.0) + 0.3 * keyword[i]
            else:
                score = keyword[i]
            combined.append((score, semantic[i], keyword[i], i))
        combined.sort(reverse=True)

        best = combined[0] if combined else (0, 0, 0, -1)
        if self.semantic_ready:
            covered = best[1] >= SEMANTIC_THRESHOLD or best[2] >= 0.45
        else:
            covered = best[2] >= KEYWORD_THRESHOLD

        results = []
        for score, sem, kw, i in combined[:top_k]:
            if score <= 0:
                continue
            results.append(
                {
                    "text": self.chunks[i]["text"],
                    "source": self.chunks[i]["source"],
                    "score": round(score, 3),
                    "semantic": round(sem, 3),
                    "keyword": round(kw, 3),
                }
            )
        return results, covered
