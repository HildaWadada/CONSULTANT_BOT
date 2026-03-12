"""
Advanced RAG Indexing - Consultant Bot
==========================================
RAPTOR hierarchical indexing + ColBERT-style re-ranking.
All heavy imports are lazy so a missing package shows a clear error
instead of crashing the whole app silently.
"""

import os
import json
import hashlib
import pickle
import logging
from datetime import datetime
from typing import Optional

import numpy as np

logger = logging.getLogger("career_bot")

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raptor_cache")


# ═════════════════════════════════════════════════════════════════════════════
# RAPTOR
# ═════════════════════════════════════════════════════════════════════════════

SUMMARISE_TEMPLATE = """You are a career knowledge base curator.
Below are {n} text chunks from career-related documents.
Write a concise, information-dense summary (150-200 words) that captures
every key fact, number, role name, and skill mentioned.
Do NOT add commentary — only facts from the chunks.

CHUNKS:
{chunks}

SUMMARY:"""


class RAPTORIndex:
    def __init__(self, embeddings, llm):
        self.embeddings    = embeddings
        self.llm           = llm
        self.leaf_store    = None
        self.summary_store = None
        self.summaries     = []
        self._cache_key    = ""

    def build(self, chunks: list, n_clusters: int = 8) -> bool:
        """Cluster chunks -> summarise each -> embed summaries."""
        cache_key = self._make_cache_key(chunks)
        if self._load_cache(cache_key):
            logger.info(f"RAPTOR: loaded {len(self.summaries)} summaries from cache")
            return True

        logger.info(f"RAPTOR: building over {len(chunks)} chunks, {n_clusters} clusters")
        try:
            # Lazy import
            from langchain_community.vectorstores import FAISS
            from langchain_core.prompts import PromptTemplate
            from langchain_core.output_parsers import StrOutputParser

            prompt = PromptTemplate(
                input_variables=["n", "chunks"],
                template=SUMMARISE_TEMPLATE
            )
            chain = prompt | self.llm | StrOutputParser()

            texts   = [c.page_content for c in chunks]
            vectors = self.embeddings.embed_documents(texts)
            X       = np.array(vectors, dtype=np.float32)
            labels  = self._kmeans(X, k=min(n_clusters, len(chunks)))

            self.summaries = []
            for cid in range(max(labels) + 1):
                cluster = [chunks[i] for i, l in enumerate(labels) if l == cid]
                if not cluster:
                    continue
                combined = "\n\n---\n\n".join(c.page_content[:600] for c in cluster[:8])
                sources  = list({c.metadata.get("source", "") for c in cluster})
                try:
                    summary_text = chain.invoke({"n": len(cluster), "chunks": combined})
                except Exception as e:
                    logger.warning(f"RAPTOR cluster {cid} summarise failed: {e}")
                    summary_text = combined[:400]

                from langchain_core.documents import Document
                self.summaries.append(Document(
                    page_content=summary_text,
                    metadata={
                        "raptor_level":   1,
                        "cluster_id":     cid,
                        "source":         f"RAPTOR Cluster {cid} Summary",
                        "sources_merged": ", ".join(sources[:4]),
                        "chunk_count":    len(cluster),
                        "chunk_id":       f"raptor_summary_{cid}",
                    }
                ))
                logger.info(f"RAPTOR: cluster {cid} done ({len(cluster)} chunks)")

            self.summary_store = FAISS.from_documents(self.summaries, self.embeddings)
            self._save_cache(cache_key)
            logger.info(f"RAPTOR: {len(self.summaries)} summaries built")
            return True

        except Exception as e:
            logger.error(f"RAPTOR build failed: {e}")
            return False

    def retrieve(self, query: str, k_leaf: int = 4, k_summary: int = 2) -> list:
        results, seen = [], set()
        if self.summary_store:
            try:
                for doc in self.summary_store.similarity_search(query, k=k_summary):
                    cid = doc.metadata.get("chunk_id", hash(doc.page_content))
                    if cid not in seen:
                        seen.add(cid); results.append(doc)
            except Exception as e:
                logger.warning(f"RAPTOR summary retrieval error: {e}")
        if self.leaf_store:
            try:
                for doc in self.leaf_store.similarity_search(query, k=k_leaf):
                    cid = doc.metadata.get("chunk_id", hash(doc.page_content))
                    if cid not in seen:
                        seen.add(cid); results.append(doc)
            except Exception as e:
                logger.warning(f"RAPTOR leaf retrieval error: {e}")
        return results

    def _kmeans(self, X: np.ndarray, k: int, max_iter: int = 30) -> list:
        """Pure-numpy KMeans — no sklearn needed."""
        n  = len(X)
        k  = min(k, n)
        rng = np.random.default_rng(42)
        centroids = X[rng.choice(n, k, replace=False)].copy()
        labels = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            dists      = np.linalg.norm(X[:, None] - centroids[None, :], axis=2)
            new_labels = np.argmin(dists, axis=1)
            if np.all(new_labels == labels):
                break
            labels = new_labels
            for j in range(k):
                members = X[labels == j]
                if len(members):
                    centroids[j] = members.mean(axis=0)
        return labels.tolist()

    def _make_cache_key(self, chunks: list) -> str:
        content = "".join(c.page_content[:50] for c in chunks[:20])
        return hashlib.md5(content.encode()).hexdigest()

    def _save_cache(self, key: str):
        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            with open(os.path.join(CACHE_DIR, f"{key}.pkl"), "wb") as f:
                pickle.dump({
                    "summaries":     self.summaries,
                    "summary_store": self.summary_store,
                    "built_at":      datetime.now().isoformat(),
                }, f)
            self._cache_key = key
        except Exception as e:
            logger.warning(f"RAPTOR cache save failed: {e}")

    def _load_cache(self, key: str) -> bool:
        try:
            path = os.path.join(CACHE_DIR, f"{key}.pkl")
            if not os.path.exists(path):
                return False
            with open(path, "rb") as f:
                data = pickle.load(f)
            self.summaries    = data["summaries"]
            self.summary_store = data["summary_store"]
            self._cache_key   = key
            return True
        except Exception:
            return False

    def get_stats(self) -> dict:
        return {
            "summaries":  len(self.summaries),
            "cache_key":  self._cache_key[:8] + "..." if self._cache_key else "none",
            "levels":     2 if self.summary_store else 1,
        }


# ═════════════════════════════════════════════════════════════════════════════
# ColBERT-style Re-ranker
# ═════════════════════════════════════════════════════════════════════════════

class ColBERTReranker:
    def __init__(self, embeddings):
        self.embeddings = embeddings

    def rerank(self, query: str, candidates: list, top_k: int = 5) -> list:
        if not candidates or len(candidates) <= 1:
            return candidates[:top_k]
        try:
            tokens  = self._tokenise(query)
            if not tokens:
                return candidates[:top_k]

            q_vecs = np.array(self.embeddings.embed_documents(tokens), dtype=np.float32)
            d_texts = [d.page_content[:800] for d in candidates]
            d_vecs  = np.array(self.embeddings.embed_documents(d_texts), dtype=np.float32)

            scores = []
            for d_vec in d_vecs:
                d_norm = d_vec / (np.linalg.norm(d_vec) + 1e-9)
                score  = sum(
                    float(np.dot(q / (np.linalg.norm(q) + 1e-9), d_norm))
                    for q in q_vecs
                )
                scores.append(score)

            ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
            logger.debug(f"ColBERT reranked {len(candidates)} docs, top score={ranked[0][0]:.3f}")
            return [doc for _, doc in ranked[:top_k]]

        except Exception as e:
            logger.warning(f"ColBERT rerank failed: {e}")
            return candidates[:top_k]

    def _tokenise(self, query: str) -> list:
        stopwords = {"a","an","the","is","are","was","were","be","have","has",
                     "do","does","did","will","would","could","should","may",
                     "and","or","but","in","on","at","to","for","of","with",
                     "by","from","as","i","my","me","you","what","how","who"}
        words  = [w.lower().strip(".,?!;:\"'") for w in query.split() if len(w) > 2]
        tokens = [w for w in words if w not in stopwords]
        bigrams = [f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens)-1)]
        return (tokens + bigrams)[:8] if tokens else [query]