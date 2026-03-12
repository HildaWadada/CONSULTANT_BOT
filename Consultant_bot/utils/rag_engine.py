"""
RAG Engine - Consultant Bot
================================
Upgraded with:
  1. RAPTOR hierarchical indexing  (two-level tree: summaries + leaf chunks)
  2. ColBERT-style re-ranking      (MaxSim token scoring after FAISS retrieval)
  3. A/B testing                   (records metrics for every retrieval)
  4. Automated KB change detection (re-indexes when files change)
  5. FAISS disk cache              (skips embedding on unchanged KB — fast startup)
"""

import os
import time
import glob
import hashlib
import pickle
from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document

from utils.config import config, logger, rate_limited, estimate_tokens
from utils.advanced_rag import RAPTORIndex, ColBERTReranker
from utils.ab_testing import get_active_strategy, record_experiment
from utils.kb_updater import reindex_needed, record_reindex, check_for_changes, should_auto_check

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "faiss_cache")


class RAGEngine:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key         = api_key or config.OPENAI_API_KEY
        self.embeddings      = None
        self.vectorstore     = None
        self.llm             = None
        self.raptor          = None
        self.reranker        = None
        self.is_initialized  = False
        self._document_count = 0
        self._chunks: list   = []

    def initialize(self) -> bool:
        try:
            logger.info("Initializing RAG engine...")
            self.embeddings = OpenAIEmbeddings(
                model=config.OPENAI_EMBEDDING_MODEL, api_key=self.api_key)
            self.llm = ChatOpenAI(
                model="gpt-4o-mini", temperature=0.0,
                api_key=self.api_key, max_tokens=300)

            if should_auto_check():
                check_for_changes()

            self._load_knowledge_base()

            # Build RAPTOR
            self.raptor = RAPTORIndex(self.embeddings, self.llm)
            self.raptor.leaf_store = self.vectorstore
            if self._chunks:
                n_clusters = min(8, max(2, len(self._chunks) // 10))
                self.raptor.build(self._chunks, n_clusters=n_clusters)

            # Build ColBERT re-ranker
            self.reranker = ColBERTReranker(self.embeddings)

            self.is_initialized = True
            raptor_n = len(self.raptor.summaries) if self.raptor else 0
            logger.info(f"RAG ready: {self._document_count} chunks, "
                        f"{raptor_n} RAPTOR summaries, strategy={get_active_strategy()}")
            return True
        except Exception as e:
            logger.error(f"RAG init failed: {type(e).__name__}: {e}", exc_info=True)
            return False

    def _get_kb_hash(self, kb_files: list) -> str:
        """Generate a hash based on KB file names, sizes and modification times."""
        content = "".join(
            f"{f}{os.path.getmtime(f)}{os.path.getsize(f)}"
            for f in sorted(kb_files)
        )
        return hashlib.md5(content.encode()).hexdigest()

    def _load_knowledge_base(self):
        kb_path  = os.path.join(os.path.dirname(__file__), "..", "knowledge_base")
        pdfs     = glob.glob(os.path.join(kb_path, "*.pdf"))
        txts     = glob.glob(os.path.join(kb_path, "*.txt"))
        stems    = {os.path.splitext(os.path.basename(p))[0] for p in pdfs}
        txt_only = [f for f in txts if os.path.splitext(os.path.basename(f))[0] not in stems]
        kb_files = pdfs + txt_only

        if not kb_files:
            logger.warning("No KB files found.")
            fallback = [Document(page_content="No knowledge base files found.",
                                 metadata={"source": "system", "chunk_id": 0})]
            self.vectorstore     = FAISS.from_documents(fallback, self.embeddings)
            self._chunks         = fallback
            self._document_count = 1
            return

        # Try loading from cache first
        kb_hash = self._get_kb_hash(kb_files)
        hash_file = os.path.join(CACHE_DIR, "hash.txt")
        chunks_file = os.path.join(CACHE_DIR, "chunks.pkl")
        if os.path.exists(hash_file) and os.path.exists(chunks_file):
            try:
                with open(hash_file, "r") as f:
                    saved_hash = f.read().strip()
                if saved_hash == kb_hash:
                    self.vectorstore     = FAISS.load_local(CACHE_DIR, self.embeddings,
                                                            allow_dangerous_deserialization=True)
                    with open(chunks_file, "rb") as f:
                        self._chunks = pickle.load(f)
                    self._document_count = len(self._chunks)
                    logger.info(f"FAISS index loaded from cache — {self._document_count} chunks")
                    return
                else:
                    logger.info("KB files changed — rebuilding index...")
            except Exception as e:
                logger.warning(f"Cache load failed ({e}) — rebuilding...")

        # Build fresh index
        raw_docs = []
        for fp in kb_files:
            try:
                ext    = os.path.splitext(fp)[1].lower()
                loader = PyPDFLoader(fp) if ext == ".pdf" else TextLoader(fp, encoding="utf-8")
                docs   = loader.load()
                for d in docs:
                    d.metadata["source_file"] = os.path.basename(fp)
                    d.metadata["source"]      = self._title(fp)
                    d.metadata["file_type"]   = ext.lstrip(".")
                raw_docs.extend(docs)
                logger.info(f"Loaded: {os.path.basename(fp)} ({len(docs)} pages)")
            except Exception as e:
                logger.error(f"Failed to load {fp}: {e}")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""], add_start_index=True)
        chunks = splitter.split_documents(raw_docs)
        for i, c in enumerate(chunks):
            c.metadata["chunk_id"]       = i
            c.metadata["token_estimate"] = estimate_tokens(c.page_content)

        self.vectorstore     = FAISS.from_documents(chunks, self.embeddings)
        self._chunks         = chunks
        self._document_count = len(chunks)
        record_reindex(n_chunks=len(chunks), n_files=len(kb_files))
        logger.info(f"Indexed {len(raw_docs)} pages -> {len(chunks)} chunks")
        # Save to cache
        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            self.vectorstore.save_local(CACHE_DIR)
            with open(os.path.join(CACHE_DIR, "chunks.pkl"), "wb") as f:
                pickle.dump(chunks, f)
            with open(os.path.join(CACHE_DIR, "hash.txt"), "w") as f:
                f.write(kb_hash)
            logger.info("FAISS index saved to cache")
        except Exception as e:
            logger.warning(f"Cache save failed: {e}")

    def _title(self, fp: str) -> str:
        return os.path.splitext(os.path.basename(fp))[0].replace("_", " ").replace("-", " ").title()

    @rate_limited
    def retrieve(self, query: str, user_id: int = 0,
                 strategy: Optional[str] = None) -> tuple:
        if not self.vectorstore:
            return [], [query]

        active = strategy or get_active_strategy()
        t0     = time.time()
        try:
            docs = self._route(query, active)
        except Exception as e:
            logger.warning(f"Strategy {active} failed ({e}), falling back to A")
            docs   = self._strategy_a(query)
            active = "A"

        ms        = (time.time() - t0) * 1000
        src_files = list({d.metadata.get("source_file", "") for d in docs})
        avg_len   = sum(len(d.page_content) for d in docs) / max(len(docs), 1)
        relevance = self._relevance(query, docs[0].page_content if docs else "")

        record_experiment(
            strategy=active, query=query, user_id=user_id,
            retrieval_time_ms=round(ms, 1), n_sources=len(docs),
            avg_chunk_length=round(avg_len, 1), source_diversity=len(src_files),
            relevance_score=round(relevance, 3),
        )
        logger.info(f"Retrieved {len(docs)} chunks via {active} in {ms:.0f}ms")
        return docs, [query]

    def _route(self, query: str, strategy: str) -> list:
        if strategy == "B":   return self._strategy_b(query)
        elif strategy == "C": return self._strategy_c(query)
        elif strategy == "D": return self._strategy_d(query)
        else:                 return self._strategy_a(query)

    def _strategy_a(self, query: str) -> list:
        """Baseline FAISS."""
        results = self.vectorstore.similarity_search(query, k=config.TOP_K_RESULTS)
        seen, out = set(), []
        for d in results:
            cid = d.metadata.get("chunk_id", hash(d.page_content))
            if cid not in seen:
                seen.add(cid); out.append(d)
        return out[:config.TOP_K_RESULTS]

    def _strategy_b(self, query: str) -> list:
        """RAPTOR hierarchical."""
        if self.raptor and self.raptor.summary_store:
            return self.raptor.retrieve(query, k_leaf=3, k_summary=2)
        return self._strategy_a(query)

    def _strategy_c(self, query: str) -> list:
        """FAISS + ColBERT re-rank."""
        candidates = self.vectorstore.similarity_search(query, k=config.TOP_K_RESULTS * 2)
        if self.reranker and len(candidates) > 1:
            return self.reranker.rerank(query, candidates, top_k=config.TOP_K_RESULTS)
        return candidates[:config.TOP_K_RESULTS]

    def _strategy_d(self, query: str) -> list:
        """RAPTOR + ColBERT (best quality)."""
        candidates = self._strategy_b(query)
        if self.reranker and len(candidates) > 1:
            return self.reranker.rerank(query, candidates, top_k=config.TOP_K_RESULTS)
        return candidates

    def _relevance(self, query: str, text: str) -> float:
        q = set(query.lower().split())
        d = set(text.lower().split())
        return len(q & d) / max(len(q), 1)

    def format_context(self, documents: list) -> tuple:
        if not documents:
            return "No relevant context found.", []
        parts, sources = [], []
        for i, doc in enumerate(documents):
            source  = doc.metadata.get("source", "Career Knowledge Base")
            content = doc.page_content.strip()
            level   = doc.metadata.get("raptor_level", 0)
            label   = f"[{'Summary' if level==1 else 'Source'} {i+1}: {source}]"
            parts.append(f"{label}\n{content}")
            sources.append({
                "index":       i + 1,
                "source":      source,
                "file":        doc.metadata.get("source_file", "knowledge_base"),
                "preview":     content[:150] + ("..." if len(content) > 150 else ""),
                "token_count": doc.metadata.get("token_estimate", 0),
                "level":       "summary" if level == 1 else "chunk",
            })
        return "\n\n---\n\n".join(parts), sources

    def get_stats(self) -> dict:
        return {
            "initialized":      self.is_initialized,
            "total_chunks":     self._document_count,
            "embedding_model":  config.OPENAI_EMBEDDING_MODEL,
            "chunk_size":       config.CHUNK_SIZE,
            "chunk_overlap":    config.CHUNK_OVERLAP,
            "top_k":            config.TOP_K_RESULTS,
            "active_strategy":  get_active_strategy(),
            "raptor_summaries": len(self.raptor.summaries) if self.raptor else 0,
            "reindex_needed":   reindex_needed(),
            "cache_exists":     os.path.exists(CACHE_DIR),
        }