"""
A/B Testing Framework - Consultant Bot
==========================================
Compares different RAG retrieval strategies against each other using
real queries and automatically picks the best-performing one.

Strategies tested:
  A  — Baseline: plain FAISS similarity search (what we had before)
  B  — RAPTOR:   two-level hierarchical retrieval (summaries + leaves)
  C  — ColBERT:  FAISS candidates re-ranked with MaxSim token scoring
  D  — Combined: RAPTOR retrieval + ColBERT re-ranking on top

Metrics collected per response:
  - retrieval_time_ms    : how long retrieval took
  - n_sources            : number of unique source documents returned
  - avg_chunk_length     : average characters per chunk (longer = more context)
  - source_diversity     : number of distinct source files covered
  - user_feedback        : +1 (thumbs up) / -1 (thumbs down) / 0 (no feedback)
  - relevance_score      : ColBERT MaxSim score of top result against query

All results stored in SQLite. The dashboard in the sidebar shows
win rates and auto-recommends the best strategy.
"""

import os
import json
import time
import sqlite3
import random
from datetime import datetime, timedelta
from typing import Optional
from utils.config import logger

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "ab_tests.db")

# ── Strategy registry ─────────────────────────────────────────────────────────
STRATEGIES = {
    "A": {
        "name":        "Baseline FAISS",
        "description": "Standard vector similarity search. Fast and reliable.",
        "icon":        "⚡",
        "color":       "#63b3ed",
    },
    "B": {
        "name":        "RAPTOR Hierarchical",
        "description": "Two-level tree: cluster summaries + leaf chunks. Better broad context.",
        "icon":        "🌳",
        "color":       "#10b981",
    },
    "C": {
        "name":        "ColBERT Re-ranked",
        "description": "FAISS retrieval with MaxSim token re-ranking. Better precision.",
        "icon":        "🎯",
        "color":       "#f59e0b",
    },
    "D": {
        "name":        "RAPTOR + ColBERT",
        "description": "Hierarchical retrieval then MaxSim re-ranking. Best quality.",
        "icon":        "🚀",
        "color":       "#a78bfa",
    },
}


# ── DB setup ──────────────────────────────────────────────────────────────────
def _get_conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    _init_db(conn)
    return conn


def _init_db(conn):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS ab_experiments (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_id     TEXT NOT NULL,
            strategy          TEXT NOT NULL,
            query_hash        TEXT NOT NULL,
            query_preview     TEXT,
            user_id           INTEGER,
            retrieval_time_ms REAL,
            n_sources         INTEGER,
            avg_chunk_length  REAL,
            source_diversity  INTEGER,
            relevance_score   REAL,
            user_feedback     INTEGER DEFAULT 0,
            timestamp         TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS ab_config (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        INSERT OR IGNORE INTO ab_config (key, value)
        VALUES ('active_strategy', 'A'),
               ('mode', 'manual'),
               ('auto_switch_threshold', '10'),
               ('experiment_started', '');
    """)
    conn.commit()


# ── Assignment ────────────────────────────────────────────────────────────────
def get_active_strategy() -> str:
    """Return the currently active strategy ID (A/B/C/D)."""
    try:
        conn = _get_conn()
        row  = conn.execute("SELECT value FROM ab_config WHERE key='active_strategy'").fetchone()
        conn.close()
        return row["value"] if row else "A"
    except Exception:
        return "A"


def set_active_strategy(strategy: str) -> bool:
    """Manually set the active strategy."""
    if strategy not in STRATEGIES:
        return False
    try:
        conn = _get_conn()
        conn.execute("UPDATE ab_config SET value=? WHERE key='active_strategy'", (strategy,))
        conn.execute("UPDATE ab_config SET value=? WHERE key='experiment_started'",
                     (datetime.now().isoformat(),))
        conn.commit()
        conn.close()
        logger.info(f"A/B: switched active strategy to {strategy}")
        return True
    except Exception as e:
        logger.error(f"A/B set_strategy error: {e}")
        return False


def assign_strategy_for_experiment(user_id: int) -> str:
    """
    In 'auto' mode, randomly assign users across strategies for fair comparison.
    In 'manual' mode, always return the manually selected strategy.
    """
    try:
        conn = _get_conn()
        mode = conn.execute("SELECT value FROM ab_config WHERE key='mode'").fetchone()["value"]
        conn.close()

        if mode == "manual":
            return get_active_strategy()
        else:
            # Weighted random — give more traffic to strategies with fewer samples
            counts = get_strategy_sample_counts()
            min_count = min(counts.values()) if counts else 0
            # Boost under-sampled strategies
            weights = {s: 3 if counts.get(s, 0) <= min_count else 1 for s in STRATEGIES}
            pool    = [s for s, w in weights.items() for _ in range(w)]
            return random.choice(pool)
    except Exception:
        return "A"


# ── Recording ─────────────────────────────────────────────────────────────────
def record_experiment(
    strategy:          str,
    query:             str,
    user_id:           int,
    retrieval_time_ms: float,
    n_sources:         int,
    avg_chunk_length:  float,
    source_diversity:  int,
    relevance_score:   float = 0.0,
) -> int:
    """Log one retrieval event. Returns the row ID for later feedback update."""
    import hashlib
    query_hash = hashlib.md5(query.encode()).hexdigest()
    exp_id     = f"{strategy}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{user_id}"

    try:
        conn = _get_conn()
        cur  = conn.execute("""
            INSERT INTO ab_experiments
            (experiment_id, strategy, query_hash, query_preview, user_id,
             retrieval_time_ms, n_sources, avg_chunk_length, source_diversity,
             relevance_score, timestamp)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
        """, (exp_id, strategy, query_hash, query[:80], user_id,
              retrieval_time_ms, n_sources, avg_chunk_length, source_diversity,
              relevance_score, datetime.now().isoformat()))
        row_id = cur.lastrowid
        conn.commit()
        conn.close()
        return row_id
    except Exception as e:
        logger.error(f"A/B record error: {e}")
        return -1


def record_feedback(experiment_row_id: int, feedback: int):
    """
    Update a recorded experiment with user feedback.
    feedback: +1 = helpful, -1 = not helpful, 0 = no feedback
    """
    if experiment_row_id < 0:
        return
    try:
        conn = _get_conn()
        conn.execute("UPDATE ab_experiments SET user_feedback=? WHERE id=?",
                     (feedback, experiment_row_id))
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"A/B feedback error: {e}")


# ── Analytics ─────────────────────────────────────────────────────────────────
def get_strategy_sample_counts() -> dict:
    """Return number of experiments recorded per strategy."""
    try:
        conn = _get_conn()
        rows = conn.execute(
            "SELECT strategy, COUNT(*) as n FROM ab_experiments GROUP BY strategy"
        ).fetchall()
        conn.close()
        return {r["strategy"]: r["n"] for r in rows}
    except Exception:
        return {}


def get_strategy_stats() -> list[dict]:
    """
    Return per-strategy performance statistics for the dashboard.
    Stats: sample count, avg retrieval time, avg sources, avg relevance,
           positive feedback rate, composite score.
    """
    try:
        conn = _get_conn()
        rows = conn.execute("""
            SELECT
                strategy,
                COUNT(*)                                    AS n,
                AVG(retrieval_time_ms)                      AS avg_time_ms,
                AVG(n_sources)                              AS avg_sources,
                AVG(avg_chunk_length)                       AS avg_chunk_len,
                AVG(source_diversity)                       AS avg_diversity,
                AVG(relevance_score)                        AS avg_relevance,
                SUM(CASE WHEN user_feedback=1 THEN 1 ELSE 0 END)  AS positive,
                SUM(CASE WHEN user_feedback=-1 THEN 1 ELSE 0 END) AS negative,
                SUM(CASE WHEN user_feedback!=0 THEN 1 ELSE 0 END) AS total_feedback
            FROM ab_experiments
            GROUP BY strategy
            ORDER BY strategy
        """).fetchall()
        conn.close()

        stats = []
        for r in rows:
            n = r["n"]
            pos = r["positive"] or 0
            total_fb = r["total_feedback"] or 0
            fb_rate  = (pos / total_fb * 100) if total_fb > 0 else None

            # Composite score (higher is better):
            # + avg_relevance * 40  (quality)
            # + fb_rate * 0.3       (user satisfaction)
            # - avg_time_ms * 0.01  (speed penalty)
            # + avg_sources * 2     (coverage bonus)
            composite = (
                (r["avg_relevance"] or 0) * 40 +
                (fb_rate or 50) * 0.3 +
                (r["avg_sources"] or 0) * 2 -
                (r["avg_time_ms"] or 0) * 0.01
            )

            stats.append({
                "strategy":       r["strategy"],
                "name":           STRATEGIES.get(r["strategy"], {}).get("name", r["strategy"]),
                "icon":           STRATEGIES.get(r["strategy"], {}).get("icon", ""),
                "color":          STRATEGIES.get(r["strategy"], {}).get("color", "#fff"),
                "n":              n,
                "avg_time_ms":    round(r["avg_time_ms"] or 0, 1),
                "avg_sources":    round(r["avg_sources"] or 0, 1),
                "avg_relevance":  round(r["avg_relevance"] or 0, 3),
                "avg_diversity":  round(r["avg_diversity"] or 0, 1),
                "fb_rate":        round(fb_rate, 1) if fb_rate is not None else None,
                "positive":       pos,
                "negative":       r["negative"] or 0,
                "composite":      round(composite, 2),
            })

        return stats
    except Exception as e:
        logger.error(f"A/B get_stats error: {e}")
        return []


def get_best_strategy() -> Optional[str]:
    """
    Return the strategy ID with the highest composite score,
    provided it has at least N samples. Returns None if not enough data.
    """
    try:
        conn   = _get_conn()
        thresh = int(conn.execute(
            "SELECT value FROM ab_config WHERE key='auto_switch_threshold'"
        ).fetchone()["value"])
        conn.close()

        stats = get_strategy_stats()
        eligible = [s for s in stats if s["n"] >= thresh]
        if not eligible:
            return None
        return max(eligible, key=lambda s: s["composite"])["strategy"]
    except Exception:
        return None


def auto_promote_best() -> Optional[str]:
    """
    If auto mode is on and a clear winner exists, promote it as active.
    Returns the promoted strategy ID or None.
    """
    try:
        conn = _get_conn()
        mode = conn.execute("SELECT value FROM ab_config WHERE key='mode'").fetchone()["value"]
        conn.close()

        if mode != "auto":
            return None

        best = get_best_strategy()
        if best and best != get_active_strategy():
            set_active_strategy(best)
            logger.info(f"A/B: auto-promoted strategy {best} as new active")
            return best
        return None
    except Exception:
        return None


def get_recent_experiments(limit: int = 20) -> list[dict]:
    """Return the most recent experiment records for display."""
    try:
        conn = _get_conn()
        rows = conn.execute("""
            SELECT strategy, query_preview, retrieval_time_ms, n_sources,
                   relevance_score, user_feedback, timestamp
            FROM ab_experiments
            ORDER BY id DESC LIMIT ?
        """, (limit,)).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception:
        return []


def set_ab_mode(mode: str):
    """Set mode: 'manual' or 'auto'."""
    try:
        conn = _get_conn()
        conn.execute("UPDATE ab_config SET value=? WHERE key='mode'", (mode,))
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"A/B set_mode error: {e}")


def get_ab_config() -> dict:
    """Return full A/B config dict."""
    try:
        conn  = _get_conn()
        rows  = conn.execute("SELECT key, value FROM ab_config").fetchall()
        conn.close()
        return {r["key"]: r["value"] for r in rows}
    except Exception:
        return {}