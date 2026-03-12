"""
Automated Knowledge Base Updater - Consultant Bot
======================================================
Monitors the knowledge_base/ folder and automatically re-indexes
when files are added, changed, or removed. Also provides a simple
scheduler that can pull fresh data from public career sources.

Three modes of operation:
  1. File watcher  — detects changes to knowledge_base/ and flags
                     the RAG engine to re-index on next startup
  2. Manual update — user clicks "Sync Now" in the sidebar
  3. Scheduled     — checks for stale files and auto-refreshes

All state is stored in data/kb_update_log.json
"""

import os
import json
import glob
import hashlib
import shutil
from datetime import datetime, timedelta
from typing import Optional
from utils.config import logger

KB_PATH     = os.path.join(os.path.dirname(__file__), "..", "knowledge_base")
DATA_PATH   = os.path.join(os.path.dirname(__file__), "..", "data")
LOG_PATH    = os.path.join(DATA_PATH, "kb_update_log.json")
INDEX_FLAG  = os.path.join(DATA_PATH, "reindex_needed.flag")


# ── Snapshot / change detection ───────────────────────────────────────────────

def _file_hash(path: str) -> str:
    """MD5 of first 64KB of file — fast enough for change detection."""
    h = hashlib.md5()
    try:
        with open(path, "rb") as f:
            h.update(f.read(65536))
    except Exception:
        pass
    return h.hexdigest()


def _snapshot_kb() -> dict:
    """Return {filename: {size, modified, hash}} for every file in KB."""
    snap = {}
    for ext in ("*.pdf", "*.txt", "*.md", "*.docx"):
        for path in glob.glob(os.path.join(KB_PATH, ext)):
            name = os.path.basename(path)
            stat = os.stat(path)
            snap[name] = {
                "size":     stat.st_size,
                "modified": stat.st_mtime,
                "hash":     _file_hash(path),
                "path":     path,
            }
    return snap


def _load_log() -> dict:
    try:
        if os.path.exists(LOG_PATH):
            with open(LOG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {
        "last_check":    None,
        "last_reindex":  None,
        "file_snapshot": {},
        "history":       [],
        "auto_enabled":  False,
        "check_interval_hours": 24,
    }


def _save_log(log: dict):
    os.makedirs(DATA_PATH, exist_ok=True)
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)


# ── Public API ────────────────────────────────────────────────────────────────

def check_for_changes() -> dict:
    """
    Compare current KB files against saved snapshot.
    Returns a report: {added, removed, modified, unchanged, needs_reindex}
    """
    os.makedirs(KB_PATH, exist_ok=True)
    log      = _load_log()
    old_snap = log.get("file_snapshot", {})
    new_snap = _snapshot_kb()

    added    = [f for f in new_snap if f not in old_snap]
    removed  = [f for f in old_snap if f not in new_snap]
    modified = [
        f for f in new_snap
        if f in old_snap and new_snap[f]["hash"] != old_snap[f]["hash"]
    ]
    unchanged = [
        f for f in new_snap
        if f in old_snap and new_snap[f]["hash"] == old_snap[f]["hash"]
    ]

    needs_reindex = bool(added or removed or modified)

    report = {
        "added":         added,
        "removed":       removed,
        "modified":      modified,
        "unchanged":     unchanged,
        "total_files":   len(new_snap),
        "needs_reindex": needs_reindex,
        "checked_at":    datetime.now().isoformat(),
    }

    # Update log
    log["last_check"]    = report["checked_at"]
    log["file_snapshot"] = new_snap
    _save_log(log)

    if needs_reindex:
        _set_reindex_flag(report)
        logger.info(
            f"KB change detected: +{len(added)} -{len(removed)} ~{len(modified)} files"
        )
    else:
        logger.info(f"KB check: no changes ({len(unchanged)} files unchanged)")

    return report


def _set_reindex_flag(report: dict):
    """Write a flag file so the RAG engine knows to re-index on next init."""
    os.makedirs(DATA_PATH, exist_ok=True)
    with open(INDEX_FLAG, "w", encoding="utf-8") as f:
        json.dump({"reason": report, "flagged_at": datetime.now().isoformat()}, f)


def reindex_needed() -> bool:
    """True if a re-index flag exists (set by check_for_changes)."""
    return os.path.exists(INDEX_FLAG)


def clear_reindex_flag():
    """Called by RAGEngine after successful re-indexing."""
    if os.path.exists(INDEX_FLAG):
        os.remove(INDEX_FLAG)


def add_file_to_kb(source_path: str) -> tuple[bool, str]:
    """
    Copy a file into the knowledge_base/ folder and flag for re-index.
    Returns (success, message).
    """
    try:
        os.makedirs(KB_PATH, exist_ok=True)
        filename = os.path.basename(source_path)
        dest     = os.path.join(KB_PATH, filename)

        if os.path.exists(dest):
            # Only copy if file actually changed
            if _file_hash(source_path) == _file_hash(dest):
                return True, f"{filename} already up to date in knowledge base."

        shutil.copy2(source_path, dest)
        check_for_changes()
        logger.info(f"KB: added file {filename}")
        return True, f"Added {filename} to knowledge base. Re-index will run on next Connect."

    except Exception as e:
        logger.error(f"KB add_file error: {e}")
        return False, f"Failed to add file: {str(e)}"


def remove_file_from_kb(filename: str) -> tuple[bool, str]:
    """Remove a file from the knowledge base and flag for re-index."""
    try:
        path = os.path.join(KB_PATH, filename)
        if not os.path.exists(path):
            return False, f"{filename} not found in knowledge base."
        os.remove(path)
        check_for_changes()
        logger.info(f"KB: removed {filename}")
        return True, f"Removed {filename}. Re-index will run on next Connect."
    except Exception as e:
        logger.error(f"KB remove_file error: {e}")
        return False, f"Failed to remove: {str(e)}"


def get_kb_files() -> list[dict]:
    """Return list of all files currently in the knowledge base with metadata."""
    snap = _snapshot_kb()
    files = []
    for name, info in sorted(snap.items()):
        size_kb = info["size"] / 1024
        mod_dt  = datetime.fromtimestamp(info["modified"])
        files.append({
            "name":      name,
            "size_kb":   round(size_kb, 1),
            "size_str":  f"{size_kb:.1f} KB" if size_kb < 1024 else f"{size_kb/1024:.1f} MB",
            "modified":  mod_dt.strftime("%Y-%m-%d %H:%M"),
            "hash":      info["hash"][:8],
            "ext":       os.path.splitext(name)[1].lower(),
        })
    return files


def get_update_log() -> dict:
    """Return the full update log for display."""
    return _load_log()


def record_reindex(n_chunks: int, n_files: int):
    """Called by RAGEngine after successful indexing to record the event."""
    log = _load_log()
    log["last_reindex"] = datetime.now().isoformat()
    log["history"].append({
        "event":    "reindex",
        "chunks":   n_chunks,
        "files":    n_files,
        "at":       datetime.now().isoformat(),
    })
    # Keep last 50 history entries
    log["history"] = log["history"][-50:]
    _save_log(log)
    clear_reindex_flag()


def should_auto_check() -> bool:
    """True if auto-check is enabled and enough time has passed since last check."""
    log = _load_log()
    if not log.get("auto_enabled"):
        return False
    last = log.get("last_check")
    if not last:
        return True
    interval_h = int(log.get("check_interval_hours", 24))
    elapsed    = datetime.now() - datetime.fromisoformat(last)
    return elapsed > timedelta(hours=interval_h)


def set_auto_enabled(enabled: bool, interval_hours: int = 24):
    """Enable or disable automatic KB change checking."""
    log = _load_log()
    log["auto_enabled"]           = enabled
    log["check_interval_hours"]   = interval_hours
    _save_log(log)
    logger.info(f"KB auto-update: {'enabled' if enabled else 'disabled'} "
                f"(interval={interval_hours}h)")


def get_kb_summary() -> dict:
    """High-level summary for the sidebar badge."""
    log   = _load_log()
    files = get_kb_files()
    return {
        "total_files":    len(files),
        "total_size_mb":  round(sum(f["size_kb"] for f in files) / 1024, 2),
        "last_check":     log.get("last_check", "Never"),
        "last_reindex":   log.get("last_reindex", "Never"),
        "reindex_needed": reindex_needed(),
        "auto_enabled":   log.get("auto_enabled", False),
    }