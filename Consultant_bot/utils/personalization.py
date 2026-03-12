"""
Personalization Module - Consultant Bot
Uses ChromaDB to store and retrieve per-user conversation memory,
preferences, and interaction history for personalized responses.
"""

import os
import json
from datetime import datetime
from typing import Optional
import chromadb
from chromadb.config import Settings
from utils.config import logger

CHROMA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "chroma_store")


def _get_chroma_client():
    """Return a persistent ChromaDB client."""
    os.makedirs(CHROMA_PATH, exist_ok=True)
    return chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(anonymized_telemetry=False)
    )


def _get_user_collection(user_id: int):
    """Get or create a ChromaDB collection scoped to a specific user."""
    client = _get_chroma_client()
    collection_name = f"user_{user_id}_memory"
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"user_id": str(user_id), "created": datetime.now().isoformat()}
    )


# ── Memory Storage ────────────────────────────

def save_conversation_turn(user_id: int, user_message: str, bot_response: str,
                            tools_used: list = None, sources_used: list = None):
    """
    Save a conversation turn to ChromaDB for future personalized retrieval.
    Each turn is stored as a searchable document.
    """
    try:
        collection = _get_user_collection(user_id)
        timestamp = datetime.now().isoformat()
        turn_id = f"turn_{user_id}_{timestamp}"

        # Store user message + bot response as one searchable document
        document = f"User asked: {user_message}\nAssistant responded: {bot_response}"

        metadata = {
            "user_id": str(user_id),
            "timestamp": timestamp,
            "user_message": user_message[:500],
            "tools_used": json.dumps(tools_used or []),
            "sources_used": json.dumps([s.get("source", "") for s in (sources_used or [])]),
            "type": "conversation"
        }

        collection.add(
            documents=[document],
            metadatas=[metadata],
            ids=[turn_id]
        )
        logger.debug(f"Saved conversation turn for user {user_id}")

    except Exception as e:
        logger.error(f"Failed to save conversation turn: {e}")


def save_user_preference(user_id: int, preference_key: str, preference_value: str):
    """
    Save a learned user preference to ChromaDB.
    E.g. preferred industry, salary expectations, learning style.
    """
    try:
        collection = _get_user_collection(user_id)
        pref_id = f"pref_{user_id}_{preference_key}"
        timestamp = datetime.now().isoformat()

        document = f"User preference - {preference_key}: {preference_value}"
        metadata = {
            "user_id": str(user_id),
            "type": "preference",
            "preference_key": preference_key,
            "preference_value": preference_value[:500],
            "timestamp": timestamp
        }

        # Upsert — replace if preference_key already exists for this user
        try:
            collection.update(
                documents=[document],
                metadatas=[metadata],
                ids=[pref_id]
            )
        except Exception:
            collection.add(
                documents=[document],
                metadatas=[metadata],
                ids=[pref_id]
            )
        logger.debug(f"Saved preference '{preference_key}' for user {user_id}")

    except Exception as e:
        logger.error(f"Failed to save preference: {e}")


def get_relevant_memory(user_id: int, current_query: str, n_results: int = 4) -> str:
    """
    Retrieve past conversation turns most semantically relevant to the current query.
    Returns a formatted string to inject into the system prompt.
    """
    try:
        collection = _get_user_collection(user_id)
        count = collection.count()
        if count == 0:
            return ""

        results = collection.query(
            query_texts=[current_query],
            n_results=min(n_results, count),
            where={"type": "conversation"}
        )

        if not results["documents"] or not results["documents"][0]:
            return ""

        memory_parts = []
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            date = meta.get("timestamp", "")[:10]
            memory_parts.append(f"[{date}] {doc[:300]}")

        return "## Relevant Past Conversations:\n" + "\n\n".join(memory_parts)

    except Exception as e:
        logger.error(f"Failed to retrieve memory: {e}")
        return ""


def get_user_preferences(user_id: int) -> dict:
    """
    Retrieve all stored preferences for a user.
    Returns dict of {preference_key: preference_value}.
    """
    try:
        collection = _get_user_collection(user_id)
        count = collection.count()
        if count == 0:
            return {}

        results = collection.get(
            where={"type": "preference"}
        )

        prefs = {}
        for meta in results.get("metadatas", []):
            if meta.get("user_id") == str(user_id):
                prefs[meta["preference_key"]] = meta["preference_value"]
        return prefs

    except Exception as e:
        logger.error(f"Failed to get preferences: {e}")
        return {}


def get_conversation_history(user_id: int, limit: int = 20) -> list:
    """
    Retrieve recent conversation turns for a user from ChromaDB.
    Returns list of dicts sorted by timestamp descending.
    """
    try:
        collection = _get_user_collection(user_id)
        count = collection.count()
        if count == 0:
            return []

        results = collection.get(
            where={"type": "conversation"},
            limit=min(limit, count)
        )

        turns = []
        for doc, meta in zip(results.get("documents", []), results.get("metadatas", [])):
            if meta.get("user_id") == str(user_id):
                turns.append({
                    "timestamp": meta.get("timestamp", ""),
                    "user_message": meta.get("user_message", ""),
                    "tools_used": json.loads(meta.get("tools_used", "[]")),
                    "sources_used": json.loads(meta.get("sources_used", "[]")),
                })

        # Sort newest first
        turns.sort(key=lambda x: x["timestamp"], reverse=True)
        return turns

    except Exception as e:
        logger.error(f"Failed to get conversation history: {e}")
        return []


def get_user_stats_chroma(user_id: int) -> dict:
    """Return usage statistics pulled from ChromaDB."""
    try:
        collection = _get_user_collection(user_id)
        all_data = collection.get(where={"user_id": str(user_id)})
        metadatas = all_data.get("metadatas", [])

        total_conversations = sum(1 for m in metadatas if m.get("type") == "conversation")
        total_preferences = sum(1 for m in metadatas if m.get("type") == "preference")

        all_tools = []
        for m in metadatas:
            if m.get("type") == "conversation":
                tools = json.loads(m.get("tools_used", "[]"))
                all_tools.extend(tools)

        tool_counts = {}
        for t in all_tools:
            tool_counts[t] = tool_counts.get(t, 0) + 1

        return {
            "total_conversations": total_conversations,
            "total_preferences": total_preferences,
            "most_used_tools": sorted(tool_counts.items(), key=lambda x: x[1], reverse=True)[:3],
            "memory_entries": len(metadatas)
        }

    except Exception as e:
        logger.error(f"Failed to get chroma stats: {e}")
        return {}


def delete_user_memory(user_id: int) -> tuple[bool, str]:
    """Delete all memory for a user (GDPR-style data deletion)."""
    try:
        client = _get_chroma_client()
        collection_name = f"user_{user_id}_memory"
        client.delete_collection(collection_name)
        logger.info(f"Deleted all memory for user {user_id}")
        return True, "All your memory data has been deleted."
    except Exception as e:
        logger.error(f"Failed to delete user memory: {e}")
        return False, f"Deletion failed: {str(e)}"


def build_personalized_context(user_id: int, profile: dict,
                                current_query: str) -> str:
    """
    Build a personalization context block to inject into the system prompt.
    Combines profile info + relevant past memory + learned preferences.
    """
    parts = []

    # Profile context
    if profile:
        profile_lines = []
        if profile.get("full_name"):
            profile_lines.append(f"Name: {profile['full_name']}")
        if profile.get("current_role"):
            profile_lines.append(f"Current Role: {profile['current_role']}")
        if profile.get("target_role"):
            profile_lines.append(f"Target Role: {profile['target_role']}")
        if profile.get("years_experience"):
            profile_lines.append(f"Years of Experience: {profile['years_experience']}")
        if profile.get("location"):
            profile_lines.append(f"Location: {profile['location']}")
        if profile.get("industry"):
            profile_lines.append(f"Industry: {profile['industry']}")
        if profile.get("skills_list"):
            profile_lines.append(f"Current Skills: {', '.join(profile['skills_list'][:10])}")
        if profile.get("goals"):
            profile_lines.append(f"Career Goals: {profile['goals']}")

        if profile_lines:
            parts.append("## User Profile:\n" + "\n".join(profile_lines))

    # Learned preferences
    prefs = get_user_preferences(user_id)
    if prefs:
        pref_lines = [f"- {k}: {v}" for k, v in list(prefs.items())[:5]]
        parts.append("## Learned Preferences:\n" + "\n".join(pref_lines))

    # Relevant memory
    memory = get_relevant_memory(user_id, current_query)
    if memory:
        parts.append(memory)

    return "\n\n".join(parts) if parts else ""


# ── Session Management (full conversations) ───────────────────────────────────

def save_session(user_id: int, session_title: str, messages: list) -> str:
    """
    Save a full conversation session so it can be resumed later.
    Returns the session_id.
    """
    try:
        collection  = _get_user_collection(user_id)
        session_id  = f"session_{user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        timestamp   = datetime.now().isoformat()

        # Build a plain-text summary of the conversation for searching
        summary_parts = []
        for m in messages[:20]:
            role = "You" if m["role"] == "user" else "Bot"
            summary_parts.append(f"{role}: {m['content'][:200]}")
        summary = "\n".join(summary_parts)

        collection.add(
            documents=[summary],
            metadatas=[{
                "user_id":       str(user_id),
                "type":          "session",
                "session_id":    session_id,
                "session_title": session_title[:100],
                "timestamp":     timestamp,
                "message_count": str(len(messages)),
                "messages_json": json.dumps(messages[:40]),   # store up to 40 messages
            }],
            ids=[session_id]
        )
        logger.info(f"Saved session {session_id} for user {user_id}")
        return session_id
    except Exception as e:
        logger.error(f"Failed to save session: {e}")
        return ""


def get_sessions(user_id: int, limit: int = 20) -> list:
    """
    Retrieve all saved sessions for a user, newest first.
    Returns list of dicts with id, title, timestamp, message_count, preview.
    """
    try:
        collection = _get_user_collection(user_id)
        count      = collection.count()
        if count == 0:
            return []

        results = collection.get(where={"type": "session"})
        sessions = []
        for doc, meta in zip(results.get("documents", []), results.get("metadatas", [])):
            if meta.get("user_id") != str(user_id):
                continue
            sessions.append({
                "session_id":    meta.get("session_id", ""),
                "title":         meta.get("session_title", "Untitled"),
                "timestamp":     meta.get("timestamp", ""),
                "message_count": int(meta.get("message_count", 0)),
                "preview":       doc[:120],
                "messages":      json.loads(meta.get("messages_json", "[]")),
            })

        sessions.sort(key=lambda x: x["timestamp"], reverse=True)
        return sessions[:limit]
    except Exception as e:
        logger.error(f"Failed to get sessions: {e}")
        return []


def delete_session(user_id: int, session_id: str) -> tuple:
    """Delete a specific saved session."""
    try:
        collection = _get_user_collection(user_id)
        collection.delete(ids=[session_id])
        return True, "Session deleted."
    except Exception as e:
        logger.error(f"Failed to delete session: {e}")
        return False, str(e)


def auto_title_session(messages: list) -> str:
    """
    Generate a short title from the first user message in the session.
    Falls back to date/time if no messages.
    """
    for m in messages:
        if m.get("role") == "user":
            text = m["content"][:60].strip()
            # Capitalise and trim to first sentence
            title = text.split("?")[0].split(".")[0].strip()
            return title[:50] + ("..." if len(text) > 50 else "")
    return f"Session {datetime.now().strftime('%b %d %H:%M')}"