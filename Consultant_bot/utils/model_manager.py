"""
Multi-Model Manager - Consultant Bot
Supports: OpenAI (GPT-4o, GPT-4o-mini), Google (Gemini)
Each provider is wrapped into a unified interface so chatbot.py never
needs to know which provider is active.
"""

import os
from typing import Optional
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from utils.config import logger

# ── Provider catalogue ────────────────────────────────────────────────────────
# Structure: provider_id -> { display_name, models: [{ id, label, context, cost_per_1m_input, cost_per_1m_output }] }

PROVIDERS = {
    "openai": {
        "display_name": "OpenAI",
        "icon": "🟢",
        "key_label": "OpenAI API Key",
        "key_prefix": "sk-",
        "key_env": "OPENAI_API_KEY",
        "models": [
            {"id": "gpt-4o",          "label": "GPT-4o",           "context": 128_000, "input": 5.00,  "output": 15.00},
            {"id": "gpt-4o-mini",     "label": "GPT-4o Mini",      "context": 128_000, "input": 0.15,  "output": 0.60},
            {"id": "gpt-4-turbo",     "label": "GPT-4 Turbo",      "context": 128_000, "input": 10.00, "output": 30.00},
            {"id": "gpt-3.5-turbo",   "label": "GPT-3.5 Turbo",   "context": 16_385,  "input": 0.50,  "output": 1.50},
        ],
    },
    "google": {
        "display_name": "Google",
        "icon": "🔵",
        "key_label": "Google AI API Key",
        "key_prefix": "AI",
        "key_env": "GOOGLE_API_KEY",
        "models": [
            {"id": "gemini-1.5-pro",    "label": "Gemini 1.5 Pro",    "context": 1_000_000, "input": 3.50,  "output": 10.50},
            {"id": "gemini-1.5-flash",  "label": "Gemini 1.5 Flash",  "context": 1_000_000, "input": 0.075, "output": 0.30},
            {"id": "gemini-2.0-flash",  "label": "Gemini 2.0 Flash",  "context": 1_000_000, "input": 0.10,  "output": 0.40},
        ],
    },
}

# Default selections
DEFAULT_PROVIDER = "openai"
DEFAULT_MODEL    = "gpt-4o"


# ── LLM Factory ──────────────────────────────────────────────────────────────

def build_llm(provider: str, model_id: str, api_key: str,
              temperature: float = 0.3, max_tokens: int = 4096) -> Optional[BaseChatModel]:
    """
    Instantiate the correct LangChain chat model for the given provider.
    Returns None and logs an error if the provider package is not installed.
    """
    try:
        if provider == "openai":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model=model_id,
                api_key=api_key,
                temperature=temperature,
                max_tokens=max_tokens,
            )


        elif provider == "google":
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
            except ImportError:
                raise ImportError("Run: pip install langchain-google-genai")
            return ChatGoogleGenerativeAI(
                model=model_id,
                google_api_key=api_key,
                temperature=temperature,
                max_output_tokens=max_tokens,
            )

        else:
            raise ValueError(f"Unknown provider: {provider}")

    except Exception as e:
        logger.error(f"Failed to build LLM ({provider}/{model_id}): {e}")
        raise


def build_embeddings(provider: str, api_key: str):
    """
    Always use OpenAI embeddings for the RAG vector store
    (keeps the knowledge base consistent regardless of chat model).
    Falls back gracefully if key is missing.
    """
    from langchain_openai import OpenAIEmbeddings
    from utils.config import config
    # Prefer the openai key if available, otherwise use whatever was passed
    key = os.getenv("OPENAI_API_KEY") or api_key
    return OpenAIEmbeddings(model=config.OPENAI_EMBEDDING_MODEL, api_key=key)


# ── Pricing helpers ───────────────────────────────────────────────────────────

def get_model_info(provider: str, model_id: str) -> dict:
    """Return the metadata dict for a specific provider+model combo."""
    for m in PROVIDERS.get(provider, {}).get("models", []):
        if m["id"] == model_id:
            return m
    return {}


def estimate_cost_multi(input_tokens: int, output_tokens: int,
                        provider: str, model_id: str) -> dict:
    """Estimate cost for any provider/model."""
    info = get_model_info(provider, model_id)
    if not info:
        return {"total_cost_usd": 0.0, "input_tokens": input_tokens,
                "output_tokens": output_tokens, "model": model_id}

    input_cost  = (input_tokens  / 1_000_000) * info["input"]
    output_cost = (output_tokens / 1_000_000) * info["output"]
    return {
        "input_tokens":   input_tokens,
        "output_tokens":  output_tokens,
        "total_tokens":   input_tokens + output_tokens,
        "input_cost_usd":  round(input_cost,  6),
        "output_cost_usd": round(output_cost, 6),
        "total_cost_usd":  round(input_cost + output_cost, 6),
        "provider": provider,
        "model": model_id,
    }


# ── Key validation ────────────────────────────────────────────────────────────

def validate_key_for_provider(provider: str, api_key: str) -> tuple[bool, str]:
    """Basic format check for each provider's API key."""
    if not api_key or len(api_key) < 10:
        return False, "API key is too short."

    prefix = PROVIDERS.get(provider, {}).get("key_prefix", "")
    if prefix and not api_key.startswith(prefix):
        return False, f"{PROVIDERS[provider]['display_name']} keys must start with '{prefix}'."

    return True, ""


def get_provider_list() -> list[dict]:
    """Return list of provider dicts for display in UI."""
    return [
        {"id": pid, **{k: v for k, v in pdata.items() if k != "models"}}
        for pid, pdata in PROVIDERS.items()
    ]


def get_models_for_provider(provider: str) -> list[dict]:
    """Return list of model dicts for a given provider."""
    return PROVIDERS.get(provider, {}).get("models", [])