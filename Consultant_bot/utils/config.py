"""
Configuration - Consultant Bot
Handles environment loading, rate limiting, logging, and validation.
Updated: multi-model + multi-language support
"""

import os
import logging
import time
import re
from datetime import datetime
from functools import wraps
from typing import Optional
from dotenv import load_dotenv

# Search multiple locations for .env — works no matter where you run the app from
def _find_and_load_dotenv():
    candidates = [
        os.path.join(os.path.dirname(__file__), "..", ".env"),
        os.path.join(os.path.dirname(__file__), "..", "..", ".env"),
        os.path.join(os.getcwd(), ".env"),
        os.path.expanduser("~/.env"),
    ]
    for p in candidates:
        p = os.path.abspath(p)
        if os.path.exists(p):
            load_dotenv(p, override=True)
            return p
    load_dotenv()
    return None

_find_and_load_dotenv()


class Config:
    # ── OpenAI (primary + embeddings) ──
    OPENAI_API_KEY:       str   = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL:         str   = os.getenv("OPENAI_MODEL", "gpt-4o")
    OPENAI_EMBEDDING_MODEL: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    # ── Anthropic ──
    ANTHROPIC_API_KEY:    str   = os.getenv("ANTHROPIC_API_KEY", "")

    # ── Google ──
    GOOGLE_API_KEY:       str   = os.getenv("GOOGLE_API_KEY", "")

    # ── App settings ──
    APP_ENV:      str   = os.getenv("APP_ENV", "development")
    LOG_LEVEL:    str   = os.getenv("LOG_LEVEL", "INFO")
    MAX_TOKENS:   int   = int(os.getenv("MAX_TOKENS", "4096"))
    TEMPERATURE:  float = float(os.getenv("TEMPERATURE", "0.3"))

    # ── Rate limiting ──
    RATE_LIMIT_CALLS:  int = int(os.getenv("RATE_LIMIT_CALLS", "20"))
    RATE_LIMIT_PERIOD: int = int(os.getenv("RATE_LIMIT_PERIOD", "60"))

    # ── RAG ──
    CHUNK_SIZE:      int = int(os.getenv("CHUNK_SIZE", "800"))
    CHUNK_OVERLAP:   int = int(os.getenv("CHUNK_OVERLAP", "100"))
    TOP_K_RESULTS:   int = int(os.getenv("TOP_K_RESULTS", "5"))
    VECTOR_DB_PATH:  str = os.getenv("VECTOR_DB_PATH", "./vector_store")

    # ── Optional ──
    RAPIDAPI_KEY: Optional[str] = os.getenv("RAPIDAPI_KEY")
    NEWS_API_KEY: Optional[str] = os.getenv("NEWS_API_KEY")


config = Config()


# ── Logging ───────────────────────────────────────────────────────────────────
def setup_logger(name: str = "career_bot") -> logging.Logger:
    os.makedirs("logs", exist_ok=True)
    log_level = getattr(logging, config.LOG_LEVEL.upper(), logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    if not logger.handlers:
        # Force UTF-8 on Windows console so arrow/emoji chars don't crash
        import sys, io
        stream = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace") \
                 if hasattr(sys.stdout, "buffer") else sys.stdout
        ch = logging.StreamHandler(stream)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        fh = logging.FileHandler(
            f"logs/career_bot_{datetime.now().strftime('%Y%m%d')}.log",
            encoding="utf-8"
        )
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    return logger

logger = setup_logger()


# ── Rate limiter ──────────────────────────────────────────────────────────────
class RateLimiter:
    def __init__(self, max_calls: int, period: int):
        self.max_calls = max_calls
        self.period    = period
        self.calls: list = []

    def is_allowed(self) -> bool:
        now = time.time()
        self.calls = [t for t in self.calls if now - t < self.period]
        if len(self.calls) < self.max_calls:
            self.calls.append(now)
            return True
        return False

    def wait_time(self) -> float:
        if not self.calls:
            return 0
        return max(0, self.period - (time.time() - min(self.calls)))

rate_limiter = RateLimiter(config.RATE_LIMIT_CALLS, config.RATE_LIMIT_PERIOD)


def rate_limited(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not rate_limiter.is_allowed():
            wait = rate_limiter.wait_time()
            logger.warning(f"Rate limit hit. Next call in {wait:.1f}s")
            raise RuntimeError(f"Rate limit exceeded. Please wait {wait:.0f} seconds.")
        return func(*args, **kwargs)
    return wrapper


# ── Input validation ──────────────────────────────────────────────────────────
PROMPT_INJECTION_PATTERNS = [
    r"ignore (all |previous |above |prior )?(instructions?|prompts?|rules?|constraints?)",
    r"you are now", r"pretend (to be|you are|you're)",
    r"disregard (all |the |your )?(previous |prior |above |instructions?|rules?|safety|guidelines?)",
    r"system:?\s*\[", r"<\s*system\s*>", r"jailbreak", r"dan mode", r"developer mode",
]
COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in PROMPT_INJECTION_PATTERNS]


def validate_user_input(text: str) -> tuple:
    if not text or not text.strip():
        return False, "Please enter a question or message."
    if len(text.strip()) < 3:
        return False, "Your message is too short."
    if len(text) > 5000:
        return False, "Message too long (max 5,000 characters)."
    for pattern in COMPILED_PATTERNS:
        if pattern.search(text):
            logger.warning(f"Prompt injection detected: {text[:100]}")
            return False, "Potentially unsafe content detected. Please rephrase."
    return True, ""


def sanitize_input(text: str) -> str:
    return text.replace("\x00", "").strip()


# ── Key validation ────────────────────────────────────────────────────────────
def validate_api_key(api_key: str, provider: str = "openai") -> bool:
    if not api_key or len(api_key) < 10:
        return False
    prefixes = {"openai": "sk-", "anthropic": "sk-ant-", "google": "AI"}
    prefix = prefixes.get(provider, "")
    return api_key.startswith(prefix) if prefix else True


# ── Token / cost helpers ──────────────────────────────────────────────────────
def estimate_tokens(text: str) -> int:
    return len(text) // 4


def estimate_cost(input_tokens: int, output_tokens: int, model: str = "gpt-4o") -> dict:
    """Legacy helper kept for backward compat — prefer estimate_cost_multi()."""
    from utils.model_manager import estimate_cost_multi, DEFAULT_PROVIDER
    # Guess provider from model name
    provider = "anthropic" if "claude" in model else ("google" if "gemini" in model else "openai")
    return estimate_cost_multi(input_tokens, output_tokens, provider, model)