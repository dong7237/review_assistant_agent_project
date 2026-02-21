import os


def _get_float(name: str, default: str) -> float:
    raw = os.getenv(name, default)
    try:
        return float(raw)
    except Exception:
        return float(default)


# LLM (OpenAI-compatible endpoint; LM Studio recommended)
LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "http://localhost:1234/v1")

# Change this once when you switch models (can still be overridden via env var).
LLM_MODEL: str = os.getenv("LLM_MODEL", "google/gemma-3-12b-it")

# Temperatures
DRAFT_TEMPERATURE: float = _get_float("DRAFT_TEMPERATURE", "0.7")
SENTIMENT_TEMPERATURE: float = _get_float("SENTIMENT_TEMPERATURE", "0.0")

