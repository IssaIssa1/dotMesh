"""Settings read from the environment (.env at the repo root)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _get(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    espresso_api_key: str
    espresso_base_url: str
    espresso_model: str
    espresso_timeout_s: float
    espresso_max_rps: float
    espresso_max_in_flight: int
    espresso_cache_dir: Path

    llm_provider: str
    gemini_api_key: str
    gemini_planner_model: str
    gemini_judge_model: str
    gemini_critic_model: str
    gemini_slicer_model: str
    gemini_image_model: str

    runs_dir: Path

    gradium_api_key: str = ""
    gradium_base_url: str = "https://api.gradium.ai/api"
    gradium_language: str = "en"


def get_settings() -> Settings:
    def path(name: str, default: str) -> Path:
        p = Path(_get(name, default))
        return p if p.is_absolute() else ROOT / p

    return Settings(
        espresso_api_key=_get("ESPRESSO_API_KEY"),
        espresso_base_url=_get("ESPRESSO_BASE_URL", "https://ls-espresso-openai-yezmxbhcwq-ew.a.run.app/v1"),
        espresso_model=_get("ESPRESSO_MODEL", "espresso"),
        espresso_timeout_s=float(_get("ESPRESSO_TIMEOUT_S", "300")),
        espresso_max_rps=float(_get("ESPRESSO_MAX_RPS", "2")),
        espresso_max_in_flight=int(_get("ESPRESSO_MAX_IN_FLIGHT", "2")),
        espresso_cache_dir=path("ESPRESSO_CACHE_DIR", ".cache/espresso"),
        llm_provider=_get("LLM_PROVIDER", "gemini").lower(),
        gemini_api_key=_get("GEMINI_API_KEY"),
        gemini_planner_model=_get("GEMINI_PLANNER_MODEL", "gemini-3.1-pro-preview"),
        gemini_judge_model=_get("GEMINI_JUDGE_MODEL", "gemini-3.8-flash"),
        gemini_critic_model=_get("GEMINI_CRITIC_MODEL", "gemini-3.1-pro-preview"),
        gemini_slicer_model=_get("GEMINI_SLICER_MODEL", _get("GEMINI_PLANNER_MODEL", "gemini-3.1-pro-preview")),
        gemini_image_model=_get("GEMINI_IMAGE_MODEL", "gemini-nano-banana-2.1"),
        runs_dir=path("RUNS_DIR", "runs"),
        gradium_api_key=_get("GRADIUM_API_KEY"),
        gradium_base_url=_get("GRADIUM_BASE_URL", "https://api.gradium.ai/api").rstrip("/"),
        gradium_language=_get("GRADIUM_LANGUAGE", "en"),
    )
