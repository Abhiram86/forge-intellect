"""Environment configuration and constants."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("finance", "inventory", "sales", "procurement", "hr_payroll", "other")


@dataclass(frozen=True)
class Config:
    groq_key: str
    nvidia_key: str
    groq_model: str
    decider_model: str
    embed_model: str
    embed_provider: str
    index_dir: Path
    modules_dir: Path
    candidate_name: str
    groq_in_cost_m: float = 0.80
    groq_out_cost_m: float = 4.00
    min_cite_score: float = 0.38
    timeout_s: float = 25.0
    max_retries: int = 3
    groq_max_wait_s: float = 65.0


def load_config() -> Config:
    load_dotenv(ROOT / ".env", override=False)
    return Config(
        groq_key=os.environ.get("GROQ_API_KEY", "").strip(),
        nvidia_key=os.environ.get("NVIDIA_API_KEY", "").strip(),
        groq_model=os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b").strip(),
        decider_model=os.environ.get("DECIDER_MODEL", "perplexity-ai/pplx-decider-v1.3").strip(),
        embed_model=os.environ.get("EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b").strip(),
        embed_provider=os.environ.get("EMBED_PROVIDER", "nvidia").strip().lower(),
        index_dir=Path(os.environ.get("INDEX_DIR", str(ROOT / "index"))),
        modules_dir=Path(os.environ.get("MODULES_DIR", str(ROOT / "data" / "modules"))),
        candidate_name=os.environ.get("CANDIDATE_NAME", "Candidate").strip(),
        groq_max_wait_s=float(os.environ.get("GROQ_MAX_RETRY_WAIT_S", "65.0")),
    )
