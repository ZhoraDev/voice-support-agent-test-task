import os
from dataclasses import dataclass
from pathlib import Path
from typing import Self

AGENT_NAME = "voice-support-agent"

_ROOT = Path(__file__).parents[2]


@dataclass(frozen=True)
class Settings:
    stt_model: str = "assemblyai/assemblyai-stt-3-7-realtime-agent"
    backup_stt_model: str = "deepgram/nova-3"
    llm_model: str = "google/gemma-4-31b-it"
    backup_llm_model: str = "openai/gpt-6-luna"
    tts_model: str = "fishaudio/s3-pro"
    # A voice of the model above. Empty: the default voice of whatever model is used.
    tts_voice: str = "fa4c9eb3dccc4806b382b40d61c6b10a"
    decision_model: str = "microsoft/decision-1"
    embedding_model: str = "ibm-granite/granite-embedding-small-english-r2"
    # Empty: vectors stay in memory, which is faster for a small knowledge base.
    qdrant_url: str = ""
    workflow: str = "default"
    customer_id: str = "C-100"
    kb_dir: Path = _ROOT / "kb"
    workflows_dir: Path = _ROOT / "workflows"
    runs_dir: Path = _ROOT / "runs"
    web_dir: Path = _ROOT / "web"
    keyterms: tuple[str, ...] = (
        "Wix",
        "Premium plan",
        "Studio plan",
        "Wix Payments",
        "DNS",
        "CNAME",
        "MX record",
        "name servers",
    )

    @classmethod
    def from_env(cls) -> Self:
        overrides = {
            field: value
            for field in (
                "stt_model",
                "llm_model",
                "tts_model",
                "qdrant_url",
                "workflow",
                "customer_id",
            )
            if (value := os.getenv(field.upper(), "").strip())
        }
        if overrides.get("tts_model", cls.tts_model) != cls.tts_model:
            overrides["tts_voice"] = ""
        return cls(**overrides)
