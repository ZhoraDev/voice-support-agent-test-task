import pytest

from voice_agent.config import Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("STT_MODEL", "LLM_MODEL", "TTS_MODEL", "WORKFLOW", "CUSTOMER_ID"):
        monkeypatch.delenv(name, raising=False)


def test_model_can_be_overridden_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-6-luna")

    settings = Settings.from_env()

    assert settings.llm_model == "openai/gpt-6-luna"
    assert settings.stt_model == Settings().stt_model


def test_blank_variable_keeps_the_default(monkeypatch):
    monkeypatch.setenv("TTS_MODEL", "  ")

    assert Settings.from_env().tts_model == Settings().tts_model
