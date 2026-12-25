import pytest

from voice_agent.config import Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("STT_MODEL", "LLM_MODEL", "TTS_MODEL", "WORKFLOW", "CUSTOMER_ID", "QDRANT_URL"):
        monkeypatch.delenv(name, raising=False)


def test_model_can_be_overridden_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-6-luna")

    settings = Settings.from_env()

    assert settings.llm_model == "openai/gpt-6-luna"
    assert settings.stt_model == Settings().stt_model


def test_vector_database_is_off_until_its_address_is_set(monkeypatch):
    assert Settings.from_env().qdrant_url == ""

    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")

    assert Settings.from_env().qdrant_url == "http://localhost:6333"


def test_voice_belongs_to_the_default_speech_model(monkeypatch):
    monkeypatch.setenv("TTS_MODEL", Settings().tts_model)
    assert Settings.from_env().tts_voice == Settings().tts_voice

    monkeypatch.setenv("TTS_MODEL", "cartesia/sonic-3.6")
    assert Settings.from_env().tts_voice == ""


def test_blank_variable_keeps_the_default(monkeypatch):
    monkeypatch.setenv("TTS_MODEL", "  ")

    assert Settings.from_env().tts_model == Settings().tts_model
