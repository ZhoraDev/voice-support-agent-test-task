import pytest
from dotenv import load_dotenv
from livekit.agents import AgentSession, inference

from voice_agent.assembly import completer, create_agent
from voice_agent.config import Settings
from voice_agent.retrieval.loading import load_retriever

load_dotenv(".env.local")


@pytest.fixture(scope="session")
def retriever():
    settings = Settings()
    return load_retriever(settings.kb_dir, settings.embedding_model)


@pytest.fixture
async def judge():
    async with inference.LLM(model="openai/gpt-6-luna") as model:
        yield model


@pytest.fixture
def settings():
    return Settings()


@pytest.fixture
async def session(retriever, settings):
    async with (
        inference.LLM(model=settings.llm_model) as model,
        AgentSession(llm=model) as session,
    ):
        agent = create_agent(settings, retriever, completer(model))
        await session.start(agent, capture_run=True)
        yield session
