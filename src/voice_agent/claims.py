"""Corrects the model when it says that something was done and nothing was."""

import logging

from livekit.agents import AgentSession, SpeechCreatedEvent
from livekit.agents.beta import DecisionGuardrail, GuardrailDecisionEvent
from livekit.agents.llm import DecisionModel, Probability

from voice_agent.tools.tickets import TicketDesk

logger = logging.getLogger(__name__)

NO_ACCOUNT_ACCESS = "To be clear, I can't change anything in your account myself."

CLAIMS = {
    "ticket": Probability(
        "The agent says that it has already created, opened, submitted or sent a support ticket "
        "or request for the caller."
    ),
    "account": Probability(
        "The agent says that it has itself already changed something in the caller's account, "
        "such as cancelling a plan, issuing a refund or updating a domain."
    ),
}
# With microsoft/decision-1, false claims score 0.68 and more, other sentences 0.43 and less.
THRESHOLD = 0.6


def correct_false_claims(
    session: AgentSession, desk: TicketDesk, model: DecisionModel | str
) -> None:
    """Compare what the model announced with what code did, and speak up when they differ.

    The check runs after the message was spoken. Before it, every reply would start 0.2 s later.
    """
    guardrail = DecisionGuardrail(session, model=model)
    spoken_by_code: set[str] = set()

    @session.on("speech_created")
    def remember_source(event: SpeechCreatedEvent) -> None:
        if event.source == "say":
            spoken_by_code.add(event.speech_handle.id)

    @guardrail.on_agent_turn(decisions=CLAIMS)
    def compare(event: GuardrailDecisionEvent) -> None:
        if event.speech_id in spoken_by_code:
            return
        correction = None
        if event.get("account", 0.0) > THRESHOLD:
            correction = NO_ACCOUNT_ACCESS
        elif event.get("ticket", 0.0) > THRESHOLD:
            correction = desk.denial()
        if correction:
            logger.warning("the model announced something that did not happen")
            session.say(correction)
