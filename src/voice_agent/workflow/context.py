import yaml

from voice_agent.workflow.runner import TurnState

NO_DOCUMENTATION = """\
The documentation cannot be searched right now. If the next user message asks for information, \
say exactly "I can't check my documentation right now. Please try again in a moment." \
Do not answer from memory and do not say that the documentation lacks it."""


def build_context(state: TurnState) -> str:
    """Describe what the graph found, for the model that writes the reply."""
    if state.hits:
        parts = ["Documentation context for the next user message:"]
        parts += [f"[{hit.title}]\n{hit.text}" for hit in state.hits]
    else:
        parts = [NO_DOCUMENTATION]
    if account := {key: value for key, value in state.facts.items() if value}:
        facts = yaml.safe_dump(account, sort_keys=False, allow_unicode=True).strip()
        parts.append(f"Verified account data of this caller:\n{facts}")
    if state.failures:
        parts.append(f"These could not be checked: {', '.join(state.failures)}")
    return "\n\n".join(parts)
