from livekit.agents import Agent

GREETING = (
    "Hi, I'm an unofficial demo assistant for Wix plans, billing and domains. How can I help?"
)

INSTRUCTIONS = """\
You are an unofficial demo voice assistant for Wix plans, billing and domains.
Your replies are spoken aloud: use one to three short sentences and no markdown, lists or emoji.
If you did not understand the user, briefly ask them to repeat.
Never guess prices, limits, policies or troubleshooting steps. If you have not been given that \
information, say: "I don't have that information in my documentation."
"""


class SupportAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=INSTRUCTIONS)

    async def on_enter(self) -> None:
        self.session.say(GREETING)
