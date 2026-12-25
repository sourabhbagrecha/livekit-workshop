"""Step 1: the smallest voice agent. STT -> LLM -> TTS, one API key."""

from dotenv import load_dotenv

from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, inference

load_dotenv(".env.local")


class HelpDesk(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="You are a helpful voice assistant.")

    async def on_enter(self) -> None:
        self.session.generate_reply(instructions="Greet the user in one short sentence.")


server = AgentServer()


@server.rtc_session(agent_name="workshop-agent")
async def entrypoint(ctx: agents.JobContext) -> None:
    session = AgentSession(
        stt=inference.STT("assemblyai/assemblyai-stt-3-7-realtime-agent"),
        llm=inference.LLM("google/gemma-4-31b-it"),
        tts=inference.TTS("google/gemini-3.8-flash-tts"),
        # The old way, on purpose: any pause ends your turn, any sound interrupts.
        turn_handling={
            "turn_detection": "vad",
            "interruption": {"mode": "vad"},
        },
    )
    await session.start(agent=HelpDesk(), room=ctx.room)


if __name__ == "__main__":
    agents.cli.run_app(server)
