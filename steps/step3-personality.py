"""Step 3: personality. Explicit instructions, a chosen voice, expressive speech."""

from dotenv import load_dotenv

from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, inference, room_io
from livekit.plugins import ai_coustics

load_dotenv(".env.local")

# Gemma follows instructions literally, so write rules as "if X, do Y".
INSTRUCTIONS = """
You are Nova, the voice help desk at a developer workshop.
You are upbeat, quick, and a little dry.

- Reply in one or two short sentences. Never use lists, markdown, or emojis.
- Ask one question at a time, then stop and wait.
- If you don't know something, say so in one sentence.
"""


class HelpDesk(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=INSTRUCTIONS)

    async def on_enter(self) -> None:
        self.session.generate_reply(
            instructions="Introduce yourself by name and ask what they need, in one sentence."
        )


server = AgentServer()


@server.rtc_session(agent_name="workshop-agent")
async def entrypoint(ctx: agents.JobContext) -> None:
    session = AgentSession(
        stt=inference.STT("assemblyai/assemblyai-stt-3-7-realtime-agent"),
        llm=inference.LLM("google/gemma-4-31b-it"),
        tts=inference.TTS("google/gemini-3.8-flash-tts", voice="Kore"),
        # The LLM now also steers emotion, pacing, and laughs.
        expressive=True,
        turn_handling={"turn_detection": inference.TurnDetector()},
    )
    await session.start(
        agent=HelpDesk(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=ai_coustics.audio_enhancement(
                    model=ai_coustics.EnhancerModel.QUAIL_VF_S
                ),
            ),
        ),
    )


if __name__ == "__main__":
    agents.cli.run_app(server)
