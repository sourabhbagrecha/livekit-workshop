"""Step 2: natural turn-taking. Model-based turn detection, plus voice isolation."""

from dotenv import load_dotenv

from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, inference, room_io
from livekit.plugins import ai_coustics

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
        # Listens to how you speak, not just whether you paused.
        # Adaptive interruption handling is on by default in dev and on Cloud.
        turn_handling={"turn_detection": inference.TurnDetector(), "endpointing": {"min_delay": 0.6, "max_delay": 10}},
    )
    await session.start(
        agent=HelpDesk(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                # Keep the closest speaker, drop the rest of the room.
                noise_cancellation=ai_coustics.audio_enhancement(
                    model=ai_coustics.EnhancerModel.QUAIL_VF_S
                ),
            ),
        ),
    )


if __name__ == "__main__":
    agents.cli.run_app(server)
