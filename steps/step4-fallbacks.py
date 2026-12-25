"""Step 4: resilience. Every model has a backup, and we break one live."""

import logging

from dotenv import load_dotenv

from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, inference, llm, room_io
from livekit.plugins import ai_coustics

load_dotenv(".env.local")
logger = logging.getLogger("workshop")

PRIMARY_LLM = "google/gemma-4-31b-it"  # break me: "google/not-a-model"

# Gemma follows instructions literally, so write rules as "if X, do Y".
INSTRUCTIONS = """
You are Nova, the voice help desk at a developer workshop.
You are upbeat, quick, and a little dry.

- Reply in one or two short sentences. Never use lists, markdown, or emojis.
- Ask one question at a time, then stop and wait.
- If you don't know something, say so in one sentence.
"""


def gemini_voice(name: str) -> inference.TTS:
    return inference.TTS(
        "google/gemini-3.8-flash-tts",
        voice=name,
        # Use only the fallbacks listed here, not the LiveKit defaults.
        fallback=[f"google/gemini-3.8-flash-lite-tts:{name}", "inworld/inworld-tts-2"],
        disable_system_default_fallback=True,
    )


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
    # LLM fallback runs in our process.
    resilient_llm = llm.FallbackAdapter(
        [
            inference.LLM(PRIMARY_LLM),
            inference.LLM("google/gemini-3.5-flash-lite"),
        ]
    )

    @resilient_llm.on("llm_availability_changed")
    def on_llm_change(ev: llm.AvailabilityChangedEvent) -> None:
        logger.warning("LLM %s available=%s", ev.llm.model, ev.available)

    session = AgentSession(
        # STT and TTS fallback run inside LiveKit Inference.
        stt=inference.STT(
            "assemblyai/assemblyai-stt-3-7-realtime-agent",
            fallback="deepgram/nova-3",
        ),
        llm=resilient_llm,
        tts=gemini_voice("Kore"),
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
