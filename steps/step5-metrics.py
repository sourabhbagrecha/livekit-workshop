"""Step 5: measure it. Latency for every turn, usage for every session."""

import logging

from dotenv import load_dotenv

from livekit import agents
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    ConversationItemAddedEvent,
    inference,
    llm,
    room_io,
)
from livekit.plugins import ai_coustics

load_dotenv(".env.local")
logger = logging.getLogger("workshop")

# Gemma follows instructions literally, so write rules as "if X, do Y".
INSTRUCTIONS = """
You are Nova, the voice help desk at a developer workshop.
You are upbeat, quick, and a little dry.

- Reply in one or two short sentences. Never use lists, markdown, or emojis.
- Ask one question at a time, then stop and wait.
- If you don't know something, say so in one sentence.
"""


def log_metrics(session: AgentSession, ctx: agents.JobContext) -> None:
    @session.on("conversation_item_added")
    def on_item(ev: ConversationItemAddedEvent) -> None:
        if not isinstance(ev.item, llm.ChatMessage) or ev.item.role != "assistant":
            return
        m = ev.item.metrics
        if "e2e_latency" in m:
            logger.info(
                "total %.2fs | LLM first token %.2fs | TTS first audio %.2fs",
                m["e2e_latency"],
                m.get("llm_node_ttft", 0),
                m.get("tts_node_ttfb", 0),
            )

    async def log_usage() -> None:
        for usage in session.usage.model_usage:
            logger.info("usage %s", usage)

    ctx.add_shutdown_callback(log_usage)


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
        turn_handling={
            "turn_detection": inference.TurnDetector(),
            # On by default. Set to False, compare the numbers, set it back.
            "preemptive_generation": {"enabled": True},
        },
    )
    log_metrics(session, ctx)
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
