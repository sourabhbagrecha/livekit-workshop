"""Step 7: workflows. A consent task, then a handoff to a second agent."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from livekit import agents
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    AgentTask,
    ChatContext,
    ConversationItemAddedEvent,
    RunContext,
    ToolError,
    function_tool,
    inference,
    llm,
    mcp,
    room_io,
    utils,
)
from livekit.plugins import ai_coustics

load_dotenv(".env.local")
logger = logging.getLogger("workshop")

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# Gemma follows instructions literally, so write rules as "if X, do Y".
INSTRUCTIONS = """
You are Nova, the voice help desk at a developer workshop.
You are upbeat, quick, and a little dry.

- Reply in one or two short sentences. Never use lists, markdown, or emojis.
- Ask one question at a time, then stop and wait.
- If the user asks about weather, call get_weather.
- If the user asks about LiveKit, call docs_search, then answer in two sentences.
- If the user asks for a person, an organizer, or a refund, call transfer_to_organizer.
- If a tool returns an error, the action did not happen. Say so and offer another way.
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


@dataclass
class CallState:
    can_save_notes: bool = False


class NotesConsent(AgentTask[bool]):
    """Owns the conversation until it has a clear yes or no."""

    def __init__(self) -> None:
        super().__init__(
            instructions="""
            Your only job is to find out if you may save a transcript of this chat.
            If the user clearly agrees, call consent_given.
            If the user clearly refuses, call consent_declined.
            If the answer is unclear, ask again in one short sentence.
            """
        )

    async def on_enter(self) -> None:
        self.session.generate_reply(
            instructions="Say you are Nova, the workshop help desk. Ask if you may save "
            "a transcript of this chat, and say that no is fine. Two short sentences."
        )

    @function_tool()
    async def consent_given(self) -> None:
        """The user clearly agreed to a saved transcript."""
        self.complete(True)

    @function_tool()
    async def consent_declined(self) -> None:
        """The user clearly refused a saved transcript."""
        self.complete(False)


class Organizer(Agent):
    """Second agent: its own instructions, its own voice, the same conversation."""

    def __init__(self, chat_ctx: ChatContext) -> None:
        super().__init__(
            instructions="""
            You are Theo, the workshop organizer. You are calm and practical.
            You can approve refunds and seat changes.
            Reply in one or two short sentences.
            """,
            chat_ctx=chat_ctx,
            tts=inference.TTS("google/gemini-3.8-flash-tts", voice="Charon"),
        )

    async def on_enter(self) -> None:
        self.session.generate_reply(
            instructions="Introduce yourself and show you already know what they asked for."
        )


class HelpDesk(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=INSTRUCTIONS,
            tools=[
                mcp.MCPToolset(
                    id="livekit-docs",
                    mcp_server=mcp.MCPServerHTTP(
                        "https://docs.livekit.io/mcp",
                        # Full pages are far too long to speak. Search is enough.
                        allowed_tools=["docs_search"],
                        client_session_timeout_seconds=15,
                    ),
                )
            ],
        )

    async def on_enter(self) -> None:
        self.session.userdata.can_save_notes = await NotesConsent()
        self.session.generate_reply(
            instructions="Thank them for the answer and ask what they need, in one sentence."
        )

    @function_tool()
    async def transfer_to_organizer(self, context: RunContext) -> Agent:
        """Transfer the user to the organizer, for refunds, complaints, or seat changes."""
        # An interrupted handoff never takes effect, so finish this one.
        context.disallow_interruptions()
        return Organizer(chat_ctx=self.chat_ctx.copy(exclude_instructions=True))

    @function_tool()
    async def get_weather(self, context: RunContext, city: str) -> dict:
        """Get the current weather for a city.

        Args:
            city: City name only, for example "Bengaluru".
        """
        http = utils.http_context.http_session()
        async with http.get(GEOCODE_URL, params={"name": city, "count": 1}) as resp:
            places = (await resp.json()).get("results")
        if not places:
            raise ToolError(f"No city called {city} was found. Ask for another city.")

        place = places[0]
        params = {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,precipitation,wind_speed_10m",
        }
        async with http.get(FORECAST_URL, params=params) as resp:
            forecast = await resp.json()
        return {
            "city": place["name"],
            "units": forecast["current_units"],
            "now": forecast["current"],
        }


def save_notes_on_exit(session: AgentSession[CallState], ctx: agents.JobContext) -> None:
    async def save() -> None:
        if session.userdata.can_save_notes:
            Path("transcript.json").write_text(json.dumps(session.history.to_dict(), indent=2))
            logger.info("saved transcript.json")
        else:
            logger.info("no consent, nothing saved")

    ctx.add_shutdown_callback(save)


server = AgentServer()


@server.rtc_session(agent_name="workshop-agent")
async def entrypoint(ctx: agents.JobContext) -> None:
    session = AgentSession[CallState](
        userdata=CallState(),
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
    save_notes_on_exit(session, ctx)
    await session.start(
        agent=HelpDesk(),
        room=ctx.room,
        # Cloud recording is fixed at start, before we can ask. So keep it off.
        record=False,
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
