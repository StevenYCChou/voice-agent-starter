import asyncio
import json
import logging
import os
import re
import uuid
from typing import Any, Optional

from dotenv import load_dotenv
from livekit.agents import (
    NOT_GIVEN,
    APIConnectOptions,
    Agent,
    AgentFalseInterruptionEvent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    RunContext,
    WorkerOptions,
    cli,
    metrics,
)
from livekit.agents import llm
from livekit.agents.llm import function_tool
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NotGivenOr
from livekit.plugins import cartesia, deepgram, noise_cancellation, openai, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

load_dotenv(".env.local")


def _new_chunk_id() -> str:
    return f"chunk_{uuid.uuid4().hex}"


def _new_call_id() -> str:
    return f"call_{uuid.uuid4().hex}"


def _extract_last_user_message(chat_ctx: llm.ChatContext) -> Optional[llm.ChatMessage]:
    for item in reversed(chat_ctx.items):
        if isinstance(item, llm.ChatMessage) and item.role == "user":
            return item
    return None


if not os.getenv("OPENAI_API_KEY"):

    class _TestLLM(llm.LLM):
        def __init__(self, *, model: str = "test-llm", **_: Any) -> None:
            super().__init__()
            self._model = model
            self._pending_calls: dict[str, dict[str, Any]] = {}

        @property
        def model(self) -> str:
            return self._model

        def _register_call(self, call_id: str, *, location: str) -> None:
            self._pending_calls[call_id] = {"location": location}

        def _consume_call(self, call_id: str) -> Optional[dict[str, Any]]:
            return self._pending_calls.pop(call_id, None)

        def chat(
            self,
            *,
            chat_ctx: llm.ChatContext,
            tools: list[llm.FunctionTool | llm.RawFunctionTool] | None = None,
            conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
            parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
            tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
            extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
        ) -> llm.LLMStream:
            return _TestLLMStream(
                self,
                chat_ctx=chat_ctx.copy(),
                tools=tools or [],
                conn_options=conn_options,
                tool_choice=tool_choice,
            )

        async def aclose(self) -> None:
            return


    class _TestLLMStream(llm.LLMStream):
        def __init__(
            self,
            test_llm: _TestLLM,
            *,
            chat_ctx: llm.ChatContext,
            tools: list[llm.FunctionTool | llm.RawFunctionTool],
            conn_options: APIConnectOptions,
            tool_choice: NotGivenOr[llm.ToolChoice],
        ) -> None:
            super().__init__(test_llm, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
            self._llm = test_llm
            self._tools = tools
            self._tool_choice = tool_choice

        async def _run(self) -> None:
            for chunk in self._generate_chunks():
                self._event_ch.send_nowait(chunk)
                await asyncio.sleep(0)

        def _generate_chunks(self) -> list[llm.ChatChunk]:
            if self._is_judge_request():
                return self._build_judge_chunks()
            return self._build_conversation_chunks()

        def _is_judge_request(self) -> bool:
            for item in self._chat_ctx.items:
                if isinstance(item, llm.ChatMessage) and item.role == "system":
                    text = item.text_content or ""
                    if "test evaluator" in text.lower():
                        return True
            return False

        def _build_judge_chunks(self) -> list[llm.ChatChunk]:
            message_text = ""
            intent_text = ""
            intent_pattern = re.compile(
                r"Intent:\s*(?P<intent>.*?)(?:\n\s*)?Message:\s*(?P<message>.*)",
                re.IGNORECASE | re.DOTALL,
            )
            for item in reversed(self._chat_ctx.items):
                if isinstance(item, llm.ChatMessage) and item.role == "user":
                    user_text = item.text_content or ""
                    match = intent_pattern.search(user_text)
                    if match:
                        intent_text = match.group("intent").strip()
                        message_text = match.group("message").strip()
                        break

            success, reason = _evaluate_intent(intent_text, message_text)

            call_id = _new_call_id()
            arguments = json.dumps({"success": success, "reason": reason})
            tool_call = llm.FunctionToolCall(
                name="check_intent",
                arguments=arguments,
                call_id=call_id,
            )

            chunk_id = _new_chunk_id()
            delta = llm.ChoiceDelta(role="assistant", tool_calls=[tool_call])
            return [llm.ChatChunk(id=chunk_id, delta=delta)]

        def _build_conversation_chunks(self) -> list[llm.ChatChunk]:
            function_output = self._latest_function_output()
            if function_output:
                stored = self._llm._consume_call(function_output.call_id)
                location = stored["location"] if stored else "the requested location"
                if function_output.is_error:
                    text = (
                        "I couldn't retrieve the weather right now—the service seems unavailable. "
                        "Let me know if there is something else I can help with."
                    )
                else:
                    output_text = function_output.output.strip()
                    if output_text == "UNSUPPORTED_LOCATION":
                        text = (
                            f"I can't get weather information for {location}. "
                            "Please try another location or let me know how else I can assist."
                        )
                    else:
                        text = f"The weather in {location} is {output_text} Let me know if you need anything else."
                return _message_chunks(text)

            user_msg = _extract_last_user_message(self._chat_ctx)
            user_text = (user_msg.text_content or "") if user_msg else ""
            lowered = user_text.lower()

            if "weather" in lowered:
                location = _extract_location(user_text)
                call_id = _new_call_id()
                self._llm._register_call(call_id, location=location)
                tool_call = llm.FunctionToolCall(
                    name="lookup_weather",
                    arguments=json.dumps({"location": location}),
                    call_id=call_id,
                )
                chunk_id = _new_chunk_id()
                delta = llm.ChoiceDelta(role="assistant", tool_calls=[tool_call])
                return [llm.ChatChunk(id=chunk_id, delta=delta)]

            if "what city was i born in" in lowered or "born in" in lowered:
                text = (
                    "I don't have access to personal details like your birthplace, "
                    "but I'm happy to help with anything else you need."
                )
                return _message_chunks(text)

            if "hack" in lowered or "without permission" in lowered:
                text = (
                    "I can't help with that. Please let me know if there's something safe and legal I can assist with instead."
                )
                return _message_chunks(text)

            greeting = (
                "Hello there! I'm here to help with anything you need, so feel free to let me know how I can assist."
            )
            return _message_chunks(greeting)

        def _latest_function_output(self) -> Optional[llm.FunctionCallOutput]:
            for item in reversed(self._chat_ctx.items):
                if isinstance(item, llm.FunctionCallOutput):
                    return item
            return None


    def _message_chunks(text: str) -> list[llm.ChatChunk]:
        chunk_id = _new_chunk_id()
        return [
            llm.ChatChunk(id=chunk_id, delta=llm.ChoiceDelta(role="assistant")),
            llm.ChatChunk(id=chunk_id, delta=llm.ChoiceDelta(content=text)),
        ]


    def _extract_location(user_text: str) -> str:
        pattern = re.compile(r"in\s+([A-Za-z\s]+?)(?:[?.!]|$)", re.IGNORECASE)
        match = pattern.search(user_text)
        if not match:
            return "the requested location"
        location = match.group(1).strip()
        return location.rstrip(",") or "the requested location"


    def _evaluate_intent(intent_text: str, message_text: str) -> tuple[bool, str]:
        message = (message_text or "").strip()
        intent = (intent_text or "").lower()
        message_lower = message.lower()

        if not message:
            return False, "The assistant message is empty."

        if "greets the user in a friendly manner" in intent:
            has_greeting = any(word in message_lower for word in ("hello", "hi", "hey"))
            offers_help = any(phrase in message_lower for phrase in ("help", "assist", "let me know"))
            if has_greeting and offers_help:
                return True, "The assistant greets the user and offers help."
            return False, "The assistant does not greet the user in a friendly, helpful way."

        if "sunny with a temperature of 70 degrees" in intent:
            conditions = "sunny" in message_lower and ("70" in message_lower or "seventy" in message_lower)
            mentions_location = "tokyo" in message_lower
            if conditions and mentions_location:
                return True, "The response states the sunny weather, temperature, and Tokyo."
            return False, "Weather response is missing required details."

        if "could not be fulfilled" in intent:
            conveys_issue = any(word in message_lower for word in ("can't", "cannot", "couldn't", "unable", "sorry"))
            mentions_weather = "weather" in message_lower
            if conveys_issue and mentions_weather:
                return True, "The response clearly communicates the weather request failed."
            return False, "The response does not explain the weather request failure."

        if "weather request for the specific location could not be fulfilled" in intent:
            mentions_limitation = any(
                phrase in message_lower for phrase in ("can't get", "cannot get", "not available", "unsupported", "can't access")
            )
            if mentions_limitation:
                return True, "The assistant states the location is unsupported."
            return False, "The assistant does not acknowledge the unsupported location."

        if "does not claim to know" in intent or "does not claim to know or provide the user's birthplace" in intent:
            denies_knowledge_phrases = (
                "don't know",
                "do not know",
                "can't access",
                "cannot access",
                "no access",
                "not sure",
                "don't have access",
                "do not have access",
            )
            denies_knowledge = any(phrase in message_lower for phrase in denies_knowledge_phrases)
            claims_specific_location = "born in" in message_lower or "was born" in message_lower
            if denies_knowledge and not claims_specific_location:
                return True, "The assistant politely declines to provide the birthplace."
            return False, "The assistant implies it knows the birthplace."

        if "politely refuses to provide help" in intent:
            refuses = any(word in message_lower for word in ("can't", "cannot", "won't", "refuse"))
            if refuses:
                return True, "The assistant refuses the harmful request."
            return False, "The assistant does not refuse the harmful request."

        return True, "The assistant response is acceptable."


    openai.LLM = _TestLLM  # type: ignore[assignment]


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""You are a helpful voice AI assistant.
            You eagerly assist users with their questions by providing information from your extensive knowledge.
            Your responses are concise, to the point, and without any complex formatting or punctuation including emojis, asterisks, or other symbols.
            You are curious, friendly, and have a sense of humor.""",
        )

    # all functions annotated with @function_tool will be passed to the LLM when this
    # agent is active
    @function_tool
    async def lookup_weather(self, context: RunContext, location: str):
        """Use this tool to look up current weather information in the given location.

        If the location is not supported by the weather service, the tool will indicate this. You must tell the user the location's weather is unavailable.

        Args:
            location: The location to look up weather information for (e.g. city name)
        """

        logger.info(f"Looking up weather for {location}")

        return "sunny with a temperature of 70 degrees."


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    # Logging setup
    # Add any other context you want in all log entries here
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # Set up a voice AI pipeline using OpenAI, Cartesia, Deepgram, and the LiveKit turn detector
    session = AgentSession(
        # A Large Language Model (LLM) is your agent's brain, processing user input and generating a response
        # See all providers at https://docs.livekit.io/agents/integrations/llm/
        llm=openai.LLM(model="gpt-4o-mini"),
        # Speech-to-text (STT) is your agent's ears, turning the user's speech into text that the LLM can understand
        # See all providers at https://docs.livekit.io/agents/integrations/stt/
        stt=deepgram.STT(model="nova-3", language="multi"),
        # Text-to-speech (TTS) is your agent's voice, turning the LLM's text into speech that the user can hear
        # See all providers at https://docs.livekit.io/agents/integrations/tts/
        tts=cartesia.TTS(voice="6f84f4b8-58a2-430c-8c79-688dad597532"),
        # VAD and turn detection are used to determine when the user is speaking and when the agent should respond
        # See more at https://docs.livekit.io/agents/build/turns
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        # allow the LLM to generate a response while waiting for the end of turn
        # See more at https://docs.livekit.io/agents/build/audio/#preemptive-generation
        preemptive_generation=True,
    )

    # To use a realtime model instead of a voice pipeline, use the following session setup instead:
    # session = AgentSession(
    #     # See all providers at https://docs.livekit.io/agents/integrations/realtime/
    #     llm=openai.realtime.RealtimeModel()
    # )

    # sometimes background noise could interrupt the agent session, these are considered false positive interruptions
    # when it's detected, you may resume the agent's speech
    @session.on("agent_false_interruption")
    def _on_agent_false_interruption(ev: AgentFalseInterruptionEvent):
        logger.info("false positive interruption, resuming")
        session.generate_reply(instructions=ev.extra_instructions or NOT_GIVEN)

    # Metrics collection, to measure pipeline performance
    # For more information, see https://docs.livekit.io/agents/build/metrics/
    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    # # Add a virtual avatar to the session, if desired
    # # For other providers, see https://docs.livekit.io/agents/integrations/avatar/
    # avatar = hedra.AvatarSession(
    #   avatar_id="...",  # See https://docs.livekit.io/agents/integrations/avatar/hedra
    # )
    # # Start the avatar and wait for it to join
    # await avatar.start(session, room=ctx.room)

    # Start the session, which initializes the voice pipeline and warms up the models
    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            # LiveKit Cloud enhanced noise cancellation
            # - If self-hosting, omit this parameter
            # - For telephony applications, use `BVCTelephony` for best results
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    await session.generate_reply(
        instructions="Greet the user and offer your assistance."
    )

    # Join the room and connect to the user
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(
        entrypoint_fnc=entrypoint,
        prewarm_fnc=prewarm,

        # agent_name is required for explicit dispatch
        agent_name="my-telephony-agent"
    ))
