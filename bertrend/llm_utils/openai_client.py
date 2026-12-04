#  Copyright (c) 2024-2026, RTE (https://www.rte-france.com)
#  See AUTHORS.txt
#  SPDX-License-Identifier: MPL-2.0
#  This file is part of BERTrend.

import asyncio
import os
import queue
import re
import threading
import weakref
from collections.abc import Coroutine, Iterator
from enum import Enum
from typing import Any, TypeVar

import httpx2
from agents import (
    Agent,
    Model,
    ModelSettings,
    OpenAIChatCompletionsModel,
    OpenAIResponsesModel,
    RunConfig,
    Runner,
    set_tracing_disabled,
)
from loguru import logger
from openai import AsyncOpenAI, Timeout
from openai.types.responses import ResponseTextDeltaEvent
from pydantic import BaseModel

# Note: .env is loaded in bertrend/__init__.py which is imported before this module

# Never export run data (prompts, outputs) to OpenAI's tracing backend.
set_tracing_disabled(True)
RUN_CONFIG = RunConfig(tracing_disabled=True)

MAX_ATTEMPTS = 3
TIMEOUT = 60.0
# Per-attempt timeout (seconds) for a single structured-output (parse) call.
# Generous enough for reasoning models, but bounded so that a stalled
# connection can never hang the worker (and therefore the whole queue).
PARSE_TIMEOUT = float(os.getenv("OPENAI_PARSE_TIMEOUT", 180.0))

# HTTP connection-pool bounds for the OpenAI client. A bounded pool with a short
# keep-alive expiry ensures idle keep-alive sockets are actively reaped instead
# of piling up in CLOSE-WAIT in long-running workers.
OPENAI_MAX_CONNECTIONS = int(os.getenv("OPENAI_MAX_CONNECTIONS", 20))
OPENAI_MAX_KEEPALIVE_CONNECTIONS = int(
    os.getenv("OPENAI_MAX_KEEPALIVE_CONNECTIONS", 10)
)
OPENAI_KEEPALIVE_EXPIRY = float(os.getenv("OPENAI_KEEPALIVE_EXPIRY", 30.0))

DEFAULT_TEMPERATURE = 0.1
DEFAULT_MODEL = "gpt-5.6-luna"
# Reasoning effort applied to GPT-5-family models (low keeps latency/cost down;
# bump to "medium"/"high" via OPENAI_REASONING_EFFORT if deeper reasoning is needed).
# Individual LLM tasks can override this per call via parse(reasoning_effort=...),
# or via a per-task env var OPENAI_REASONING_EFFORT_<TASK> (see resolve_reasoning_effort).
VALID_REASONING_EFFORTS = {"minimal", "low", "medium", "high"}
DEFAULT_REASONING_EFFORT = os.getenv("OPENAI_REASONING_EFFORT", "low")

# LLM task identifiers used to resolve a per-task reasoning effort from the
# environment variable OPENAI_REASONING_EFFORT_<TASK> (task name upper-cased).
REASONING_TASK_TOPIC_DESCRIPTION = "topic_description"
REASONING_TASK_SIGNAL_ANALYSIS = "signal_analysis"

# Prefix of the string returned by generate() when the LLM call fails.
GENERATION_ERROR_PREFIX = "OpenAI API fatal error:"

# generate()/parse() keyword arguments mapped onto ModelSettings fields. Any other
# keyword argument is forwarded verbatim to the underlying API via ``extra_args``.
_MODEL_SETTINGS_KWARGS = {
    "temperature",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "max_tokens",
    "reasoning",
    "verbosity",
    "metadata",
    "store",
    "timeout",
}
# OpenAI API spellings of the output-token limit, all mapped onto ``max_tokens``.
_MAX_TOKENS_ALIASES = ("max_output_tokens", "max_completion_tokens")

T = TypeVar("T")


def resolve_reasoning_effort(
    task: str | None = None, override: str | None = None
) -> str | None:
    """Resolve the GPT-5 reasoning effort for a given LLM task.

    Resolution order (first match wins):
      1. an explicit ``override`` passed by the caller;
      2. a per-task env var ``OPENAI_REASONING_EFFORT_<TASK>`` (task upper-cased,
         e.g. ``OPENAI_REASONING_EFFORT_SIGNAL_ANALYSIS``);
      3. the global default ``DEFAULT_REASONING_EFFORT`` (env
         ``OPENAI_REASONING_EFFORT``, "low").

    The returned value is validated downstream by ``OpenAI_Client.parse``.
    """
    if override:
        return override
    if task:
        value = os.getenv(f"OPENAI_REASONING_EFFORT_{task.upper()}")
        if value:
            return value
    return DEFAULT_REASONING_EFFORT


class APIType(Enum):
    """Allow choosing between completions and responses API from OpenAI"""

    # NB. Preferred: RESPONSES
    COMPLETIONS = "completions"
    RESPONSES = "responses"


class _BackgroundLoop:
    """Process-wide event loop, running in a daemon thread, for all LLM calls.

    The Agents SDK is asynchronous while BERTrend calls LLMs from synchronous code
    (Streamlit, queue worker threads, notebooks). Every call is submitted to this
    single long-lived loop instead of a throwaway loop per call: async HTTP
    connections are bound to the loop that opened them, so a fresh loop per call
    orphans them (they pile up in CLOSE-WAIT). With one persistent loop, each
    client's connection pool is reused across calls and closed cleanly.
    """

    _lock = threading.Lock()
    _loop: asyncio.AbstractEventLoop | None = None
    _thread: threading.Thread | None = None
    _pid: int | None = None

    @classmethod
    def get(cls) -> asyncio.AbstractEventLoop:
        with cls._lock:
            # Threads do not survive fork(): start a new loop in a child process.
            if (
                cls._loop is None
                or cls._pid != os.getpid()
                or not cls._thread.is_alive()
            ):
                loop = asyncio.new_event_loop()
                thread = threading.Thread(
                    target=loop.run_forever, name="bertrend-llm-loop", daemon=True
                )
                thread.start()
                cls._loop, cls._thread, cls._pid = loop, thread, os.getpid()
            return cls._loop

    @classmethod
    def is_running(cls) -> bool:
        return (
            cls._loop is not None
            and cls._pid == os.getpid()
            and cls._thread is not None
            and cls._thread.is_alive()
        )

    @classmethod
    def in_loop_thread(cls) -> bool:
        return cls._thread is not None and threading.current_thread() is cls._thread

    @classmethod
    def run(cls, coro: Coroutine[Any, Any, T]) -> T:
        """Run ``coro`` on the background loop and block until it completes."""
        if cls.in_loop_thread():
            coro.close()
            raise RuntimeError(
                "Synchronous OpenAI_Client calls cannot be made from the LLM event loop"
            )
        return asyncio.run_coroutine_threadsafe(coro, cls.get()).result()

    @classmethod
    def _reset_after_fork(cls) -> None:
        cls._lock = threading.Lock()
        cls._loop = cls._thread = cls._pid = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_BackgroundLoop._reset_after_fork)


def _close_async_client(async_client: AsyncOpenAI) -> None:
    """Close an AsyncOpenAI client (and its connection pool) on the LLM loop."""
    if not _BackgroundLoop.is_running() or _BackgroundLoop.in_loop_thread():
        return
    try:
        future = asyncio.run_coroutine_threadsafe(
            async_client.close(), _BackgroundLoop.get()
        )
        future.result(timeout=10)
    except Exception as e:  # pragma: no cover - best-effort cleanup
        logger.debug(f"Error closing OpenAI client: {e}")


class OpenAI_Client:
    """
    Generic client for OpenAI-compatible LLM APIs, built on the OpenAI Agents SDK.

    This class provides a synchronous interface for text generation and structured
    outputs. Each call runs a single-turn agent (``agents.Runner``) on a
    process-wide background event loop, through a model bound to this client's
    ``AsyncOpenAI`` instance (and therefore to its bounded connection pool).

    Notes
    -----
    The API key and the BASE_URL must be set using environment variables OPENAI_API_KEY and
    OPENAI_BASE_URL respectively. The base_url should only be set for Azure or local deployments (such as LiteLLM)..
    """

    def __init__(
        self,
        api_key: str = None,
        base_url: str = None,
        model: str = None,
        temperature: float = DEFAULT_TEMPERATURE,
        api_type: APIType = APIType.RESPONSES,
    ):
        """
        Initialize the OpenAI client.

        Parameters
        ----------
        api_key : str, optional
            OpenAI API key. If None, will try to get from OPENAI_API_KEY environment variable.
        base_url : str, optional
            API base_url URL (LiteLLM and openAI compatible deployments). If None, will try to get from OPENAI_BASE_URL environment variable.
        model : str, optional
            Name of the model to use. If None, will try to get from OPENAI_DEFAULT_MODEL environment variable.
        temperature : float, default=DEFAULT_TEMPERATURE
            Temperature parameter for controlling randomness in generation.
        api_type : APIType, default=APIType.RESPONSES
            OpenAI API used by the agent model: Responses or Chat Completions.

        Raises
        ------
        EnvironmentError
            If api_key is None and OPENAI_API_KEY environment variable is not set.
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            logger.error(
                "WARNING: OPENAI_API_KEY environment variable not found. Please set it before using OpenAI services."
            )
            raise EnvironmentError("OPENAI_API_KEY environment variable not found.")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL")) or None

        # A single async client per OpenAI_Client, with a bounded connection pool
        # and a short keep-alive expiry so idle sockets are reaped rather than
        # accumulating. Close it with close() (or use the client as a context
        # manager); it is also closed when the OpenAI_Client is garbage collected.
        self.async_client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=Timeout(TIMEOUT, connect=10.0),
            max_retries=MAX_ATTEMPTS,
            http_client=httpx2.AsyncClient(
                limits=httpx2.Limits(
                    max_connections=OPENAI_MAX_CONNECTIONS,
                    max_keepalive_connections=OPENAI_MAX_KEEPALIVE_CONNECTIONS,
                    keepalive_expiry=OPENAI_KEEPALIVE_EXPIRY,
                ),
            ),
        )
        self._finalizer = weakref.finalize(self, _close_async_client, self.async_client)
        self.model = model or os.getenv("OPENAI_DEFAULT_MODEL") or DEFAULT_MODEL
        self.temperature = temperature if not test_gpt5_version(self.model) else 1
        self.api_type = api_type

    def close(self) -> None:
        """Close the underlying HTTP client and release pooled connections."""
        self._finalizer()

    def __enter__(self) -> "OpenAI_Client":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def agent_model(self, model: str | None = None) -> Model:
        """Agents SDK model bound to this client's ``AsyncOpenAI`` instance."""
        model = model or self.model
        if self.api_type == APIType.COMPLETIONS:
            return OpenAIChatCompletionsModel(
                model=model, openai_client=self.async_client
            )
        return OpenAIResponsesModel(model=model, openai_client=self.async_client)

    def _build_agent(
        self,
        kwargs: dict,
        output_type: type[BaseModel] | None = None,
        reasoning_effort: str | None = None,
    ) -> Agent:
        """Build a single-turn agent from generate()/parse() keyword arguments."""
        kwargs = dict(kwargs)
        model = kwargs.pop("model", None) or self.model
        is_gpt5 = test_gpt5_version(model)

        settings = {
            key: kwargs.pop(key)
            for key in list(kwargs)
            if key in _MODEL_SETTINGS_KWARGS
        }
        for alias in _MAX_TOKENS_ALIASES:
            if alias in kwargs:
                settings.setdefault("max_tokens", kwargs.pop(alias))

        # Reasoning models (GPT-5 family) only accept their default temperature.
        if is_gpt5:
            settings.pop("temperature", None)
        else:
            settings.setdefault("temperature", self.temperature)

        effort = kwargs.pop("reasoning_effort", None) or reasoning_effort
        if effort and is_gpt5:
            settings["reasoning"] = {"effort": effort}

        if kwargs:
            settings["extra_args"] = kwargs

        return Agent(
            name="bertrend_llm",
            model=self.agent_model(model),
            model_settings=ModelSettings(**settings),
            output_type=output_type,
        )

    async def _run(self, agent: Agent, messages: list[dict]) -> Any:
        result = await Runner.run(
            agent, input=messages, max_turns=1, run_config=RUN_CONFIG
        )
        return result.final_output

    def generate(
        self,
        user_prompt,
        system_prompt=None,
        **kwargs,
    ) -> Iterator[str] | str:
        """
        Call OpenAI model for text generation.

        Parameters
        ----------
        user_prompt : str
            Prompt to send to the model with role=user.
        system_prompt : str, optional
            Prompt to send to the model with role=system.
        **kwargs : dict
            Additional arguments: ``model``, ``stream``, ``reasoning_effort``, model
            settings (``temperature``, ``max_tokens``, ``timeout``...) and any other
            argument accepted by the OpenAI API.

        Returns
        -------
        str or Iterator[str]
            Model response as text, or an iterator over text deltas if stream=True is passed in kwargs.
        """
        # Transform messages into OpenAI API compatible format
        messages = [{"role": "user", "content": user_prompt}]
        # Add a system prompt if one is provided
        if system_prompt:
            messages.insert(0, {"role": "system", "content": system_prompt})

        return self.generate_from_history(messages, **kwargs)

    def generate_from_history(
        self,
        messages: list[dict],
        **kwargs,
    ) -> Iterator[str] | str:
        """
        Call OpenAI model for text generation using a conversation history.

        Parameters
        ----------
        messages : list[dict]
            List of message dictionaries in OpenAI format.
            Each message should have 'role' and 'content' keys.
        **kwargs : dict
            Additional arguments, see ``generate``.

        Returns
        -------
        str or Iterator[str]
            Model response as text, or an iterator over text deltas if stream=True is passed in kwargs.
            On error, a string starting with ``GENERATION_ERROR_PREFIX`` is returned.
        """
        stream = kwargs.pop("stream", False)
        try:
            agent = self._build_agent(kwargs)
            if stream:
                return self._stream(agent, messages)
            answer = _BackgroundLoop.run(self._run(agent, messages))
            logger.debug(f"API returned: {answer}")
            return answer if isinstance(answer, str) else str(answer)
            # Details of errors available here: https://platform.openai.com/docs/guides/error-codes/api-errors
        except Exception as e:
            msg = f"{GENERATION_ERROR_PREFIX} {e}"
            logger.error(msg)
            return msg

    def _stream(self, agent: Agent, messages: list[dict]) -> Iterator[str]:
        """Yield the text deltas of a streamed agent run."""
        deltas: queue.Queue = queue.Queue()
        done = object()

        async def produce():
            try:
                result = Runner.run_streamed(
                    agent, input=messages, max_turns=1, run_config=RUN_CONFIG
                )
                async for event in result.stream_events():
                    if event.type == "raw_response_event" and isinstance(
                        event.data, ResponseTextDeltaEvent
                    ):
                        deltas.put(event.data.delta)
            except Exception as e:
                deltas.put(e)
            finally:
                deltas.put(done)

        future = asyncio.run_coroutine_threadsafe(produce(), _BackgroundLoop.get())
        try:
            while (item := deltas.get()) is not done:
                if isinstance(item, Exception):
                    msg = f"{GENERATION_ERROR_PREFIX} {item}"
                    logger.error(msg)
                    yield msg
                else:
                    yield item
        finally:
            # Stop the run if the consumer stops iterating early.
            future.cancel()

    def parse(
        self,
        user_prompt: str,
        system_prompt: str = None,
        response_format: type[BaseModel] = None,
        reasoning_effort: str | None = None,
        **kwargs,
    ) -> BaseModel | None:
        """Call OpenAI model for generation with structured output.

        Runs a single-turn agent whose ``output_type`` is ``response_format``.
        Errors are raised (unlike ``generate``, which returns an error string).

        Parameters
        ----------
        reasoning_effort : str, optional
            Reasoning effort for GPT-5-family models: one of "minimal", "low",
            "medium", "high". Lets each LLM task pick its own level (e.g. a light
            "low" for topic descriptions, a higher level for in-depth analysis).
            Defaults to DEFAULT_REASONING_EFFORT (env OPENAI_REASONING_EFFORT,
            "low"). Ignored for non-GPT-5 models.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        # No schema requested: fall back to a plain text generation.
        if response_format is None:
            return self.generate_from_history(messages, **kwargs)

        # Bound each model call so that a stalled connection can never hang the worker.
        kwargs.setdefault("timeout", PARSE_TIMEOUT)

        effort = reasoning_effort or DEFAULT_REASONING_EFFORT
        if effort not in VALID_REASONING_EFFORTS:
            logger.warning(
                f"Invalid reasoning_effort '{effort}'; falling back to "
                f"'{DEFAULT_REASONING_EFFORT}'. Valid values: {sorted(VALID_REASONING_EFFORTS)}"
            )
            effort = DEFAULT_REASONING_EFFORT

        agent = self._build_agent(
            kwargs, output_type=response_format, reasoning_effort=effort
        )
        return _BackgroundLoop.run(self._run(agent, messages))


def test_gpt5_version(version_string):
    # Regular expression to match "gpt-" followed by a number (integer or float)
    pattern = r"^gpt-(\d+(\.\d+)?).*$"  # Matches numbers like 4, 4.1, 5, 10.0
    match = re.match(pattern, version_string)

    if match:
        # Extract the version number as a float
        version_number = float(match.group(1))
        if version_number >= 5:
            return True
    return False
