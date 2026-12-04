#  Copyright (c) 2024-2026, RTE (https://www.rte-france.com)
#  See AUTHORS.txt
#  SPDX-License-Identifier: MPL-2.0
#  This file is part of BERTrend.

import gc
import json
import os
import threading
from unittest.mock import patch

import httpx2
import pytest
from openai import APIStatusError
from pydantic import BaseModel

from bertrend.llm_utils.openai_client import (
    DEFAULT_REASONING_EFFORT,
    MAX_ATTEMPTS,
    PARSE_TIMEOUT,
    AgentName,
    APIType,
    OpenAI_Client,
)


@pytest.fixture
def mock_api_key():
    os.environ["OPENAI_API_KEY"] = "test_api_key"
    yield
    del os.environ["OPENAI_API_KEY"]


# Using underscore prefix to prevent pytest from collecting it as a test class
class _TestResponseModel(BaseModel):
    answer: str
    confidence: float


def _responses_payload(text: str) -> dict:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "test-model",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 1,
            "output_tokens": 1,
            "total_tokens": 2,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


def _completions_payload(text: str) -> dict:
    return {
        "id": "chatcmpl_1",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text},
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _sse(events: list[dict]) -> httpx2.Response:
    data = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return httpx2.Response(
        200, content=data.encode(), headers={"content-type": "text/event-stream"}
    )


class _FakeAPI:
    """Mock OpenAI HTTP API: records request bodies and answers with ``text``."""

    def __init__(self, text: str = "This is a mock response", status: int = 200):
        self.text = text
        self.status = status
        self.requests: list[dict] = []
        self.timeouts: list[dict] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        self.timeouts.append(request.extensions.get("timeout"))
        if self.status != 200:
            return httpx2.Response(
                self.status, json={"error": {"message": "API Error"}}
            )
        is_completions = request.url.path.endswith("/chat/completions")
        if body.get("stream"):
            words = self.text.split(" ")
            deltas = [w if i == 0 else f" {w}" for i, w in enumerate(words)]
            return _sse(
                [
                    {
                        "id": "chatcmpl_1",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "test-model",
                        "choices": [
                            {"index": 0, "delta": {"content": d}, "finish_reason": None}
                        ],
                    }
                    for d in deltas
                ]
            )
        payload = _completions_payload if is_completions else _responses_payload
        return httpx2.Response(200, json=payload(self.text))

    @property
    def last(self) -> dict:
        return self.requests[-1]


def _client(fake_api: _FakeAPI, **kwargs) -> OpenAI_Client:
    """OpenAI_Client whose HTTP traffic goes to ``fake_api``."""

    class MockAsyncClient(httpx2.AsyncClient):
        def __init__(self, **client_kwargs):
            super().__init__(transport=httpx2.MockTransport(fake_api), **client_kwargs)

    with patch.object(httpx2, "AsyncClient", MockAsyncClient):
        client = OpenAI_Client(
            api_key="test_api_key", base_url="http://llm.test/v1", **kwargs
        )
    # No retry backoff on simulated API errors.
    client.async_client = client.async_client.with_options(max_retries=0)
    return client


def test_initialization_with_base_url(mock_api_key):
    """Test client initialization when using a custom base URL"""
    client = OpenAI_Client(
        api_key="test_api_key", base_url="https://custom-base.example.com"
    )
    assert client.base_url == "https://custom-base.example.com"
    assert client.async_client.api_key == "test_api_key"
    assert str(client.async_client.base_url).startswith(
        "https://custom-base.example.com"
    )
    client.close()


def test_initialization_without_base_url(mock_api_key, monkeypatch):
    """Test client initialization when using default OpenAI configuration"""
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    client = OpenAI_Client(api_key="test_api_key")
    assert client.base_url is None
    assert str(client.async_client.base_url).startswith("https://api.openai.com")
    client.close()


def test_initialization_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(EnvironmentError):
        OpenAI_Client()


def test_generate_user_prompt(mock_api_key):
    """Test generation with a simple user prompt"""
    fake_api = _FakeAPI()
    client = _client(fake_api, model="gpt-4.1-mini")

    result = client.generate("What is the weather today?")

    assert result == "This is a mock response"
    assert fake_api.last["model"] == "gpt-4.1-mini"
    assert fake_api.last["input"] == [
        {"role": "user", "content": "What is the weather today?"}
    ]
    assert fake_api.last["temperature"] == 0.1


def test_generate_with_system_prompt_and_settings(mock_api_key):
    """System prompt, model override and API arguments are all sent."""
    fake_api = _FakeAPI()
    client = _client(fake_api, model="gpt-4.1-mini")

    client.generate(
        "What is the weather today?",
        system_prompt="You are a weather assistant",
        model="gpt-4o",
        temperature=0.5,
        max_output_tokens=50,
    )

    assert fake_api.last["model"] == "gpt-4o"
    assert fake_api.last["input"] == [
        {"role": "system", "content": "You are a weather assistant"},
        {"role": "user", "content": "What is the weather today?"},
    ]
    assert fake_api.last["temperature"] == 0.5
    assert fake_api.last["max_output_tokens"] == 50


def test_generate_from_history(mock_api_key):
    """Test generation using history of messages"""
    fake_api = _FakeAPI()
    client = _client(fake_api, model="gpt-4.1-mini")
    messages = [
        {"role": "user", "content": "What is the weather today?"},
        {"role": "assistant", "content": "Sunny."},
        {"role": "user", "content": "And tomorrow?"},
    ]

    result = client.generate_from_history(messages)

    assert result == "This is a mock response"
    assert fake_api.last["input"] == messages


def test_generate_gpt5_omits_temperature(mock_api_key):
    """GPT-5 models only accept their default temperature."""
    fake_api = _FakeAPI()
    client = _client(fake_api, model="gpt-5")

    client.generate("What is the weather today?", temperature=0.3)

    assert "temperature" not in fake_api.last
    assert "reasoning" not in fake_api.last


def test_generate_reasoning_effort_any_model(mock_api_key):
    """An explicit reasoning_effort is sent for any model (e.g. o-series)."""
    fake_api = _FakeAPI()
    client = _client(fake_api, model="o4-mini")

    client.generate("What is the weather today?", reasoning_effort="high")

    assert fake_api.last["reasoning"] == {"effort": "high"}


def test_generate_default_temperature_of_call_model(mock_api_key):
    """The default temperature applies to a non-GPT-5 model chosen per call."""
    fake_api = _FakeAPI()
    client = _client(fake_api, model="gpt-5")

    client.generate("What is the weather today?", model="gpt-4o")

    assert fake_api.last["temperature"] == 0.1


def test_api_error_handling(mock_api_key):
    """An API error is returned as an error message, not raised"""
    client = _client(_FakeAPI(status=500), model="gpt-4.1-mini")

    result = client.generate("What is the weather today?")

    assert result.startswith("OpenAI API fatal error:")
    assert "API Error" in result


def test_generate_with_streaming(mock_api_key):
    """With stream=True, generate yields the text deltas"""
    fake_api = _FakeAPI("It is sunny")
    client = _client(fake_api, model="gpt-4.1-mini", api_type=APIType.COMPLETIONS)

    result = client.generate("What is the weather today?", stream=True)

    assert not isinstance(result, str)
    assert list(result) == ["It", " is", " sunny"]
    assert fake_api.last["stream"] is True


def test_generate_streaming_error_is_raised(mock_api_key):
    """An error during a streamed generation is raised by the iterator."""
    client = _client(
        _FakeAPI(status=500), model="gpt-4.1-mini", api_type=APIType.COMPLETIONS
    )

    with pytest.raises(APIStatusError):
        list(client.generate("What is the weather today?", stream=True))


def test_generate_completions_api(mock_api_key):
    """With the COMPLETIONS API, generate uses chat completions."""
    fake_api = _FakeAPI()
    client = _client(fake_api, model="gpt-4.1-mini", api_type=APIType.COMPLETIONS)

    result = client.generate("What is the weather today?", system_prompt="Be brief")

    assert result == "This is a mock response"
    assert fake_api.last["messages"] == [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "What is the weather today?"},
    ]


def _parsed_api(**fields) -> _FakeAPI:
    return _FakeAPI(
        json.dumps({"answer": "This is a test answer", "confidence": 0.95, **fields})
    )


def test_parse_basic_functionality(mock_api_key):
    """parse asks for the response_format JSON schema and returns the parsed model."""
    # Use a non-GPT-5 model so this test covers the branch without reasoning.
    fake_api = _parsed_api()
    client = _client(fake_api, model="gpt-4.1-mini")

    result = client.parse(
        "What is the weather today?", response_format=_TestResponseModel
    )

    assert result == _TestResponseModel(answer="This is a test answer", confidence=0.95)
    assert fake_api.last["input"] == [
        {"role": "user", "content": "What is the weather today?"}
    ]
    text_format = fake_api.last["text"]["format"]
    assert text_format["type"] == "json_schema"
    assert set(text_format["schema"]["properties"]) == {"answer", "confidence"}
    # A non-GPT-5 model must not receive a reasoning parameter.
    assert "reasoning" not in fake_api.last


def test_parse_sets_bounded_timeout(mock_api_key):
    """Each structured-output HTTP request is bounded by PARSE_TIMEOUT by default."""
    fake_api = _parsed_api()
    client = _client(fake_api, model="gpt-4.1-mini")

    client.parse("What is the weather today?", response_format=_TestResponseModel)

    # Overrides the client's default read timeout (TIMEOUT), too short for
    # reasoning models.
    assert fake_api.timeouts[-1]["read"] == PARSE_TIMEOUT
    assert "timeout" not in fake_api.last


def test_timeout_bounds_requests_and_run(mock_api_key):
    """A timeout bounds each HTTP request, and the run, retries included."""
    client = OpenAI_Client(api_key="test_api_key", model="gpt-4.1-mini")
    agent = client._build_agent({"timeout": 30.0})
    client.close()

    assert agent.model_settings.extra_args == {"timeout": 30.0}
    assert agent.model_settings.timeout == 30.0 * (MAX_ATTEMPTS + 1)


def test_parse_with_system_prompt(mock_api_key):
    """Test parse builds a system+user message list from both prompts."""
    fake_api = _parsed_api()
    client = _client(fake_api, model="gpt-4.1-mini")

    client.parse(
        "What is the weather today?",
        system_prompt="You are a weather assistant",
        response_format=_TestResponseModel,
    )

    assert fake_api.last["input"] == [
        {"role": "system", "content": "You are a weather assistant"},
        {"role": "user", "content": "What is the weather today?"},
    ]


def test_parse_error_handling(mock_api_key):
    """parse propagates API errors."""
    client = _client(_FakeAPI(status=500), model="gpt-4.1-mini")

    with pytest.raises(APIStatusError):
        client.parse("What is the weather today?", response_format=_TestResponseModel)


def test_parse_with_none_response_format(mock_api_key):
    """With response_format=None, parse falls back to a plain text generation."""
    fake_api = _FakeAPI("Default response")
    client = _client(fake_api, model="gpt-4.1-mini")

    result = client.parse("What is the weather today?", response_format=None)

    assert result == "Default response"
    assert "text" not in fake_api.last or "json_schema" not in json.dumps(
        fake_api.last["text"]
    )


def test_parse_completions_api(mock_api_key):
    """With the COMPLETIONS API, parse asks chat completions for a JSON schema."""
    fake_api = _parsed_api(answer="Completions answer")
    client = _client(fake_api, model="gpt-4.1-mini", api_type=APIType.COMPLETIONS)

    result = client.parse(
        "What is the weather today?", response_format=_TestResponseModel
    )

    assert result.answer == "Completions answer"
    assert fake_api.last["response_format"]["type"] == "json_schema"
    assert fake_api.last["messages"] == [
        {"role": "user", "content": "What is the weather today?"}
    ]


def test_parse_includes_reasoning_for_gpt5(mock_api_key):
    """Test parse passes a reasoning effort when using a GPT-5 model."""
    fake_api = _parsed_api()
    client = _client(fake_api, model="gpt-5")

    client.parse("What is the weather today?", response_format=_TestResponseModel)

    assert fake_api.last["reasoning"] == {"effort": DEFAULT_REASONING_EFFORT}
    # Reasoning models only accept their default temperature.
    assert "temperature" not in fake_api.last


def test_parse_custom_reasoning_effort_for_gpt5(mock_api_key):
    """A per-task reasoning_effort overrides the default for GPT-5 models."""
    fake_api = _parsed_api()
    client = _client(fake_api, model="gpt-5")

    client.parse(
        "What is the weather today?",
        response_format=_TestResponseModel,
        reasoning_effort="high",
    )

    assert fake_api.last["reasoning"] == {"effort": "high"}


def test_parse_reasoning_effort_completions_api(mock_api_key):
    """With the COMPLETIONS API, the reasoning effort is sent as reasoning_effort."""
    fake_api = _parsed_api()
    client = _client(fake_api, model="gpt-5", api_type=APIType.COMPLETIONS)

    client.parse(
        "What is the weather today?",
        response_format=_TestResponseModel,
        reasoning_effort="medium",
    )

    assert fake_api.last["reasoning_effort"] == "medium"


def test_parse_invalid_reasoning_effort_falls_back(mock_api_key):
    """An invalid reasoning_effort falls back to the default effort."""
    fake_api = _parsed_api()
    client = _client(fake_api, model="gpt-5")

    client.parse(
        "What is the weather today?",
        response_format=_TestResponseModel,
        reasoning_effort="ultra",  # not a valid effort
    )

    assert fake_api.last["reasoning"] == {"effort": DEFAULT_REASONING_EFFORT}


def test_agent_name_defaults(mock_api_key):
    """Without agent_name, the agent gets the default name."""
    client = OpenAI_Client(api_key="test_api_key", model="gpt-4.1-mini")
    assert client._build_agent({}).name == AgentName.DEFAULT == "bertrend_llm"
    client.close()


def _record_agents(client: OpenAI_Client) -> list:
    """Record the agents built by ``client``."""
    agents = []
    build_agent = client._build_agent

    def record(*args, **kwargs):
        agents.append(build_agent(*args, **kwargs))
        return agents[-1]

    client._build_agent = record
    return agents


def test_generate_agent_name(mock_api_key):
    """generate() runs an agent with the given name, not sent to the API."""
    fake_api = _FakeAPI()
    client = _client(fake_api, model="gpt-4.1-mini")

    agents = _record_agents(client)

    result = client.generate(
        "What is the weather today?", agent_name=AgentName.ARTICLE_SUMMARY
    )

    assert result == "This is a mock response"
    assert [agent.name for agent in agents] == ["article_summary"]
    assert "agent_name" not in fake_api.last


def test_parse_agent_name(mock_api_key):
    """parse() runs an agent with the given name, also without response_format."""
    for response_format, fake_api in (
        (_TestResponseModel, _parsed_api()),
        (None, _FakeAPI()),
    ):
        client = _client(fake_api, model="gpt-4.1-mini")
        agents = _record_agents(client)
        client.parse(
            "What is the weather today?",
            response_format=response_format,
            agent_name=AgentName.SIGNAL_ANALYSIS,
        )
        assert [agent.name for agent in agents] == ["signal_analysis"]
        assert "agent_name" not in fake_api.last


def test_run_config_workflow_named_after_agent(mock_api_key):
    """Each run's trace workflow is named after its agent; tracing stays off."""
    from bertrend.llm_utils.openai_client import _run_config

    client = OpenAI_Client(api_key="test_api_key", model="gpt-4.1-mini")
    agent = client._build_agent({}, agent_name=AgentName.TOPIC_SUMMARY)
    client.close()

    run_config = _run_config(agent)

    assert run_config.workflow_name == "topic_summary"
    assert run_config.tracing_disabled is True


def test_concurrent_calls_from_threads(mock_api_key):
    """Calls from several threads share the client and its event loop."""
    fake_api = _FakeAPI()
    client = _client(fake_api, model="gpt-4.1-mini")
    results = []

    def call():
        results.append(client.generate("What is the weather today?"))

    threads = [threading.Thread(target=call) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results == ["This is a mock response"] * 8


def test_new_connection_pool_after_fork(mock_api_key):
    """In a forked process, the client leaves the parent's pool and opens its own."""
    client = OpenAI_Client(api_key="test_api_key", model="gpt-4.1-mini")
    parent_async_client = client.async_client
    client._pid = -1  # as if the client had been created by a parent process

    client.agent_model()

    assert client.async_client is not parent_async_client
    assert not parent_async_client.is_closed()
    assert client._pid == os.getpid()
    client.close()
    assert client.async_client.is_closed()


def test_close_closes_underlying_client(mock_api_key):
    """close() releases the underlying HTTP client's pooled connections."""
    client = _client(_FakeAPI(), model="gpt-4.1-mini")
    client.generate("What is the weather today?")

    client.close()

    assert client.async_client.is_closed()
    # Closing twice is harmless.
    client.close()


def test_garbage_collected_client_is_closed(mock_api_key):
    """A client that is never closed explicitly is closed when collected."""
    client = _client(_FakeAPI(), model="gpt-4.1-mini")
    client.generate("What is the weather today?")
    async_client = client.async_client

    del client
    gc.collect()

    assert async_client.is_closed()


def test_context_manager_closes_client(mock_api_key):
    """Using the client as a context manager closes it on exit."""
    with patch.object(OpenAI_Client, "close") as mock_close:
        with OpenAI_Client(api_key="test_api_key") as client:
            assert isinstance(client, OpenAI_Client)
        mock_close.assert_called_once()


def test_resolve_reasoning_effort_override_wins(monkeypatch):
    """An explicit override takes precedence over env vars."""
    from bertrend.llm_utils.openai_client import resolve_reasoning_effort

    monkeypatch.setenv("OPENAI_REASONING_EFFORT_SIGNAL_ANALYSIS", "high")
    assert (
        resolve_reasoning_effort(task="signal_analysis", override="medium") == "medium"
    )


def test_resolve_reasoning_effort_per_task_env(monkeypatch):
    """A per-task env var is used when no override is given."""
    from bertrend.llm_utils.openai_client import resolve_reasoning_effort

    monkeypatch.setenv("OPENAI_REASONING_EFFORT_SIGNAL_ANALYSIS", "high")
    assert resolve_reasoning_effort(task="signal_analysis") == "high"


def test_resolve_reasoning_effort_falls_back_to_default(monkeypatch):
    """Without override or task env var, the global default is returned."""
    from bertrend.llm_utils.openai_client import (
        DEFAULT_REASONING_EFFORT,
        resolve_reasoning_effort,
    )

    monkeypatch.delenv("OPENAI_REASONING_EFFORT_SIGNAL_ANALYSIS", raising=False)
    assert resolve_reasoning_effort(task="signal_analysis") == DEFAULT_REASONING_EFFORT
