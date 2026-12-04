# LLM Utilities API Reference

## Module: `bertrend/llm_utils/`

Utilities for LLM interactions, agent orchestration, newsletter generation, and prompt management.

---

## OpenAI Client (`openai_client.py`)

### Class: `APIType` (Enum)

Selects the OpenAI API used by the agent model:

- `APIType.RESPONSES` — Responses API (default, preferred).
- `APIType.COMPLETIONS` — Chat Completions API.

### Class: `OpenAI_Client`

A synchronous client for OpenAI-compatible LLM APIs, built on the
[OpenAI Agents SDK](https://openai.github.io/openai-agents-python/). Each call runs a
single-turn agent (`agents.Runner`) through a model (`OpenAIResponsesModel` or
`OpenAIChatCompletionsModel`) bound to the client's own `AsyncOpenAI` instance, so any
OpenAI-compatible endpoint (OpenAI, Azure, LiteLLM proxy...) set via `base_url` works.
Agents SDK tracing is disabled.

```python
OpenAI_Client(
    api_key: str = None,
    base_url: str = None,
    model: str = None,
    temperature: float = 0.1,
    api_type: APIType = APIType.RESPONSES,
)
```

Reads defaults from environment variables: `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_DEFAULT_MODEL`.

#### Methods

| Method                                                                         | Description                                                                                         |
|--------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------|
| `generate(user_prompt, system_prompt=None, **kwargs)`                          | Generate text from a prompt. With `stream=True`, returns an iterator over the text deltas.          |
| `generate_from_history(messages, **kwargs)`                                    | Generate text from a list of chat messages (`[{"role": ..., "content": ...}]`).                     |
| `parse(user_prompt, system_prompt, response_format, reasoning_effort, **kwargs)` | Generate a structured response: an instance of the `response_format` Pydantic model.              |
| `agent_model(model=None)`                                                      | The Agents SDK `Model` bound to this client, to build your own `Agent`.                             |

Keyword arguments: `model` overrides the client's model; `temperature`, `top_p`,
`frequency_penalty`, `presence_penalty`, `max_tokens` (or `max_output_tokens` /
`max_completion_tokens`), `reasoning`, `verbosity`, `metadata`, `store` and `timeout`
become the agent's `ModelSettings`; any other argument is passed as is to the OpenAI
API. `timeout` (seconds) bounds each HTTP request, and the whole model call, retries
included, to `timeout × (MAX_ATTEMPTS + 1)`.

#### Agent names

Each call runs an agent named after the BERTrend task it performs: pass `agent_name`
to `generate()`, `generate_from_history()` or `parse()` (default `bertrend_llm`). The
name appears in the client's log messages and is also the trace `workflow_name` of the
run (tracing itself is disabled). Names are defined in the `AgentName` enum:

| `AgentName`                | Name                       | Task                                                          | Used in                                           |
|----------------------------|----------------------------|---------------------------------------------------------------|---------------------------------------------------|
| `TOPIC_DESCRIPTION`        | `topic_description`        | Title and description of a topic                              | `topic_analysis/topic_description.py`, Curebot    |
| `TOPIC_REPRESENTATION`     | `topic_representation`     | Topic label of the BERTopic representation model              | `llm_utils/bertopic_representation.py`            |
| `TOPIC_SUMMARY`            | `topic_summary`            | Summary of a topic's evolution (signal analysis, step 1)      | `trend_analysis/weak_signals.py`                  |
| `SIGNAL_ANALYSIS`          | `signal_analysis`          | In-depth analysis of a signal (signal analysis, step 2)       | `trend_analysis/weak_signals.py`                  |
| `NEWSLETTER_TOPIC_SUMMARY` | `newsletter_topic_summary` | Summary of the articles of a newsletter topic                 | `llm_utils/newsletter_features.py`, Curebot       |
| `NEWSLETTER_TOPIC_TITLE`   | `newsletter_topic_title`   | Title of a newsletter topic                                   | `llm_utils/newsletter_features.py`                |
| `ARTICLE_SUMMARY`          | `article_summary`          | Summary of a single article                                   | `services/summary/` (GPT, extractive summarizers) |
| `FEED_QUERY`               | `feed_query`               | Google News query generated from a monitoring brief           | `prospective_demo/feed_query_generator.py`        |
| `LOCATION_EXTRACTION`      | `location_extraction`      | Locations mentioned in an article                             | `exploration/geoviz/backend.py`                   |

On failure, `generate()` and `generate_from_history()` return a message starting with
`OpenAI API fatal error:` (`GENERATION_ERROR_PREFIX`), while `parse()` raises, and so does
the iterator of a streamed generation.

GPT-5-family models are always called with their default temperature.

#### GPT-5 reasoning effort

For GPT-5-family models (any model whose name starts with `gpt-<n>` where `n >= 5`,
e.g. `gpt-5.6-luna`), `parse()` attaches a reasoning effort. Effort can be set in
three ways, highest priority first:

1. **Per call** — pass `reasoning_effort` to `parse()` (one of `minimal`, `low`, `medium`, `high`).
2. **Per task** — set an env var `OPENAI_REASONING_EFFORT_<TASK>`, resolved by
   `resolve_reasoning_effort(task, override)`. Built-in tasks:
   - `OPENAI_REASONING_EFFORT_TOPIC_DESCRIPTION` — topic title/description generation.
   - `OPENAI_REASONING_EFFORT_SIGNAL_ANALYSIS` — weak/strong signal analysis.
3. **Global default** — `OPENAI_REASONING_EFFORT` (defaults to `low`).

Invalid values log a warning and fall back to the global default. Reasoning effort
is ignored for non-GPT-5 models. `generate()` accepts a `reasoning_effort` keyword
argument too, applied to any model (e.g. o-series), but sets no effort by default.

#### Connection management

The Agents SDK is asynchronous. All `OpenAI_Client` calls, from any thread, run on a
single process-wide event loop living in a daemon thread (`bertrend-llm-loop`), never on
a throwaway loop per call: async connections are bound to the loop that opened them, and
a loop per call orphans them in `CLOSE-WAIT` in long-running workers.

Each `OpenAI_Client` owns one `AsyncOpenAI` client backed by a **bounded HTTP
connection pool**, reused by all its calls.

- Reuse one client for a batch of calls (e.g. describing many topics or analysing
  many signals in a job) and release it when done. The client is a context manager:

  ```python
  with OpenAI_Client(...) as client:
      client.parse(...)
      client.parse(...)
  # underlying HTTP connections are released on exit
  ```

  or call `client.close()` explicitly. A client that is not closed is closed when it
  is garbage collected.
- The pool is tuned via environment variables:
  - `OPENAI_MAX_CONNECTIONS` — max simultaneous connections (default `20`).
  - `OPENAI_MAX_KEEPALIVE_CONNECTIONS` — max idle keep-alive connections (default `10`).
  - `OPENAI_KEEPALIVE_EXPIRY` — seconds an idle keep-alive socket is kept before being
    reaped (default `30`).
- `OPENAI_PARSE_TIMEOUT` — timeout (seconds) of each HTTP request made by `parse()`
  (default `180`), bounding any single stalled structured-output request.
- A client used in a process forked after its creation opens its own connection pool
  there, leaving the parent's connections alone.
- The synchronous methods cannot be called from code running on the LLM event loop
  itself (e.g. inside an async tool of an agent run by `OpenAI_Client`).

---

## BERTopic representation (`bertopic_representation.py`)

### Class: `AgentsRepresentation`

BERTopic representation model generating topic labels through an `OpenAI_Client`. It
keeps the prompts and options of BERTopic's `OpenAI` representation in chat mode
(`prompt` with `[KEYWORDS]` / `[DOCUMENTS]` tags, `nr_docs`, `diversity`,
`doc_length`, `tokenizer`, `delay_in_seconds`, `generator_kwargs`), which requires a
synchronous `openai.OpenAI` client. `exponential_backoff` is ignored (the client retries
failed requests) and so is `stream`. `BERTopicModel` uses it for its OpenAI
representation step, with the Chat Completions API like BERTopic.

```python
AgentsRepresentation(client: OpenAI_Client, model: str = None, **kwargs)
```

---

## Agent Utilities (`agent_utils.py`)

Helpers for running OpenAI Agents SDK agents with concurrency and progress reporting.

### `run_runner_sync(runner_coro)`

Run an async `Runner` coroutine synchronously (convenience wrapper).

### Class: `BaseAgentFactory`

Abstract factory for creating configured agents.

```python
class BaseAgentFactory:
    def __init__(self, model: str = None)
    def _init_model(self) -> None
    def create_agent(self) -> Agent  # abstract
```

Subclass and implement `create_agent()` to define custom agents.

### Class: `ProcessingResult`

Container for a single agent processing result: `index`, `input_data`, `output`, `error`.

### Class: `AsyncAgentConcurrentProcessor`

Process a list of items through an agent concurrently with configurable parallelism.

```python
AsyncAgentConcurrentProcessor(
    agent_factory: BaseAgentFactory,
    max_concurrency: int = 5,
    chunk_size: int = 50,
)
```

#### Key Methods

| Method                                                  | Description                                                                                          |
|---------------------------------------------------------|------------------------------------------------------------------------------------------------------|
| `process_single_item(item, index, input_formatter)`     | Process one item through the agent.                                                                  |
| `process_list_concurrent(items, input_formatter, desc)` | Process all items with bounded concurrency and progress reporting. Returns `list[ProcessingResult]`. |

### `progress_reporter(total, desc)`

Async context manager that prints a live progress bar for concurrent processing.

---

## Newsletter Features (`newsletter_features.py`)

### `generate_newsletter(topics_df, language, ...)`

Generate a structured newsletter from topic analysis results using an LLM. Produces topic summaries, key insights, and
article references.

### `render_newsletter(newsletter, format)`

Render a `Newsletter` object into the specified format.

### `render_newsletter_html(newsletter)`

Render a newsletter as an HTML string.

### `render_newsletter_md(newsletter)`

Render a newsletter as a Markdown string.

---

## Newsletter Model (`newsletter_model.py`)

Pydantic models for structured newsletter data.

| Class        | Description                                                                    |
|--------------|--------------------------------------------------------------------------------|
| `Article`    | Represents a single article with `title`, `url`, `source`, `date`.             |
| `Topic`      | A newsletter topic section: `title`, `summary`, `articles`.                    |
| `Newsletter` | Top-level newsletter: `title`, `date`, `introduction`, `topics`, `conclusion`. |

---

## Prompts (`prompts.py`)

Contains prompt templates used by the LLM for:

- Topic summarization
- Newsletter section generation
- Signal interpretation

Prompts are defined as module-level string constants and support multi-language generation.
