## Unreleased

### Changes

- All LLM calls now go through the OpenAI Agents SDK (`openai-agents` 0.26.2, which
  requires `openai` 3.x). `OpenAI_Client` keeps its interface (`generate`,
  `generate_from_history`, `parse`, `close`, context manager) but runs single-turn
  agents on one process-wide background event loop, with one bounded `AsyncOpenAI`
  connection pool per client. Clients that are not closed are closed when garbage
  collected.
  - `OpenAI_Client.llm_client` (a synchronous `openai.OpenAI`) is replaced by
    `async_client` (an `openai.AsyncOpenAI`); `agent_model()` returns the Agents SDK
    model bound to it.
  - `generate(..., stream=True)` now returns an iterator over the text deltas instead
    of an `openai.Stream`.
  - `BERTopicModel` labels topics with the new `AgentsRepresentation` (same prompts as
    BERTopic's `OpenAI` representation, which needs a synchronous OpenAI client).
- Each BERTrend LLM task runs an agent with its own name (`AgentName` enum, e.g.
  `topic_summary` and `signal_analysis` for the two steps of the signal analysis), set
  with the new `agent_name` argument of `generate()` / `parse()`. The name is shown in
  the client's logs and used as the trace workflow name, ready for tracing.
- `fastapi` is upgraded to 0.165 (`openai-agents` requires `starlette` 1.x).

### Fixes

- `ExtractiveSummarizer` with an LLM failed when no model name was given (it read a
  `model_name` attribute that `OpenAI_Client` does not have).
- Scheduled scrape and newsletter jobs no longer break when run in another environment
  than the one that registered them (e.g. jobs registered on the host, run by a worker
  in the Docker container): config paths are stored relative to `BERTREND_BASE_DIR` or
  to the `bertrend` package, and resolved by the worker. Absolute paths stored by older
  versions are remapped onto the local `BERTREND_BASE_DIR` / package when they do not
  exist, and `python -m bertrend.bertrend_apps.migrate_scheduled_job_paths [--apply]`
  rewrites them in the job store.
- The scheduler service's `PUT /jobs/{job_id}` answered every successful update with an
  error (its response lacked required fields); it can now also rename a job.
- The merge history of a topic no longer includes the sources and URLs of later periods,
  which made the source diversity of past periods too high. Models saved by older
  versions keep the wrong values for their past periods until they are regenerated.
- The signal analysis no longer repeats the first documents of a topic under the date of
  every later period: each period is given once to the LLM, with its own documents.
  `Count1` in the merge history (Sankey diagram) now counts all the previous paragraphs.

## v0.4.15 - 2026-09-09

### Fixes

- Fixed the remaining socket leak in the queue workers, which kept accumulating thousands
  of `CLOSE-WAIT` connections towards the article-fetching proxy after v0.4.14. Root cause:
  `goose3.Goose` registers `weakref.finalize(self, self.close)` in its constructor, and
  because `weakref.finalize` holds a *strong* reference to its callback (a bound method),
  every `Goose` instance stays alive for the whole life of the process and is never garbage
  collected — so the persistent `requests.Session` it owns, and every socket pooled in it,
  leaked. A new `Goose` was created per scraping job (one per `DataProvider`).
  - `DataProvider` is now closeable (`close()` / context manager): it closes the Goose
    parser and detaches its finalizer so the instance can actually be collected.
  - `scrape()` and `auto_scrape()` (and therefore `scrape_feed_from_config()`) use the
    provider as a context manager, so the session is released at the end of every job.
  - The Goose session's connection pool is bounded (`GOOSE_POOL_CONNECTIONS`,
    `GOOSE_POOL_MAXSIZE`), capping how many sockets a single scraping job can hold.
  - The Goose parser in the geoviz backend is closed on error paths too.
- Closed the remaining OpenAI clients that leaked a connection pool per call:
  the BERTopic OpenAI representation model (one per fitted model), the newsletter
  generator and its summarizer, the feed query generator, and the Curebot helpers
  (which created one client *per topic*). Summarizers are now closeable.

## v0.4.14 - 2026-09-01

### Fixes

- Fixed a TCP connection leak in the prospective-demo queue workers where thousands of
  sockets piled up in `CLOSE-WAIT`. `OpenAI_Client.parse()` now reuses a single
  synchronous client with a bounded HTTP connection pool instead of spinning up a new
  event loop and async client per call (which were never closed). The client is now
  closeable (`close()` / context manager), and a single shared client is reused across
  all LLM calls of a model-training job (topic descriptions and signal interpretations).
  Added pool-tuning env vars `OPENAI_MAX_CONNECTIONS`, `OPENAI_MAX_KEEPALIVE_CONNECTIONS`
  and `OPENAI_KEEPALIVE_EXPIRY`.

## v0.4.13 - 2026-08-17

### Features

- Completed **natural-language feed query generation**: generate Google News queries from monitoring briefs, with
  dialog UI integration, i18n translations, and test coverage (#93).

### Fixes

- Further fixed #94 (local-mode embedding failures): token grouping now auto-detects the tokenizer's subword scheme
  (SentencePiece vs. WordPiece) instead of assuming a fixed language, so any local embedding model is supported.
  Embedding error paths now log full tracebacks via `logger.exception()`.
- Restricted `sentence-transformers` to `<5.4.0` to avoid a compatibility regression; added `sentencepiece` and
  `protobuf` as explicit dependencies.

## v0.4.12 - 2026-08-17

### Fixes

- Fixed the log-scale y-axis calculation in the topic popularity evolution graph. (#8)
- Processed large document sets in chunks to fix remote embedding failures on large corpora.
- Aligned signal-analysis dataframes with the current-date slider.

## v0.4.11 - 2026-08-17

### Features

- Added initial support for generating monitoring-brief-based feed queries (Google News query generation from
  LLM-summarized briefs).
- Switched the default LLM model to `gpt-5.6-luna` (previously `gpt-4.1-mini`).
- Added per-task GPT-5 reasoning effort control (`OPENAI_REASONING_EFFORT` / per-task env var overrides), defaulting
  to `low`, wired into the topic-description and signal-analysis tasks.
- Added a BERTrend model exploration notebook under `getting_started/`.

### Fixes

- Improved local-mode embedding robustness and error diagnosability (#94): errors are now logged with full
  tracebacks instead of being swallowed, and token grouping no longer hard-codes French tokenization.
- Bounded LLM structured-output (`parse`) calls and parallel topic interpretation with wall-clock timeouts.
- Lowered the default queue job timeout from 1h to 15min.
- Reset the feed query dialog state on open.
- Added proxy support for build and runtime in the scheduling service's `docker-compose.yml`.

### Docs

- Documented large-dataset usage and running BERTrend without the demo.
- Updated the BERTrend model structure documentation.
- Documented the new reasoning-effort environment variables.

## v0.4.10 - 2026-07-27

### Fixes

- Fixed #88 Docker Desktop for Windows connectivity issues by binding Streamlit demo ports to IPv4 loopback
  (`127.0.0.1`).
- Improved proxy support in corporate environments by passing proxy build arguments and environment variables in Docker
  configuration.

## v0.4.9 - 2026-03-26

### Features

- Extended **Queue Monitor** with detailed message statistics, including retry count display per message.

### Fixes

- Improved message handling in the queue worker (retry logic, rejection to Dead Letter Queue, timeout with maximum
  retries).
- Fixed invalid parameter in queue worker configuration.
- Added retry limitation logic to prevent infinite reprocessing.

### Docs

- Updated and expanded documentation for data providers and the scheduling service.

### Tests

- Added unit tests for message handling in `BertrendWorker` callback, covering retry handling, DLQ rejection, and
  timeout scenarios.

## v0.4.8 - 2026-03-09

### Features

- Integrated **Article Scoring & Quality Assessment Service** with the demo application. This service provides
  multi-criteria quality scores (Depth, Originality, Relevance) to filter out low-quality noise.

## v0.4.7 - 2026-03-08

### Fixes

- Resolved issue where `analysis.toml` configuration was not removed when the feed was deleted.
- Fixed `model_id` search by escaping special characters.
- Fixed port conflicts and improved code cleaning.
- Improved noise data handling by skipping LLM-based analysis for such data.

### Docs

- Added detailed output documentation for `process_new_data.py`.
- Updated `README.md` with project information and a "lines of code" badge.

### Chore

- Harmonized log formats and added more detailed logging.

## v0.4.6 - 2026-03-02

### Features

- Added unique file-based logging for asynchronous handlers.

### Fixes

- Added workaround for HDBScan `cluster_selection_persistence` attribute missing in older model versions.

## v0.4.5 - 2026-02-27

### Fixes

- Fixed scheduling reports: removed scheduled report generation when training is canceled.

## v0.4.4 - 2026-02-27

### Features

- Introduced a new **Scheduling Dashboard**.

## v0.4.3 - 2026-02-16

### Features

- Using the last version of `BERTopic`

### Chore

- Updated GitHub Actions to use `uv` for environment management and testing.
- Upgraded dependencies in `pyproject.toml`.

## v0.4.2 - 2026-02-16

### Features

- Added `DeepResearchProvider`: uses an LLM agent to search for relevant news articles; reformulates and split the user
  query into sub-requests

### Tests

- Added a comprehensive test suite for `bertrend_apps.data_provider` (Arxiv, RSS/ATOM, Google News, Bing News,
  NewsCatcher, shared utils, and base provider).

## v0.4.1 - 2026-02-12

### Features

- Added a universal summarization service with FastAPI-based server and client implementation.

## v0.4.0 - 2026-02-09

### Features

- Queue monitoring dashboard and UI enhancements, including improved messages and timestamps.
- RabbitMQ queue service updated to use `aio-pika` for asynchronous processing, with revised queue management.
- Added priority handling and per-queue TTL differentiation.
- Modernized OpenAI client parsing with OpenAI Agents SDK compatibility (including GPT-5 support).

### Fixes

- Scheduler initialization now avoids multiple `BackgroundScheduler` instances.
- Timezone handling for timestamp display.
- Message formatting and JSON serialization adjustments.
- Docker user configuration for scheduling service.
- Tests and missing configuration fixes.

### Refactors

- Moved `bertrend_apps` inside `bertrend` and reorganized imports/classes.
- Code cleanup and ruff formatting passes.

### Chore

- Updated copyright.
- Project guidelines update and version bump metadata.

## v0.3.24 - 2026-01-28

### Fixes

- Fixed scheduler jobs and avoided multiple BackgroundScheduler instances.
- Added missing dependencies for scheduler.

### Refactors

- Replaced Black with Ruff for Python code formatting.

## v0.3.23 - 2025-11-24

### Features

- Added "who is connected" indicator in UI.
- Added next execution time for scrapping and learning in the UI.

### Fixes

- Improved management of request connections (one session per HTTP connection, thread-safe).
- Better handling of timeouts and URL decoding issues.
- Fixed translation issues in `clickable_df`.
- Fixed Pydantic compatibility and newscatcher API library change.
- Fixed various edge cases generating execution failures.

### Refactors

- Optimized requests.Session initialization to be thread-safe in APSchedulerUtils.

## v0.3.22 - 2025-11-04

### Features

- Added `HOST_UID` and `HOST_GID` to Docker configuration.

## v0.3.21 - 2025-11-03

### Features

- Integrated BERTrend apps service and Scheduler service.
- Improved scripts and added parsing of Google News URLs in RSS feeds.

### Fixes

- Resolved Docker networking issues and environment variable handling.
- Fixed loguru coloring with additional sinks.

### Refactors

- Simplified data provider API and reorganized test structure.

## v0.3.20 - 2025-10-20

### Features

- Introduced new visualizations and a feed data overview.
- Added support for `.env` files for environment variable management.
- Parallelized data loading for performance speedup.
- Introduced a new Python scheduler as an alternative to crontab.

### Refactors

- Updated environment variables and harmonized parameter names.
- Simplified return types and harmonized CUDA device variables.
- Asynchronous requests to the data provider service.

## v0.3.19 - 2025-10-14

### Features

- Added RSS data provider.
- Automatic report sending after generation (configurable in GUI).

### Fixes

- Improved language handling for topic titles and summaries.
- Fixed interpretation data loading and file paths.

### Chore

- Cache improvements and Streamlit component updates.

## v0.3.18 - 2025-10-01

### Features

- Simplified Dockerfiles and improved Docker configuration for BERTrend.
- Added GitHub Actions for publication of Docker images.

### Fixes

- Added log rotation and healthchecks.
- Fixed communication problems between containers through proxies.
- Optimized Docker image size and fixed volume paths.

## v0.3.17 - 2025-09-25

### Features

- Significant prompt improvements for LLM interactions.

### Fixes

- Fixed output formatting issues.

## v0.3.16 - 2025-09-23

### Fixes

- Fixed model configuration to use the same language as the feed.

## v0.3.15 - 2025-09-23

### Features

- Performance improvements in core processing.
- Added test user for demo application.
