#  Copyright (c) 2024-2026, RTE (https://www.rte-france.com)
#  See AUTHORS.txt
#  SPDX-License-Identifier: MPL-2.0
#  This file is part of BERTrend.

from unittest.mock import MagicMock

import pytest

from bertrend.llm_utils.bertopic_representation import (
    SYSTEM_PROMPT,
    AgentsRepresentation,
)


def _topic_model():
    topic_model = MagicMock(verbose=False)
    topic_model._extract_representative_docs.return_value = (
        {0: ["doc about grids", "doc about lines"], 1: ["doc about prices"]},
        None,
        None,
        None,
    )
    return topic_model


TOPICS = {0: [("grid", 0.5), ("line", 0.4)], 1: [("price", 0.6)]}


def _client(answers):
    client = MagicMock(model="gpt-4.1-mini")
    client.generate.side_effect = answers
    return client


def test_extract_topics_labels_each_topic():
    client = _client(["topic: Power grids", "  Electricity prices \n"])
    representation = AgentsRepresentation(
        client, prompt="Keywords: [KEYWORDS]\nDocuments:\n[DOCUMENTS]"
    )

    labels = representation.extract_topics(_topic_model(), None, None, TOPICS)

    assert labels == {0: [("Power grids", 1)], 1: [("Electricity prices", 1)]}
    prompt, kwargs = (
        client.generate.call_args_list[0].args[0],
        client.generate.call_args_list[0].kwargs,
    )
    assert prompt == (
        "Keywords: grid, line\nDocuments:\n- doc about grids\n- doc about lines\n"
    )
    assert kwargs["system_prompt"] == SYSTEM_PROMPT
    assert kwargs["model"] == "gpt-4.1-mini"
    assert kwargs["agent_name"] == "topic_representation"


def test_model_defaults_to_client_model():
    representation = AgentsRepresentation(_client([]))
    assert representation.model == "gpt-4.1-mini"
    assert AgentsRepresentation(_client([]), model="gpt-4o").model == "gpt-4o"


def test_extract_topics_raises_on_api_error():
    client = _client(["OpenAI API fatal error: boom"])
    representation = AgentsRepresentation(client)

    with pytest.raises(RuntimeError, match="boom"):
        representation.extract_topics(_topic_model(), None, None, TOPICS)


def test_unsupported_options_are_dropped():
    representation = AgentsRepresentation(
        _client([]), exponential_backoff=True, generator_kwargs={"stream": True}
    )
    assert "stream" not in representation.generator_kwargs
