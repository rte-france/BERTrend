#  Copyright (c) 2024-2026, RTE (https://www.rte-france.com)
#  See AUTHORS.txt
#  SPDX-License-Identifier: MPL-2.0
#  This file is part of BERTrend.

import time
from collections.abc import Mapping

import pandas as pd
from bertopic.representation import OpenAI
from bertopic.representation._utils import truncate_document
from loguru import logger
from scipy.sparse import csr_matrix
from tqdm import tqdm

from bertrend.llm_utils.openai_client import (
    GENERATION_ERROR_PREFIX,
    AgentName,
    OpenAI_Client,
)

SYSTEM_PROMPT = "You are a helpful assistant."
NO_LABEL = "No label returned"


class AgentsRepresentation(OpenAI):
    """BERTopic representation model generating topic labels with ``OpenAI_Client``.

    Same prompts and behaviour as BERTopic's ``OpenAI`` representation in chat
    mode (``[KEYWORDS]`` and ``[DOCUMENTS]`` tags in custom prompts), but the LLM
    calls go through the OpenAI Agents SDK instead of a synchronous ``openai.OpenAI``
    client.
    """

    def __init__(self, client: OpenAI_Client, model: str | None = None, **kwargs):
        if kwargs.pop("exponential_backoff", False):
            logger.warning(
                "exponential_backoff is ignored: OpenAI_Client retries failed requests"
            )
        super().__init__(
            client=client, model=model or client.model, chat=True, **kwargs
        )
        # Labels are generated in one piece.
        if self.generator_kwargs.pop("stream", False):
            logger.warning("stream is ignored when generating topic labels")

    def extract_topics(
        self,
        topic_model,
        documents: pd.DataFrame,
        c_tf_idf: csr_matrix,
        topics: Mapping[str, list[tuple[str, float]]],
    ) -> Mapping[str, list[tuple[str, float]]]:
        # Extract the top n representative documents per topic
        repr_docs_mappings, _, _, _ = topic_model._extract_representative_docs(
            c_tf_idf, documents, topics, 500, self.nr_docs, self.diversity
        )

        updated_topics = {}
        for topic, docs in tqdm(
            repr_docs_mappings.items(), disable=not topic_model.verbose
        ):
            truncated_docs = [
                truncate_document(topic_model, self.doc_length, self.tokenizer, doc)
                for doc in docs
            ]
            prompt = self._create_prompt(truncated_docs, topic, topics)
            self.prompts_.append(prompt)

            if self.delay_in_seconds:
                time.sleep(self.delay_in_seconds)

            answer = self.client.generate(
                prompt,
                system_prompt=SYSTEM_PROMPT,
                model=self.model,
                agent_name=AgentName.TOPIC_REPRESENTATION,
                **self.generator_kwargs,
            )
            # Like BERTopic's OpenAI representation, an API failure aborts the update.
            if answer.startswith(GENERATION_ERROR_PREFIX):
                raise RuntimeError(answer)
            label = answer.strip().replace("topic: ", "") or NO_LABEL
            updated_topics[topic] = [(label, 1)]

        return updated_topics
