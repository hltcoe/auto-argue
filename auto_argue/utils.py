"""Utility functions for the report generation evaluator.

This module provides general utility functions used across the codebase, including:
1. Model management and interaction
2. File I/O operations
3. Document lookup functionality
4. Error handling and retry logic
"""

import asyncio
import json
import logging
import os
import pickle
import time
from collections import defaultdict
from enum import Enum
from glob import glob
from pathlib import Path
from pydantic import BaseModel
from random import uniform
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from langchain.schema import BaseMessage, HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel
from langsmith import tracing_context
from tqdm.asyncio import tqdm_asyncio
from transformers import AutoTokenizer

from .offset_file import get_file_reader
from .validation.nugget_data import (
    NuggetBank,
    NuggetQuestion,
    filter_empty_citations,
    load_nugget_bank_json,
    question_nugget_to_dict,
)
from .validation.nugget_data_conversions_v1 import open_nugget_file_v1
from .validation.nugget_data_conversions_v2 import (
    get_query_id_from_file_name,
    open_nugget_file_v2,
)

logger = logging.getLogger(__name__)

NEUCLIR_LOOKUP = os.environ.get("DOC_LOOKUP")
DEFAULT_REPORT_MAX_CHARS = 2000


# This would most naturally live in judge.py, but needs to be here to avoid circular imports
class JudgmentType(str, Enum):
    """Judgment types for ARGUE evaluation"""

    # Does the sentence assert that some information is unknown?
    NEGATIVE_ASSERTION = "NEGATIVE_ASSERTION"  # unused

    # Does the sentence require a citation?
    REQUIRES_CITATION = "REQUIRES_CITATION"

    # Is this sentence novel in the context of the report or does it repeat information?
    FIRST_INSTANCE = "FIRST_INSTANCE"

    # Does the sentence answer a particular nugget question?
    SENTENCE_ANSWERS_QUESTION = "SENTENCE_ANSWERS_QUESTION"

    # Does the document answer a particular nugget question?
    DOCUMENT_ANSWERS_QUESTION = "DOCUMENT_ANSWERS_QUESTION"

    # For a given cited document, is it relevant (i.e. answers a nugget question)?
    CITED_DOCUMENT_RELEVANCE = "CITED_DOCUMENT_RELEVANCE"

    # Is the sentence attested by a given cited document?
    SENTENCE_ATTESTED = "SENTENCE_ATTESTED"


class ReportMetadata(BaseModel):
    """Metadata for a report"""

    team_id: str
    topic_id: str
    run_id: str
    collection_ids: List[str] = []


class ReportResponse(BaseModel):
    """A single reoprt sentence and its citations"""

    text: str
    citations: Union[Set[str], Dict[str, float]]


class Report(BaseModel):
    """A report containing metadata, responses, and all citations"""

    metadata: ReportMetadata
    responses: List[ReportResponse]
    references: List[str]


class AnswerMatchMode:
    """How to match the model response to YES/NO

    Supported options:
    - STARTS_WITH: Match if the response starts with YES/NO
    - CONTAINS: Match if the response contains YES/NO
    """

    STARTS_WITH = "starts_with"
    CONTAINS = "contains"


class ModelProvider:
    """Model provider configuration

    Supported providers:
    - OPENAI: OpenAI models (e.g., GPT-4)
    - ANTHROPIC: Anthropic models (e.g., Claude)
    - TOGETHER: Together.ai-hosted models (e.g., Llama)
    - HUGGINGFACE: HuggingFace-hosted models (e.g., Llama)
    - NULL: Special (used for ARGUE judgments produced deterministically)
    """

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    TOGETHER = "together"
    HUGGINGFACE = "huggingface"
    HUGGINGFACE_LOCAL = "huggingface_local"

    # NOTE: The providers below are for internal
    # development purposes only and should not be used.
    HLTCOE_LOCAL = "hltcoe_local"
    FROM_ENV = "from_env"
    YES = "yes"  # TODO: remove
    NO = "no"  # TODO: remove
    NULL = "null"


# The default model used for each provider if none is specified.
DEFAULT_MODELS_BY_PROVIDER = {
    ModelProvider.OPENAI: "gpt-4o-mini-2024-07-18",
    ModelProvider.ANTHROPIC: "claude-sonnet-4-5-20250929",
    ModelProvider.TOGETHER: "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    ModelProvider.HUGGINGFACE: "meta-llama/Llama-3.3-70B-Instruct",
    ModelProvider.HUGGINGFACE_LOCAL: "meta-llama/Llama-3.1-8B-Instruct",
    # Internal development models - do not use
    ModelProvider.HLTCOE_LOCAL: "llama3.3-70b-instruct",
    ModelProvider.FROM_ENV: os.environ.get("MODEL_NAME"),
}

# Cache for model clients to avoid needing to reinstantiate on each request
CLIENT_CACHE = defaultdict(dict)


class YesProvider:
    def invoke(self, messages):
        return SystemMessage(content="YES")


class NoProvider:
    def invoke(self, messages):
        return SystemMessage(content="NO")


def get_model(
    provider: str = ModelProvider.TOGETHER,
    model_name: Optional[str] = None,
    max_tokens: Optional[int] = 10,
    stop: Optional[List[str]] = None,
) -> BaseChatModel:
    """Get the appropriate model based on provider.

    Args:
        provider: The model provider to use (openai, anthropic, or together)
        model_name: Optional specific model name to use
        max_tokens: Maximum number of tokens to generate in the response
        stop: Optional list of stop sequences

    Returns:
        A configured LangChain chat model instance

    Raises:
        ValueError: If an unsupported provider is specified
    """
    if not model_name:
        model_name = DEFAULT_MODELS_BY_PROVIDER.get(provider)

    # Mainly useful for local HuggingFace models, to avoid reloading the model each time
    model_and_kwargs = (model_name, max_tokens, tuple(stop) if stop else None)
    if model_and_kwargs in CLIENT_CACHE[provider]:
        return CLIENT_CACHE[provider][model_and_kwargs]

    if provider == ModelProvider.OPENAI:
        from langchain_openai import ChatOpenAI

        client = ChatOpenAI(
            model_name=model_name, temperature=0, max_tokens=max_tokens, stop=stop
        )
    elif provider == ModelProvider.ANTHROPIC:
        from langchain_anthropic import ChatAnthropic

        client = ChatAnthropic(
            model_name=model_name,
            temperature=0,
            max_tokens=max_tokens,
            stop=stop,
        )
    elif provider == ModelProvider.TOGETHER:
        from langchain_together import ChatTogether

        client = ChatTogether(
            model=model_name,
            temperature=0,
            max_tokens=max_tokens,
            stop=stop,
        )
    elif provider == ModelProvider.YES:
        client = YesProvider()
    elif provider == ModelProvider.NO:
        client = NoProvider()
    elif provider == ModelProvider.HUGGINGFACE:
        from langchain_huggingface import (
            ChatHuggingFace,
            HuggingFaceEndpoint,
            HuggingFacePipeline,
        )

        llm = HuggingFaceEndpoint(
            repo_id=model_name,
            task="text-generation",
            max_new_tokens=max_tokens,
            temperature=0,
            stop_sequences=stop,
        )
        client = ChatHuggingFace(llm=llm)
    elif provider == ModelProvider.HUGGINGFACE_LOCAL:
        from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

        # TODO: support additional kwargs here
        llm = HuggingFacePipeline.from_model_id(
            model_id=model_name,
            task="text-generation",
            pipeline_kwargs={
                "max_new_tokens": max_tokens,
                "max_new_tokens": max_tokens,
                "do_sample": False,
                "temperature": None,
                "top_p": None,
            },
            device_map="auto",
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        client = ChatHuggingFace(llm=llm, tokenizer=tokenizer, stop=stop)
        client = ChatHuggingFace(llm=llm, tokenizer=tokenizer, stop=stop)
    elif provider == ModelProvider.HLTCOE_LOCAL:
        from langchain_openai import ChatOpenAI

        client = ChatOpenAI(
            model_name=model_name,
            temperature=0,
            max_tokens=max_tokens,
            base_url="http://10.162.95.158:4000/v1",
            stop=stop,
        )
    elif provider == ModelProvider.FROM_ENV:
        from langchain_openai import ChatOpenAI

        client = ChatOpenAI(
            model_name=model_name,
            temperature=0,
            max_tokens=10,
            base_url=os.environ.get("BASE_URL"),
        )
    else:
        raise ValueError(f"Unsupported model provider: {provider}")

    CLIENT_CACHE[provider][model_and_kwargs] = client
    return client


_singleton_semaphore = None
DEFAULT_MAX_CONCURRENCY = 10  # max parallel requests to LLM API


def _get_global_semaphore(max_concurrency: Optional[int] = None) -> asyncio.Semaphore:
    """Get a global semaphore for limiting concurrency.

    Args:
        max_concurrency: Optional maximum concurrency limit. If None, uses the
            value from the ARGUE_MAX_CONCURRENCY environment variable or a default.
    Returns:
        An asyncio.Semaphore instance with the specified or default concurrency limit.
    """
    if max_concurrency is None:
        max_concurrency = int(
            os.environ.get("ARGUE_MAX_CONCURRENCY", DEFAULT_MAX_CONCURRENCY)
        )

    global _singleton_semaphore
    if _singleton_semaphore is None:
        _singleton_semaphore = asyncio.Semaphore(max_concurrency)
    return _singleton_semaphore


async def get_model_response(
    system_prompt: str,
    user_prompt: str,
    provider: str = ModelProvider.TOGETHER,
    model_name: Optional[str] = None,
    max_retries: int = 1,
    base_delay: float = 2.0,
    use_cache: bool = True,
    stop: Optional[List[str]] = None,
    max_tokens: Optional[int] = 10,
    modify: bool = True,
) -> Optional[str]:
    """Get a response from the specified model with retry logic.

    Args:
        system_prompt: The system prompt to use
        user_prompt: The user prompt to use
        provider: The model provider to use
        model_name: Optional specific model name
        max_retries: Maximum number of retries on failure
        base_delay: Base delay between retries (uses exponential backoff)
        use_cache: If allowing LLM API server to use cache
        stop: Optional list of stop sequences
        max_tokens: Maximum number of tokens to generate in the response
        modify: If True, modifies the model response to be uppercase

    Returns:
        The model's response

    Raises:
        ValueError: If an unsupported provider is specified
        RuntimeError: If max retries exceeded or invalid response received
    """
    for attempt in range(max_retries):
        try:
            model = get_model(provider, model_name, max_tokens=max_tokens, stop=stop)
            extra_body = {}
            if not use_cache:
                extra_body["cache"] = {"no-cache": True}

            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]

            # Disable LangSmith tracing (otherwise,
            # it's easy to hit LangSmith rate limits)
            with tracing_context(enabled=False):
                async with _get_global_semaphore():
                    response: BaseMessage = await model.ainvoke(
                        messages, extra_body=extra_body
                    )

            response_text = response.content.strip()
            if modify:
                response_text = response_text.upper()

            return response_text
        except ValueError:
            raise ValueError(f"Unsupported model provider: {provider}")
        except Exception as e:
            if "429" in str(e) and attempt < max_retries - 1:
                delay = base_delay * (2**attempt) + uniform(0, 0.1)
                logger.warning(f"Rate limit hit. Retrying in {delay:.2f} seconds...")
                time.sleep(delay)
                continue
            elif attempt < max_retries - 1:
                delay = base_delay + uniform(0, 0.1)
                logger.warning(f"Error: {str(e)}. Retrying in {delay:.2f} seconds...")
                time.sleep(delay)
                continue
            raise RuntimeError(
                f"Model response error after {max_retries} attempts: {str(e)}"
            )


def modify_model_response(
    response_text: str,
    answer_match_mode: str = AnswerMatchMode.CONTAINS,
    response_on_error: Optional[str] = None,
) -> Tuple[str, bool]:
    """Modify model response to be YES/NO.

    Args:
        response_text: The model output to verify
        answer_match_mode: How to match the response to YES/NO
        response_on_error: Optional response to return on malformed
            (non-YES/NO) responses (defaults to None)

    Returns:
        response_text: The model's response as "YES" or "NO"
        has_error: True if the response was malformed and
            the default response (response_on_error) was used

    Raises:
        ValueError: If model response is malformed
    """

    if answer_match_mode == AnswerMatchMode.STARTS_WITH:
        if len(response_text) > 3:
            if response_text.startswith("NO"):
                response_text = "NO"
            elif response_text.startswith("YES"):
                response_text = "YES"
    elif answer_match_mode == AnswerMatchMode.CONTAINS:
        if "NO" in response_text:
            response_text = "NO"
        elif "YES" in response_text:
            response_text = "YES"
    else:
        raise ValueError(f"Unsupported answer match mode: {answer_match_mode}")

    has_error = False
    if response_text not in ["YES", "NO"]:
        if response_on_error is not None:
            logger.warning(
                f"Invalid model response: {response_text}. Returning default response: {response_on_error}"
            )
            response_text = response_on_error
            has_error = True
        else:
            raise ValueError(
                f"Invalid model response: {response_text}. Expected YES or NO."
            )

    return response_text, has_error


def get_text_from_id_fast(
    docid: str, collection: str, collection_dir: Path = NEUCLIR_LOOKUP
) -> Tuple[Optional[str], Optional[str]]:
    """Get document text from ID using cached lookup.

    Args:
        docid: The document ID to look up
        collection: The collection ID (e.g., 'neuclir/1/zh')
        collection_dir: The path to the directory containing the collection

    Returns:
        A tuple of (title, text) if found, (None, None) if not found

    Note:
        Uses an in-memory cache to avoid repeated disk reads.
        The cache is shared across all instances using the function.
    """

    if Path(collection).exists():
        offset_reader = get_file_reader(collection)
        if docid in offset_reader:
            doc: Dict[str, str] = json.loads(offset_reader[docid])
            return doc.get("title", ""), doc["text"]

    collection = (
        collection.replace("zho", "zh").replace("fas", "fa").replace("rus", "ru")
    )
    mapping_file = os.path.join(
        collection_dir, f"doc_mapping_{collection.replace('/', '_')}.pkl"
    )

    # Load mapping if not already loaded
    if not hasattr(get_text_from_id_fast, "cache"):
        get_text_from_id_fast.cache = {}

    if collection not in get_text_from_id_fast.cache:
        with open(mapping_file, "rb") as f:
            logger.info(
                f"Loading collection '{collection}' from {mapping_file} and creating in-memory cache..."
            )
            get_text_from_id_fast.cache[collection] = pickle.load(f)
            logger.info(
                f"Done. Loaded {len(get_text_from_id_fast.cache[collection])} docs."
            )
    else:
        logger.info(f"Using cached lookup for collection: {collection}")

    doc = get_text_from_id_fast.cache[collection].get(docid)
    if doc:
        return doc["title"], doc["text"]
    return None, None


async def batch_model_responses(
    system_prompts: Union[str, List[str]],
    user_prompts: List[str],
    provider: str = ModelProvider.TOGETHER,
    model_name: Optional[str] = None,
    max_retries: int = 3,
    base_delay: float = 2.0,
    response_on_error: Optional[str] = None,
    use_cache: bool = True,
    stop: Optional[List[str]] = None,
    max_tokens: Optional[int] = 10,
    modify: bool = True,
) -> List[str]:
    """Get multiple YES/NO responses from the model in batches.

    Processes prompts in batches to avoid rate limits while maintaining efficiency.

    Args:
        system_prompts: The system prompt(s) to use for all queries
        user_prompts: List of user prompts to process
        provider: The model provider to use
        model_name: Name of the model to use (optional, defaults to provider's default)
        max_retries: Maximum number of retries on failure
        base_delay: Base delay between retries (uses exponential backoff)
        response_on_error: Optional response to return on malformed responses
        use_cache: If allowing LLM API server to use cache
        stop: Optional list of stop sequences
        max_tokens: Maximum number of tokens to generate in the response
        modify: If True, modifies the model responses to be YES/NO

    Returns:
        List of "YES"/"NO" responses matching the input prompts order

    Note:
        Uses batching to reduce API calls and includes rate limit handling.
        A small delay is added between batches to avoid overwhelming the API.
    """
    if provider == ModelProvider.YES:
        return ["YES"] * len(user_prompts)
    elif provider == ModelProvider.NO:
        return ["NO"] * len(user_prompts)

    if isinstance(system_prompts, str):
        system_prompts = [system_prompts] * len(user_prompts)
    elif isinstance(system_prompts, list):
        assert len(system_prompts) == len(
            user_prompts
        ), "If system_prompts is a list, it must match the length of user_prompts"

    raw_responses = await tqdm_asyncio.gather(
        *[
            get_model_response(
                system_prompt,
                user_prompt,
                provider,
                model_name,
                max_retries,
                base_delay,
                use_cache,
                max_tokens=max_tokens,
                stop=stop,
                modify=modify,
            )
            for user_prompt, system_prompt in zip(user_prompts, system_prompts)
        ],
        desc="Processing model responses",
    )

    if not modify:
        return raw_responses
    response_text = [
        modify_model_response(response, response_on_error=response_on_error)[0]
        for response in raw_responses
    ]

    return response_text


def load_jsonl(file_path: str) -> List[Dict]:
    """Load data from a JSONL file.

    Args:
        file_path: Path to the JSONL file to load

    Returns:
        List of dictionaries, one per line in the file

    Raises:
        FileNotFoundError: If the file doesn't exist
        json.JSONDecodeError: If the file contains invalid JSON
    """
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def save_jsonl(data: List[Dict], file_path: str) -> None:
    """Save data to a JSONL file.

    Args:
        data: List of dictionaries to save
        file_path: Path where the file should be saved

    Note:
        Creates parent directories if they don't exist.
        Uses UTF-8 encoding and preserves non-ASCII characters.
    """
    Path(file_path).parent.mkdir(exist_ok=True, parents=True)
    with open(file_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def load_nuggets(
    nuggets_file: Path,
    topic_id: Optional[str] = None,
    verbose: bool = False,
    filter_citations=True,
) -> NuggetBank:
    """
    Load nuggets from a file or directory and exposes them as a NuggetBank object.

    Args:
        nuggets_file: Path to the nuggets file or directory
        topic_id: The topic ID for which nuggets are to be loaded (optional).
        report: Report for which nuggets are being loaded
        verbose: If True, logs additional information during loading
        filter_citations: If True, filters out nuggets with empty citations

    Returns:
        NuggetBank: A bank of nuggets loaded from the specified file or directory

    Raises:
        ValueError: If the nuggets file format is unsupported or no nuggets are found
    """

    if verbose:
        logger.info(f"Loading nuggets from {nuggets_file}")
    if ".v3." in nuggets_file.name:
        nugget_bank = load_nugget_bank_json(nuggets_file)  # v3
    elif nuggets_file.name.endswith(".jsonl"):
        assert (
            topic_id is not None
        ), "topic_id must be provided for JSONL/v1-formatted nuggets"
        nugget_bank = open_nugget_file_v1(nuggets_file, topic_id, is_human=True)  # v1
    elif nuggets_file.name.endswith(".json"):
        nugget_bank = open_nugget_file_v2(  # v2
            nuggets_file,
            query_text="unknown",  # what is this about?
            is_human=True,
            test_collection=None,
        )
    else:
        raise ValueError("Unsupported nuggets file format.")

    nugget_bank = filter_empty_citations(nugget_bank, filter_citations)
    if nugget_bank is None or len(nugget_bank.nugget_bank) == 0:
        raise ValueError(f"No nuggets found in file {nuggets_file}")
    return nugget_bank


def load_nuggets_from_dir(
    nuggets_dir: Path, topic_id: Optional[str] = None, verbose: bool = False
) -> List[NuggetBank]:
    """Load nuggets from a directory.

    Args:
        nuggets_dir: Path to the directory containing nugget files
        topic_id: The topic_id for which nuggets are to be loaded (optional).
        verbose: If True, logs additional information during loading

    Returns:
        List of NuggetBank objects loaded from the specified directory
    """
    assert os.path.exists(nuggets_dir), f"Directory {nuggets_dir} does not exist"
    nuggets = []
    for nuggets_file in glob(os.path.join(nuggets_dir, "*.json")):
        nuggets.append(load_nuggets(Path(nuggets_file), topic_id, verbose))
    if not nuggets:
        logger.warning(f"No nuggets found for topic ID={topic_id}")
    return nuggets


def load_nuggets_json(
    nuggets_file: Path, report: Report, verbose: bool = False
) -> List[Dict[str, Any]]:
    """Load nuggets from a JSON file (v2 format).

    Args:
        nuggets_file: Path to the JSON file containing nuggets
        report: Report for which nuggets are being loaded
        verbose: If True, logs additional information during loading

    Returns:
        List of nuggets loaded from the file, each as a dictionary with keys:

    Raises:
        ValueError: If the nuggets file format is unsupported or no nuggets are found
    """
    nuggets = []
    nugget_questions_without_supporting_documents = 0
    nugget_answers_without_supporting_documents = 0
    query_id_to_find = report.metadata.topic_id
    if nuggets_file and os.path.exists(nuggets_file):
        if verbose:
            logger.info(f"Loading nuggets from {nuggets_file}")
        try:
            with open(nuggets_file, "r") as f:
                nugget_file_content = f.read()
                query_id = get_query_id_from_file_name(nuggets_file)
                nugget_file_json = json.loads(nugget_file_content)

                # expected input format:
                # question
                # 0 - type
                # 1 - {answer: str, citations: [str]}

                # expected output format:
                # query_id
                # info
                #   aggregator type
                # gold answers[]
                #   answer
                #   citations[]
                for question_text, answers in nugget_file_json.items():
                    item = {
                        "query_id": query_id,
                        "question_text": question_text,
                        "gold_answers": [],
                    }
                    aggregator_type = answers[0]
                    item["info"] = {
                        "aggregator_type": aggregator_type,
                    }

                    nugget_has_supporting_documents = False
                    for answer, citations in answers[1].items():
                        if citations:
                            nugget_has_supporting_documents = True
                            gold_answer = {"answer": answer, "citations": citations}
                            item["gold_answers"].append(gold_answer)
                        else:
                            nugget_answers_without_supporting_documents += 1
                    if nugget_has_supporting_documents:
                        nuggets.append(item)
                    else:
                        nugget_questions_without_supporting_documents += 1

                if not nuggets:
                    raise ValueError(
                        f"No nuggets found for query_id {query_id_to_find} in file {nuggets_file}"
                    )

                if str(nuggets[0]["query_id"]) == str(query_id_to_find):
                    if verbose:
                        logger.info(
                            f"Found matching nuggets for report {query_id_to_find}"
                        )
                        logger.info(f"Loaded {len(nuggets)} nuggets")
                if verbose:
                    if nugget_questions_without_supporting_documents > 0:
                        logger.warning(
                            f"{nugget_questions_without_supporting_documents} nugget questions without supporting documents"
                        )
                    if nugget_answers_without_supporting_documents > 0:
                        logger.warning(
                            f"{nugget_answers_without_supporting_documents} nugget answers without supporting documents"
                        )
        except Exception as e:
            if verbose:
                logger.error(f"Failed to load nuggets: {str(e)}")
            raise
    return nuggets


def load_nuggets_jsonl(
    nuggets_file: Path, report: Report, verbose: bool = False
) -> List[Dict[str, Any]]:
    """Load nuggets from a JSONL file (v1 format).

    Args:
        nuggets_file: Path to the JSONL file containing nuggets
        report: Report for which nuggets are being loaded
        verbose: If True, logs additional information during loading

    Returns:
        List of nuggets loaded from the file, each as a dictionary with keys:

    Raises:
        ValueError: If the nuggets file format is unsupported or no nuggets are found
    """
    nuggets = []
    nugget_questions_without_supporting_documents = 0
    nugget_answers_without_supporting_documents = 0
    query_id_to_find = report.metadata.topic_id
    if nuggets_file and os.path.exists(nuggets_file):
        if verbose:
            logger.info(f"Loading nuggets from {nuggets_file}")
        try:
            with open(nuggets_file, "r") as f:
                for line in f:
                    if not line.strip():
                        continue
                    nuggets_data = json.loads(line)
                    if str(nuggets_data["query_id"]) == str(query_id_to_find):
                        if verbose:
                            logger.info(
                                f"Found matching nuggets for report {query_id_to_find}"
                            )
                            logger.info(f"Loaded {len(nuggets_data['items'])} nuggets")
                        nuggets = nuggets_data["items"]
                        filtered_nuggets = []
                        for nugget in nuggets:
                            if (
                                "info" not in nugget
                                or "aggregator_type" not in nugget["info"]
                            ):
                                raise ValueError(
                                    f"Nugget {nugget['question_text']} does not have 'info' or 'aggregator_type' key. "
                                    "Each nugget must contain an 'info' dictionary with key 'aggregator_type' (AND, OR)"
                                )
                            nugget_has_supporting_documents = False
                            filtered_gold_answers = []
                            for ans in nugget["gold_answers"]:
                                if "citations" not in ans:
                                    raise ValueError(
                                        f"Nugget {nugget['question_text']} does not have 'citations' key in gold answers. "
                                        "Each gold answer must contain a 'citations' list."
                                    )
                                if ans["citations"]:
                                    nugget_has_supporting_documents = True
                                    filtered_gold_answers.append(ans)
                                else:
                                    nugget_answers_without_supporting_documents += 1
                            nugget["gold_answers"] = filtered_gold_answers
                            if nugget_has_supporting_documents:
                                filtered_nuggets.append(nugget)
                        nuggets = filtered_nuggets

                if not nuggets:
                    raise ValueError(
                        f"No nuggets found for query_id {query_id_to_find} in file {nuggets_file}"
                    )
        except Exception as e:
            if verbose:
                logger.error(f"Failed to load nuggets: {str(e)}")
            raise

    if verbose:
        if nugget_questions_without_supporting_documents > 0:
            logger.warning(
                f"{nugget_questions_without_supporting_documents} nugget questions without supporting documents"
            )
        if nugget_answers_without_supporting_documents > 0:
            logger.warning(
                f"{nugget_answers_without_supporting_documents} nugget answers without supporting documents"
            )
    return nuggets


def get_doc_id_to_nuggets_mapping(
    nuggets: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Obtain a mapping from documents to nuggets answered by those documents

    Args:
        nuggets: List of nuggets, each containing gold answers with citations

    Returns:
        A dictionary mapping document IDs to lists of nuggets that answer questions
        in those documents. Each nugget contains its question text and gold answers.
    """
    doc_to_nugget_mapping = {}
    for nugget in nuggets:
        for gold_answer in nugget["gold_answers"]:
            for doc_id in gold_answer["citations"]:
                if doc_id not in doc_to_nugget_mapping:
                    doc_to_nugget_mapping[doc_id] = []
                doc_to_nugget_mapping[doc_id].append(nugget)
    return doc_to_nugget_mapping


def v3_to_v1(nugget_questions: List[NuggetQuestion]) -> List[Dict[str, Any]]:
    """Convert a list of NuggetQuestion objects to a list of dictionaries.

    Args:
        nugget_questions: List of NuggetQuestion objects to convert

    Returns:
        List of dictionaries representing the NuggetQuestion objects
    """
    return [question_nugget_to_dict(nugget) for nugget in nugget_questions]


def flatten_banks_to_questions(nuggetbanks: List[NuggetBank]) -> List[NuggetQuestion]:
    """Turn a list of NuggetBank objects into a flat list of NuggetQuestion objects.

    Args:
        nuggetbanks: List of NuggetBank objects to flatten

    Returns:
        List of NuggetQuestion objects extracted from the NuggetBank objects
    """
    flattened_nuggets = [nuggetbank.nuggets_as_list() for nuggetbank in nuggetbanks]
    flattened_nuggets = [nugget for nugget in flattened_nuggets if nugget is not None]
    return [question for nugget in flattened_nuggets for question in nugget]


def load_nugget_questions(
    nuggets_file: Path, topic_id: Optional[str] = None, verbose: bool = False
) -> List[NuggetQuestion]:
    """Load a set of nuggets from a file or directory as a list of NuggetQuestions.

    Args:
        nuggets_file: Path to the nuggets file or directory
        topic_id: The topic ID for which nuggets are to be loaded (optional).
        verbose: If True, logs additional information during loading

    Returns:
        List of NuggetQuestion objects loaded from the specified file or directory

    Raises:
        ValueError: If the nuggets file format is unsupported or no nuggets are found
    """
    if nuggets_file.is_dir():
        nuggetbanks: List[NuggetBank] = load_nuggets_from_dir(
            nuggets_file, topic_id, verbose
        )
        if topic_id is not None:
            nuggetbanks = [nb for nb in nuggetbanks if nb.query_id == topic_id]
        return flatten_banks_to_questions(nuggetbanks)
    else:
        nuggetbank = load_nuggets(nuggets_file, topic_id, verbose)
        nuggetbank = nuggetbank.nuggets_as_list()
        if not nuggetbank:
            raise ValueError(f"No nuggets found in file {nuggets_file}")
        return nuggetbank


def truncate_report(
    report: Report,
    max_chars: int = DEFAULT_REPORT_MAX_CHARS,
    verbose: bool = False,
) -> Report:
    """Truncate the text of a report to a maximum number of characters.

    Args:
        report: The Report object to truncate
        max_chars: Maximum number of characters to keep in the report
        verbose: If True, logs information about the truncation process

    Returns:
        The truncated Report object with responses and references updated
    """
    topic_id = report.metadata.topic_id
    run_id = report.metadata.run_id
    new_responses = []
    new_references = set()
    orig_char_count = 0
    new_char_count = 0
    for response in report.responses:
        orig_char_count += len(response.text)
        if new_char_count + len(response.text) <= max_chars:
            new_responses.append(response)
            # sent["citations"] can be a dictionary or set
            new_references |= {el for el in response.citations}
            new_char_count += len(response.text)
    report.responses = new_responses
    report.references = list(new_references)
    if verbose:
        logger.info(
            f"Truncated report for run_id={run_id} and topic_id={topic_id} "
            + f"from {orig_char_count} to {new_char_count} characters (max={max_chars})"
        )
    if not report.responses:
        logger.warning(
            f"Truncated report for run_id={run_id} and topic_id={topic_id} "
            + "has no remaining content after truncation. This likely means a "
            + "single sentence contained more than the maximum number of characters "
            + f"({max_chars}). Consider using shorter sentences."
        )
    return report
