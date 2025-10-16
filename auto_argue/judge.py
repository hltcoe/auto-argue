import logging
import traceback

from collections import defaultdict

from dotenv import load_dotenv
from pathlib import Path
from pydantic import BaseModel
from tqdm.asyncio import tqdm_asyncio
from typing import Any, Dict, Iterable, List, Literal, Optional, Set, Tuple, Union
from .validation.nugget_data import NuggetQuestion

from .utils import (
    JudgmentType,
    Report,
    ReportResponse,
    ModelProvider,
    batch_model_responses,
    get_model_response,
    get_text_from_id_fast,
    modify_model_response,
    get_doc_id_to_nuggets_mapping,
    v3_to_v1,
    load_nugget_questions,
    NEUCLIR_LOOKUP,
)

from .prompts import (
    ArguePromptConfig,
    CitedDocumentRelevancePromptConfig,
    DocumentAnswersQuestionPromptConfig,
    FirstInstancePromptConfig,
    RequiresCitationPromptConfig,
    SentenceAnswersQuestionPromptConfig,
    SentenceAttestedPromptConfig,
)

# Configure logging
logger = logging.getLogger(__name__)
load_dotenv()


class Provenance(BaseModel):
    """Provenance information for a judgment."""

    doc_id: Optional[str] = None  # Document ID if applicable
    sentence: Optional[str] = None  # Sentence text if applicable
    run_id: Optional[str] = None  # Run ID if applicable
    sent_id: Optional[str] = None  # Sentence ID if applicable


class Response(BaseModel):

    judgment_type_id: JudgmentType


class FirstInstanceResponse(Response):
    """Response for the first instance check."""

    judgment_type_id: Literal[JudgmentType.FIRST_INSTANCE] = JudgmentType.FIRST_INSTANCE  # type: ignore
    is_first_instance: bool
    num_previous_sentences: int


class RequiresCitationResponse(Response):
    """Response for the requires citation check."""

    judgment_type_id: Literal[JudgmentType.REQUIRES_CITATION] = (  # type: ignore
        JudgmentType.REQUIRES_CITATION
    )
    requires_citation: bool


class SentenceAttestedResponse(Response):
    """Response for the sentence attested check."""

    judgment_type_id: Literal[JudgmentType.SENTENCE_ATTESTED] = (  # type: ignore
        JudgmentType.SENTENCE_ATTESTED
    )
    is_attested: bool


class SentenceAnswersQuestionResponse(Response):
    """Response for the sentence answers question check."""

    judgment_type_id: Literal[JudgmentType.SENTENCE_ANSWERS_QUESTION] = (  # type: ignore
        JudgmentType.SENTENCE_ANSWERS_QUESTION
    )
    matched_nuggets: List[Dict[str, Any]]  # List of matched nuggets with details


class DocumentAnswersQuestionResponse(Response):
    """Response for the document answers question check."""

    judgment_type_id: Literal[JudgmentType.DOCUMENT_ANSWERS_QUESTION] = (  # type: ignore
        JudgmentType.DOCUMENT_ANSWERS_QUESTION
    )
    matched_nuggets: List[Dict[str, Any]]  # List of matched nuggets with details
    doc_id: str
    doc_text: Optional[str] = None  # Optional document text for context


class CitedDocumentRelevanceResponse(Response):
    """Response for the cited document relevance check."""

    judgment_type_id: Literal[JudgmentType.CITED_DOCUMENT_RELEVANCE] = (  # type: ignore
        JudgmentType.CITED_DOCUMENT_RELEVANCE
    )
    doc_id: str
    is_relevant: bool


class Judgment(BaseModel):
    """A judgment for a sentence in the report."""

    judgment_type_id: JudgmentType
    response: Union[
        FirstInstanceResponse,
        RequiresCitationResponse,
        SentenceAttestedResponse,
        SentenceAnswersQuestionResponse,
        DocumentAnswersQuestionResponse,
        CitedDocumentRelevanceResponse,
    ]
    evaluator: str
    provenance: Provenance


class FirstInstanceJudgment(Judgment):
    """A judgment for the first instance check."""

    judgment_type_id: Literal[JudgmentType.FIRST_INSTANCE] = JudgmentType.FIRST_INSTANCE  # type: ignore

    @classmethod
    def from_lazy(
        cls,
        is_first_instance: bool,
        num_previous_sentences: int,
        evaluator: str,
        provenance: Provenance,
    ):
        return cls(
            judgment_type_id=JudgmentType.FIRST_INSTANCE,
            response=FirstInstanceResponse(
                is_first_instance=is_first_instance,
                num_previous_sentences=num_previous_sentences,
            ),
            evaluator=evaluator,
            provenance=provenance,
        )


class RequiresCitationJudgment(Judgment):
    """A judgment for the requires citation check."""

    judgment_type_id: Literal[JudgmentType.REQUIRES_CITATION] = (  # type: ignore
        JudgmentType.REQUIRES_CITATION
    )

    @classmethod
    def from_lazy(cls, requires_citation: bool, evaluator: str, provenance: Provenance):
        return cls(
            judgment_type_id=JudgmentType.REQUIRES_CITATION,
            response=RequiresCitationResponse(requires_citation=requires_citation),
            evaluator=evaluator,
            provenance=provenance,
        )


class SentenceAttestedJudgment(Judgment):
    """A judgment for the sentence attested check."""

    judgment_type_id: Literal[JudgmentType.SENTENCE_ATTESTED] = (  # type: ignore
        JudgmentType.SENTENCE_ATTESTED
    )

    @classmethod
    def from_lazy(cls, is_attested: bool, evaluator: str, provenance: Provenance):
        return cls(
            judgment_type_id=JudgmentType.SENTENCE_ATTESTED,
            response=SentenceAttestedResponse(is_attested=is_attested),
            evaluator=evaluator,
            provenance=provenance,
        )


class SentenceAnswersQuestionJudgment(Judgment):
    """A judgment for the sentence answers question check."""

    judgment_type_id: Literal[JudgmentType.SENTENCE_ANSWERS_QUESTION] = (  # type: ignore
        JudgmentType.SENTENCE_ANSWERS_QUESTION
    )

    @classmethod
    def from_lazy(
        cls,
        matched_nuggets: List[Dict[str, Any]],
        evaluator: str,
        provenance: Provenance,
    ):
        return cls(
            judgment_type_id=JudgmentType.SENTENCE_ANSWERS_QUESTION,
            response=SentenceAnswersQuestionResponse(matched_nuggets=matched_nuggets),
            evaluator=evaluator,
            provenance=provenance,
        )


class DocumentAnswersQuestionJudgment(Judgment):
    """A judgment for the document answers question check."""

    judgment_type_id: Literal[JudgmentType.DOCUMENT_ANSWERS_QUESTION] = (  # type: ignore
        JudgmentType.DOCUMENT_ANSWERS_QUESTION
    )

    @classmethod
    def from_lazy(
        cls,
        doc_id: str,
        matched_nuggets: List[Dict[str, Any]],
        evaluator: str,
        provenance: Provenance,
        doc_text: Optional[str] = None,
    ):
        return cls(
            judgment_type_id=JudgmentType.DOCUMENT_ANSWERS_QUESTION,
            response=DocumentAnswersQuestionResponse(
                matched_nuggets=matched_nuggets, doc_id=doc_id, doc_text=doc_text
            ),
            evaluator=evaluator,
            provenance=provenance,
        )


class CitedDocumentRelevanceJudgment(Judgment):
    """A judgment for the cited document relevance check."""

    judgment_type_id: Literal[JudgmentType.CITED_DOCUMENT_RELEVANCE] = (  # type: ignore
        JudgmentType.CITED_DOCUMENT_RELEVANCE
    )

    @classmethod
    def from_lazy(
        cls, doc_id: str, is_relevant: bool, evaluator: str, provenance: Provenance
    ):
        return cls(
            judgment_type_id=JudgmentType.CITED_DOCUMENT_RELEVANCE,
            response=CitedDocumentRelevanceResponse(
                doc_id=doc_id, is_relevant=is_relevant
            ),
            evaluator=evaluator,
            provenance=provenance,
        )


class SentenceJudgments(BaseModel):
    """A response for a sentence in the report."""

    segment_type: str = "sentence"
    text: str
    citations: List[Dict[str, str]] = []
    judgments: List[
        Union[
            FirstInstanceJudgment,
            RequiresCitationJudgment,
            SentenceAttestedJudgment,
            SentenceAnswersQuestionJudgment,
            CitedDocumentRelevanceJudgment,
        ]
    ] = []

    @classmethod
    def empty_response(cls, sentence: str) -> "SentenceJudgments":
        """Create an empty response for a sentence.

        Args:
            sentence: The sentence text to initialize the response with.

        Returns:
            A SentenceJudgments object with the sentence text and empty lists for citations and judgments.
        """
        return cls(text=sentence, citations=[], judgments=[])

    @classmethod
    async def async_empty_response(cls, sentence: str) -> "SentenceJudgments":
        """Create an empty response for a sentence.

        Args:
            sentence: The sentence text to initialize the response with.

        Returns:
            A SentenceJudgments object with the sentence text and empty lists for citations and judgments.
        """
        return cls(text=sentence, citations=[], judgments=[])


class DocumentJudgments(BaseModel):
    """Judgments associated with a single document (cited by a report)."""

    segment_type: str = "document"
    doc_id: str
    text: Optional[str] = None
    # Note: these are citations that a document *itself* might bear
    citations: List[Dict[str, str]] = []
    judgments: List[
        Union[
            DocumentAnswersQuestionJudgment,
            CitedDocumentRelevanceJudgment,
        ]
    ] = []

    @classmethod
    def empty_response(
        cls, doc_id: str, text: Optional[str] = None
    ) -> "DocumentJudgments":
        """Create an empty response for a document.

        Args:
            doc_id: The document ID to initialize the response with.
            text: The document text to initialize the response with.

        Returns:
            A DocumentJudgments object with the document text and empty lists for citations and judgments.
        """
        return cls(doc_id=doc_id, text=text, citations=[], judgments=[])

    @classmethod
    async def async_empty_response(
        cls, doc_id: str, text: Optional[str] = None
    ) -> "DocumentJudgments":
        """Create an empty response for a document.

        Args:
            doc_id: The document ID to initialize the response with.
            text: The document text to initialize the response with.

        Returns:
            A DocumentJudgments object with the sentence text and empty lists for citations and judgments.
        """
        return cls(doc_id=doc_id, text=text, citations=[], judgments=[])


class JudgedReport(BaseModel):
    """A report with judgments."""

    report: Report
    # Judgments relating to a specific sentence in the report
    sentence_judgments: List[SentenceJudgments] = []
    # Judgments relating to a specific document cited by the report
    # (N.B. judgments involving both a sentence and a cited document
    # are considered sentence judgments)
    citation_judgments: List[DocumentJudgments] = []


def extract_citation_texts(
    sentence_number: int,
    response: ReportResponse,
    collection_ids: List[str],
    collection_dir: Path = NEUCLIR_LOOKUP,
) -> List[Dict[str, str]]:
    """Get the texts of cited documents

    Args:
        sentence_number: The index of the sentence in the report.
        response: The response object containing citations.
        collection_ids: List of collections to search for documents.

    Returns:
        List of dictionaries with document IDs and their corresponding texts.
    """
    # Extract citation texts from the sentence data
    if not response.citations:
        return []

    citations = []
    if isinstance(response.citations, list) or isinstance(response.citations, set):
        doc_ids_to_find = response.citations
    elif isinstance(response.citations, dict):
        doc_ids_to_find = list(response.citations.keys())
    else:
        logger.warning(
            f"Unexpected citation format in sentence {sentence_number + 1}. Citations for this sentence will not be processed!"
        )
        doc_ids_to_find = []

    for doc_id in sorted(doc_ids_to_find):
        found = False
        for cid in collection_ids:
            title, text = get_text_from_id_fast(doc_id, cid, collection_dir)
            if title is not None and text is not None:
                found = True
                doc_text = f"Title: {title}\n\nContent: {text}"
                citations.append({"doc_id": doc_id, "text": doc_text})
                break  # Found the document, no need to check other collections
        if not found:
            logger.warning(
                f"Could not find document with ID {doc_id} in collections: {collection_ids}"
            )
            # If the document is not found, we still include it
            # in the citations list with an empty text
            citations.append({"doc_id": doc_id, "text": ""})

    # assert we found all the citations
    assert len(citations) == len(
        response.citations
    ), f"Expected {len(response.citations)} citations, but found {len(citations)}"

    return citations


async def check_first_instance(
    prompt_config: FirstInstancePromptConfig,
    previous_sentences: List[str],
    provider: str,
    sentence: str,
    model_name: Optional[str] = None,
    disable_cache: bool = False,
) -> str:
    """Determine whether a report sentence is the first instance of a claim.

    Args:
        prompt_config: The prompt configuration to use for this check.
        previous_sentences: List of previous sentences in the report.
        provider: The model provider to use.
        sentence: The text of the sentence to check.
        model_name: Optional specific model name.
        disable_cache: Whether to disable LLM API server prompt caching.

    Returns:
        A string indicating whether the sentence is the first instance of a claim.
    """
    is_first = await get_model_response(
        prompt_config.system_prompt,
        prompt_config.user_prompt.format(
            sentence=sentence,
            previous_sentences="\n".join(previous_sentences),
        ),
        provider=provider,
        model_name=model_name,
        use_cache=not disable_cache,
    )
    is_first, has_error = modify_model_response(
        is_first,
        response_on_error=(
            prompt_config.default_response.value
            if prompt_config.default_response
            else None
        ),
    )
    return is_first


def check_document_relevancy(
    prompt_config: CitedDocumentRelevancePromptConfig,  # currently not used
    citations: List[Dict[str, str]],
    doc_id_to_nuggets: Dict[str, List[Dict[str, Any]]],
) -> List[CitedDocumentRelevanceJudgment]:
    """Check whether each of a collection of cited documents is relevant

    A citation is relevant iff it supports a nugget

    Args:
        prompt_config: The prompt configuration to use for this check.
        citations: List of citations to check.
        doc_id_to_nuggets: Mapping from document IDs to lists of nuggets.

    Returns:
        List of CitedDocumentRelevanceJudgment objects indicating the relevance of each citation.
    """
    relevancy_judgments = []
    for citation in citations:
        if doc_id_to_nuggets.get(citation["doc_id"], []):
            is_relevant = True
        else:
            is_relevant = False
        relevancy_judgments.append(
            CitedDocumentRelevanceJudgment.from_lazy(
                doc_id=citation["doc_id"],
                is_relevant=is_relevant,
                evaluator=ModelProvider.NULL,  # automatic check, so no provider
                provenance=Provenance(
                    doc_id=citation["doc_id"],
                ),
            )
        )
    return relevancy_judgments


async def check_nugget_matches(
    text: str,
    prompt_config: (
        SentenceAnswersQuestionPromptConfig | DocumentAnswersQuestionPromptConfig
    ),
    nuggets: List[Tuple[str, str, str]],
    provider: str = ModelProvider.HLTCOE_LOCAL,
    model_name: Optional[str] = None,
    disable_cache: bool = False,
) -> List[Set[Tuple[str, str, str]]]:
    """Check which nuggets a sentence answers.

    Args:
        sentence: The text to check (a sentence or a document)
        prompt_config: The prompt configuration to use
        nuggets: List of nuggets to check against
        provider: The model provider to use
        model_name: Optional specific model name
        disable_cache: Whether to disable LLM API server prompt caching

    Returns:
        List of matched nugget dictionaries, each containing:
        - question_text: The nugget question
        - matched_answer: The specific answer that matched
        - importance: The importance level of the nugget

    Note:
        A sentence can match multiple nuggets, but each nugget is only counted once
        even if multiple gold answers match.
    """
    user_prompts = []
    for q, a, importance in nuggets:
        # TODO: we can likely save a bunch on API calls here by including
        # all answers in a single prompt
        if isinstance(prompt_config, DocumentAnswersQuestionPromptConfig):
            # For document answers question, we need to include the document text
            user_prompts.append(
                prompt_config.user_prompt.format(
                    document=text.replace("\n", " "), nugget_question=q, nugget_answer=a
                )
            )
        elif isinstance(prompt_config, SentenceAnswersQuestionPromptConfig):
            user_prompts.append(
                prompt_config.user_prompt.format(
                    sentence=text, nugget_question=q, nugget_answer=a
                )
            )
        else:
            raise ValueError(
                f"Unsupported prompt configuration type: {type(prompt_config)}"
            )

    if not user_prompts:
        return []

    responses = await batch_model_responses(
        prompt_config.system_prompt,
        user_prompts,
        provider,
        model_name,
        response_on_error=(
            prompt_config.default_response.value
            if prompt_config.default_response
            else None
        ),
        use_cache=not disable_cache,
    )

    matched_nuggets = set()
    for response, nugget_tuple in zip(responses, nuggets):
        if response == "YES":
            matched_nuggets.add(nugget_tuple)

    return list(matched_nuggets)


async def check_requires_citation(
    prompt_config: RequiresCitationPromptConfig,
    provider: str,
    sentence: str,
    model_name: Optional[str] = None,
    disable_cache: bool = False,
) -> str:
    """Check whether a sentence requires citation.

    Args:
        prompt_config: The prompt configuration to use for this check.
        provider: The model provider to use.
        sentence: The text of the sentence to check.
        model_name: Optional specific model name.
        disable_cache: Whether to disable LLM API server prompt caching.

    Returns:
        A binary response indicating whether the sentence requires citation.
    """
    # For non-negative statements without citations
    requires_cite = await get_model_response(
        prompt_config.system_prompt,
        prompt_config.user_prompt.format(sentence=sentence),
        provider=provider,
        model_name=model_name,
        use_cache=not disable_cache,
    )
    requires_cite, has_error = modify_model_response(
        requires_cite,
        response_on_error=(
            prompt_config.default_response.value
            if prompt_config.default_response
            else None
        ),
    )
    return requires_cite


async def check_sentence_answers_question(
    prompt_config: SentenceAnswersQuestionPromptConfig,
    nuggets: List[Dict[str, Any]],
    provider: str,
    sentence: str,
    citations: Iterable[str],
    model_name: Optional[str] = None,
    always_check_all_nuggets: bool = False,
    disable_cache: bool = False,
) -> List[SentenceAnswersQuestionJudgment]:
    """Check whether a sentence correctly answers all nuggets supported by cited docs

    Args:
        prompt_config: The prompt configuration to use for this check.
        nuggets: List of nuggets to check against.
        provider: The model provider to use.
        sentence: The text of the sentence to check.
        citations: Iterable of document IDs that support the nuggets.
        model_name: Optional specific model name.
        disable_cache: Whether to disable LLM API server prompt caching.

    Returns:
        List of SentenceAnswersQuestionJudgment objects indicating the matched nuggets.
    """
    judgments = []
    nugget_to_doc_ids = defaultdict(set)
    doc_id_to_nuggets = defaultdict(set)
    unique_nuggets = set()  # unique question-answer pairs retained
    for citation in citations:
        for nugget in nuggets:
            # only retain answers that are cited in the document
            for gold_answer in nugget["gold_answers"]:
                nugget_tuple = (
                    nugget["question_text"],
                    gold_answer["answer"],
                    nugget["info"].get("importance"),
                )
                if citation in gold_answer["citations"] or always_check_all_nuggets:
                    unique_nuggets.add(nugget_tuple)
                    doc_id_to_nuggets[citation].add(nugget_tuple)
                    nugget_to_doc_ids[nugget_tuple].add(citation)

    unique_nuggets = list(unique_nuggets)

    if always_check_all_nuggets:
        assert len(unique_nuggets) == sum(
            len(nugget["gold_answers"]) for nugget in nuggets
        ), f'{len(unique_nuggets)} -- {sum(len(nugget["gold_answers"]) for nugget in nuggets)}'

    matched_nugget_tuples = sorted(
        await check_nugget_matches(
            sentence, prompt_config, unique_nuggets, provider, model_name, disable_cache
        )
    )
    # Broadcast each (q,a) response back to relevant documents
    for citation in citations:
        matched_nuggets = []
        # question -> all citation-supported answers
        question_to_answers = defaultdict(set)
        for nugget in matched_nugget_tuples:
            q, a, importance = nugget
            if nugget in doc_id_to_nuggets[citation] or always_check_all_nuggets:
                if (q, importance) not in question_to_answers:
                    question_to_answers[(q, importance)].add(a)
                elif a not in question_to_answers[(q, importance)]:
                    question_to_answers[(q, importance)].add(a)

        # all matched nuggets for this citation
        for (q, importance), answers in question_to_answers.items():
            if answers:
                matched_nuggets.append(
                    {
                        "question_text": q,
                        "matched_answer": list(answers),
                        "importance": importance,
                    }
                )
        # one SENTENCE_ANSWERS_QUESTION judgment per citation
        judgments.append(
            SentenceAnswersQuestionJudgment.from_lazy(
                matched_nuggets=matched_nuggets,
                evaluator=provider,
                provenance=Provenance(
                    doc_id=citation,
                ),
            )
        )
    return judgments


async def check_document_answers_question(
    prompt_config: DocumentAnswersQuestionPromptConfig,
    nuggets: List[Dict[str, Any]],
    provider: str,
    doc_id: str,
    doc_text: str,
    model_name: Optional[str] = None,
    disable_cache: bool = False,
) -> DocumentAnswersQuestionJudgment:
    """Check whether a document supports any answers from a given set of nuggets

    Args:
        prompt_config: The prompt configuration to use for this check.
        nuggets: List of nuggets to check against.
        provider: The model provider to use.
        doc_id: The ID of the document to check.
        doc_text: The text of the document to check.
        citations: Iterable of document IDs that support the nuggets.
        model_name: Optional specific model name.
        disable_cache: Whether to disable LLM API server prompt caching.

    Returns:
        A DocumentAnswersQuestionJudgment indicating which nuggets the document answers.
    """
    doc_id_to_nuggets = defaultdict(set)
    nugget_tuples = set()  # unique question-answer pairs retained
    for nugget in nuggets:
        for gold_answer in nugget["gold_answers"]:
            nugget_tuple = (
                nugget["question_text"],
                gold_answer["answer"],
                nugget["info"].get("importance"),
            )
            nugget_tuples.add(nugget_tuple)

    nugget_tuples = list(nugget_tuples)

    # Determine the matching nuggets
    matched_nugget_tuples = sorted(
        await check_nugget_matches(
            doc_text, prompt_config, nugget_tuples, provider, model_name, disable_cache
        )
    )
    # Group matched nuggets by question and importance
    question_to_answers = defaultdict(set)
    for nugget in matched_nugget_tuples:
        q, a, importance = nugget
        if nugget in doc_id_to_nuggets[doc_id]:
            if (q, importance) not in question_to_answers:
                question_to_answers[(q, importance)].add(a)
            elif a not in question_to_answers[(q, importance)]:
                question_to_answers[(q, importance)].add(a)

    # all matched nuggets for this document
    matched_nuggets = []
    for (q, importance), answers in question_to_answers.items():
        if answers:
            matched_nuggets.append(
                {
                    "question_text": q,
                    "matched_answer": list(answers),
                    "importance": importance,
                }
            )
    return DocumentAnswersQuestionJudgment.from_lazy(
        doc_id=doc_id,
        matched_nuggets=matched_nuggets,
        evaluator=provider,
        provenance=Provenance(
            doc_id=doc_id,
        ),
        # this can be supplied, but we omit it
        # to save space in the output
        doc_text=None,
    )


async def check_sentence_attested(
    sentence: str,
    prompt_config: SentenceAttestedPromptConfig,
    documents: List[str],
    provider: str = ModelProvider.HLTCOE_LOCAL,
    model_name: Optional[str] = None,
    disable_cache: bool = False,
) -> List[str]:
    """Check whether a sentence is attested by a set of documents

    Args:
        sentence: The sentence to check
        prompt_config: The prompt configuration to use
        citation_texts: List of citation texts to check against
        provider: The model provider to use
        model_name: Optional specific model name

    Returns:
        True if all citations are relevant, False if any citation is irrelevant
    """
    user_prompts = [
        prompt_config.user_prompt.format(sentence=sentence, document=doc_text)
        for doc_text in documents
    ]

    responses = await batch_model_responses(
        prompt_config.system_prompt,
        user_prompts,
        provider,
        model_name,
        response_on_error=(
            prompt_config.default_response.value
            if prompt_config.default_response
            else None
        ),
        use_cache=not disable_cache,
    )
    assert len(responses) == len(
        documents
    ), f"Expected {len(documents)} responses, but got {len(responses)}"
    return responses


async def process_with_citations(
    citations: List[Dict[str, str]],
    prompt_config: ArguePromptConfig,
    nuggets: List[Dict[str, Any]],
    doc_id_to_nuggets: Dict[str, List[Dict[str, Any]]],
    provider: str,
    sentence_judgments: SentenceJudgments,
    sentence: str,
    model_name: Optional[str] = None,
    always_check_all_nuggets: Optional[bool] = False,
    disable_cache: bool = False,
) -> SentenceJudgments:
    """Run ARGUE evaluation on a sentence with citations.

    Args:
        citations: List of citations for the sentence.
        prompt_config: The prompt configuration to use for the checks.
        nuggets: List of nuggets to check against.
        doc_id_to_nuggets: Mapping from document IDs to lists of nuggets.
        provider: The model provider to use.
        sentence_judgments: The SentenceJudgments object to populate with results.
        sentence: The text of the sentence to evaluate.
        model_name: Optional specific model name.
        disable_cache: Whether to disable LLM API server prompt caching.

    Returns:
        The updated SentenceJudgments object containing judgments for this sentence
    """
    # Add all citations to output
    sentence_judgments.citations = citations

    # Check whether each cited document is relevant
    relevancy_judgments: List[CitedDocumentRelevanceJudgment] = (
        check_document_relevancy(
            prompt_config.cited_document_relevance, citations, doc_id_to_nuggets
        )
    )
    sentence_judgments.judgments.extend(relevancy_judgments)

    relevant_citations = set()  # relevant citations for this sentence
    all_citations = dict()
    assert len(citations) == len(relevancy_judgments), (
        f"Expected number of citations and relevancy judgments to match, "
        f"but got {len(citations)} citations and {len(relevancy_judgments)} relevancy judgments."
    )
    for citation, relevancy_judgment in zip(citations, relevancy_judgments):
        citation_id = citation["doc_id"]
        all_citations[citation_id] = citation["text"]
        citation_is_relevant = relevancy_judgment.response.is_relevant
        if citation_is_relevant:
            relevant_citations.add(citation_id)

    # Since a document is considered relevant iff it supports at least one nugget,
    # there needs to be one SENTENCE_ANSWERS_QUESTION judgment per relevant citation.
    # We do this check *OUTSIDE* the loop over citations so that we don't make
    # duplicate calls if multiple relevant citations support the same nugget
    if relevant_citations or always_check_all_nuggets:
        sentence_answers_question_judgments = await check_sentence_answers_question(
            prompt_config.sentence_answers_question,
            nuggets,
            provider,
            sentence,
            (
                relevant_citations
                if not always_check_all_nuggets
                else set(all_citations.keys())
            ),
            model_name,
            always_check_all_nuggets,
            disable_cache,
        )
    else:
        sentence_answers_question_judgments = []

    # Verify that the sentence answers the nugget question(s) supported by the cited document(s)
    # (if the cited document is relevant). If not, we still need to check if the sentence is
    # attested in the document (this is done further below).
    for sentence_answers_question_judgment in sentence_answers_question_judgments:

        # Add the SENTENCE_ANSWERS_QUESTION judgment to the results
        sentence_judgments.judgments.append(sentence_answers_question_judgment)

        # Does this sentence answer at least one nugget question
        # supported by the cited document?
        answers_question = (
            len(sentence_answers_question_judgment.response.matched_nuggets) > 0
        )

        # sentences that don't answer any nugget questions associated
        # with the cited document still need to be assessed to determine
        # whether that document supports (=attests to) the sentence
        if not answers_question:
            citation_id = sentence_answers_question_judgment.provenance

    citations_in_collection = []  # citations in the collection are ones we can check
    citations_not_in_collection = (
        []
    )  # citations not in the collection are ones we cannot check
    for doc_id, doc_text in sorted(all_citations.items()):
        if doc_text.strip():
            citations_in_collection.append((doc_id, doc_text))
        else:
            citations_not_in_collection.append((doc_id, doc_text))

    # Check sentence attested for all non-empty documents
    sentence_attested = await check_sentence_attested(
        sentence,
        prompt_config.sentence_attested,
        [x[1] for x in citations_in_collection],  # just the document texts
        provider,
        model_name=model_name,
        disable_cache=disable_cache,
    )

    # Add sentence attested judgments for valid citations
    # (valid citations attest to the sentence if the LLM says so)
    assert len(sentence_attested) == len(
        citations_in_collection
    ), f"Expected {len(citations_in_collection)} sentence attested responses, but got {len(sentence_attested)}"
    for sentence_is_attested, citation in zip(
        sentence_attested, citations_in_collection
    ):
        sentence_judgments.judgments.append(
            SentenceAttestedJudgment.from_lazy(
                is_attested=sentence_is_attested == "YES",
                evaluator=provider,
                provenance=Provenance(doc_id=citation[0]),
            )
        )

    # Add sentence attested judgments for invalid citations
    # (invalid citations NEVER attest to the sentence)
    for citation in citations_not_in_collection:
        sentence_judgments.judgments.append(
            SentenceAttestedJudgment.from_lazy(
                is_attested=False,
                evaluator=provider,
                provenance=Provenance(doc_id=citation[0]),
            )
        )

    return sentence_judgments


async def process_without_citations(
    prompt_config: ArguePromptConfig,
    previous_sentences: Optional[List[str]],
    provider: str,
    sentence_judgments: SentenceJudgments,
    sentence: str,
    model_name: Optional[str] = None,
    disable_cache: bool = False,
) -> SentenceJudgments:
    """Run ARGUE evaluation on a sentence without citations.

    Args:
        prompt_config: The prompt configuration to use for the checks.
        previous_sentences: List of previous sentences in the report (for first instance checking).
        provider: The model provider to use.
        sentence_judgments: The SentenceJudgments object to populate with results.
        sentence: The text of the sentence to evaluate.
        model_name: Optional specific model name.
        disable_cache: Whether to disable LLM API server prompt caching.

    Returns:
        The updated SentenceJudgments object containing judgments for this sentence
    """

    # NOTE: per the framework, we would ordinarily check for negative assertions
    # here, but the data will not support evaluating negative assertions, so we
    # are leaving it unimplemented for now.
    requires_cite = await check_requires_citation(
        prompt_config.requires_citation,
        provider,
        sentence,
        model_name=model_name,
        disable_cache=disable_cache,
    )
    sentence_judgments.judgments.append(
        RequiresCitationJudgment.from_lazy(
            requires_citation=requires_cite == "YES",
            evaluator=provider,
            provenance=Provenance(sentence=sentence),
        )
    )

    if requires_cite == "YES":
        # This IS NOT the first sentence in the report
        if previous_sentences:
            is_first = await check_first_instance(
                prompt_config.first_instance,
                previous_sentences,
                provider,
                sentence,
                model_name=model_name,
                disable_cache=disable_cache,
            )
            sentence_judgments.judgments.append(
                FirstInstanceJudgment.from_lazy(
                    is_first_instance=is_first == "YES",
                    num_previous_sentences=len(previous_sentences),
                    evaluator=provider,
                    provenance=Provenance(sentence=sentence),
                )
            )
        # This IS the first sentence in the report
        else:
            sentence_judgments.judgments.append(
                FirstInstanceJudgment.from_lazy(
                    is_first_instance=True,
                    num_previous_sentences=0,
                    evaluator=provider,
                    provenance=Provenance(sentence=sentence),
                )
            )

    return sentence_judgments


async def evaluate_report_sentence(
    sentence: str,
    nuggets: List[Dict[str, Any]],
    prompt_config: ArguePromptConfig,
    doc_id_to_nuggets: Dict[str, List[Dict[str, Any]]],
    citations: Optional[List[Dict[str, str]]] = None,
    previous_sentences: Optional[List[str]] = None,
    provider: str = ModelProvider.HLTCOE_LOCAL,
    model_name: Optional[str] = None,
    always_check_all_nuggets: Optional[bool] = False,
    disable_cache: Optional[bool] = False,
    verbose: bool = False,
) -> SentenceJudgments:
    """Evaluate a single sentence according to the evaluation framework.

    The evaluation follows a decision tree based on whether the sentence has citations:
    1. For sentences with citations:
       - Checks if citations support the claim
       - Then checks for nugget matches if citations are relevant
    2. For sentences without citations:
       - Checks if citations are required
       - Considers if it's the first instance of a claim

    Args:
        sentence: The sentence to evaluate
        nuggets: List of nuggets to check against
        prompt_config: The ARGUE prompt configuration to use
        doc_id_to_nuggets: mapping from document IDs to nuggets attested in those documents
        citations: List of citations
        previous_sentences: List of sentences that came before this one (for first instance checking)
        provider: The model provider to use
        model_name: Optional specific model name
        disable_cache: Whether to disable LLM API server prompt caching
        verbose: Whether to log debug information

    Returns:
        A SentenceJudgments object containing all ARGUE judgments for the sentence
    """
    if verbose:
        logger.debug(f"Evaluating sentence: {sentence[:100]}...")

    results = SentenceJudgments.empty_response(sentence)
    disable_cache = disable_cache or False

    # Step 1: Check for citations
    has_citations = citations is not None and len(citations) > 0
    if verbose:
        logger.debug(f"Has citations: {has_citations}")
        if has_citations:
            logger.debug(f"Citations: {citations}")

    if has_citations:
        results = await process_with_citations(
            citations or [],
            prompt_config,
            nuggets,
            doc_id_to_nuggets,
            provider,
            results,
            sentence,
            model_name=model_name,
            always_check_all_nuggets=always_check_all_nuggets,
            disable_cache=disable_cache,
        )
    else:
        results = await process_without_citations(
            prompt_config,
            previous_sentences,
            provider,
            results,
            sentence,
            model_name=model_name,
            disable_cache=disable_cache,
        )

    if verbose:
        logger.debug(f"Sentence evaluation complete.")
    return results


async def evaluate_report(
    report: Report,
    nuggets_file: Path,
    collection_ids: List[str],
    collection_dir: Path = NEUCLIR_LOOKUP,
    prompt_config: ArguePromptConfig = ArguePromptConfig(),
    do_nugget_alignment_check: bool = False,
    always_check_all_nuggets: bool = False,
    provider: str = ModelProvider.HLTCOE_LOCAL,
    model_name: Optional[str] = None,
    disable_cache: bool = False,
    verbose: bool = False,
) -> JudgedReport:
    """Evaluate an entire report according to the evaluation framework.

    Processes each sentence in the report sequentially (required for first instance checking)
    and calculates overall metrics.

    Args:
        report: The report to evaluate, containing sentences and metadata
        nuggets_file: Path to nuggets (directory, JSON, or JSONL file)
        collection_ids: List of collection IDs to use for citation lookups
        collection_dir: Directory containing the collection(s)
        prompt_config: The prompt configuration to use
        do_nugget_alignment_check: Check which documents support which nuggets
            by querying the model, rather than looking up annotations.
        provider: The model provider to use
        model_name: Optional specific model name
        disable_cache: Whether to disable LLM API server prompt caching
        verbose: Whether to log debug information

    Returns:
        JudgedReport object containing:
        - team_id: The ID of the team that submitted the report
        - topic_id: The original request ID
        - run_id: The run ID
        - collection_ids: The collection IDs
        - judgments: List of judgments for each sentence
    """
    if verbose:
        logger.info(
            f"Starting evaluation of report for run_id={report.metadata.run_id} and topic_id={report.metadata.topic_id}"
        )

    results = []

    nugget_questions: List[NuggetQuestion] = load_nugget_questions(
        nuggets_file, report.metadata.topic_id, verbose
    )
    assert nugget_questions is not None, (
        f"Failed to load nugget questions from {nuggets_file}. "
        "Please ensure the file is in the correct format."
    )

    # Cop out from v3 back to v1 format.
    # TODO: this is very janky and we should probably fix it
    nuggets = v3_to_v1(nugget_questions)

    # Extract all sentences
    all_sentence_texts = [s.text for s in report.responses]
    if verbose:
        logger.info(f"Processing {len(report.responses)} sentences")

    # Extract all citations from the report
    if verbose:
        logger.info("Extracting citations from report sentences")

    all_citation_judgments = []
    if do_nugget_alignment_check and not always_check_all_nuggets:
        logger.info(
            "Nugget alignment check enabled. This will take longer as we will check which nuggets"
            + " are supported by which documents."
        )

        # Identify all citations in the report
        all_citations = dict()
        for i, response in enumerate(report.responses):
            citations = extract_citation_texts(
                i, response, collection_ids, collection_dir
            )
            for citation in citations:
                all_citations[citation["doc_id"]] = citation

        # Check each document to see if it answers any nugget questions
        document_answers_question_judgments = []
        for doc_id, citation in all_citations.items():
            document_answers_question_judgment = check_document_answers_question(
                prompt_config.document_answers_question,
                nuggets,
                provider,
                citation["doc_id"],
                citation["text"],
                model_name,
                disable_cache,
            )
            document_answers_question_judgments.append(
                document_answers_question_judgment
            )
        document_answers_question_judgments = await tqdm_asyncio.gather(
            *document_answers_question_judgments,
            desc=f"run_id={report.metadata.run_id}, topic_id={report.metadata.topic_id} | Processing citations...",
        )

        nugget_question_and_answer_to_docs = defaultdict(lambda: defaultdict(set))
        for document_answers_question_judgment in document_answers_question_judgments:
            if not isinstance(
                document_answers_question_judgment, DocumentAnswersQuestionJudgment
            ):
                raise TypeError(
                    f"Expected DocumentAnswersQuestionJudgment, got {type(document_answers_question_judgment)}"
                )
            # citation_judgments in principle will contain ALL document-level
            # judgments associated with a single document, but for now just
            # contains the one DocumentAnswersQuestionJudgment
            citation_judgments = DocumentJudgments.empty_response(
                document_answers_question_judgment.provenance.doc_id
            )
            citation_judgments.judgments.append(document_answers_question_judgment)
            all_citation_judgments.append(citation_judgments)

            # Create a mapping from a nugget question and answer to document IDs
            # that support that answer
            for nugget in document_answers_question_judgment.response.matched_nuggets:
                nugget_question_and_answer_to_docs[(nugget["question_text"])][
                    nugget["matched_answer"]
                ].add(document_answers_question_judgment.provenance.doc_id)

        # update nugget answer -> doc mappings based on the above judgments
        for nugget in nuggets:
            for answer in nugget["gold_answers"]:
                citations_to_add = nugget_question_and_answer_to_docs[
                    (nugget["question_text"])
                ][answer["answer"]]
                if citations_to_add:
                    answer["citations"] = sorted(
                        set(answer["citations"]) | citations_to_add
                    )

    doc_id_to_nuggets = get_doc_id_to_nuggets_mapping(nuggets)

    for i, response in enumerate(report.responses):
        if verbose:
            logger.info(f"Processing sentence {i+1}/{len(report.responses)}")
        try:
            citations = extract_citation_texts(
                i, response, collection_ids, collection_dir
            )
            result = evaluate_report_sentence(
                sentence=response.text,
                nuggets=nuggets,
                prompt_config=prompt_config,
                doc_id_to_nuggets=doc_id_to_nuggets,
                citations=citations if citations else None,
                previous_sentences=all_sentence_texts[:i] if i > 0 else None,
                provider=provider,
                model_name=model_name,
                always_check_all_nuggets=always_check_all_nuggets,
                disable_cache=disable_cache,
                verbose=verbose,
            )
            results.append(result)

        except Exception as e:
            if verbose:
                logger.error(f"Error processing sentence {i+1}: {str(e)}")
                # add traceback
                logger.error(f"Traceback: {traceback.format_exc()}")
            results.append(SentenceJudgments.async_empty_response(response.text))

    return JudgedReport(
        report=report,
        sentence_judgments=await tqdm_asyncio.gather(
            *results,
            desc=f"run_id={report.metadata.run_id}, topic_id={report.metadata.topic_id} | Processing sentences...",
        ),
        citation_judgments=all_citation_judgments,
    )
