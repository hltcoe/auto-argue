from enum import Enum
from pydantic import BaseModel, model_validator
from typing import Optional
from typing_extensions import Self

from auto_argue.utils import JudgmentType
from auto_argue.prompts.check_negative import (
    DEFAULT_SYSTEM_PROMPT as NEGATIVE_ASSERTION_DEFAULT_SYSTEM_PROMPT,
)
from auto_argue.prompts.check_negative import (
    DEFAULT_USER_PROMPT as NEGATIVE_ASSERTION_DEFAULT_USER_PROMPT,
)
from auto_argue.prompts.check_negative import NEGATIVE_ASSERTION_DEFAULT_RESPONSE
from auto_argue.prompts.requires_citation import (
    DEFAULT_SYSTEM_PROMPT as REQUIRES_CITATION_DEFAULT_SYSTEM_PROMPT,
)
from auto_argue.prompts.requires_citation import (
    DEFAULT_USER_PROMPT as REQUIRES_CITATION_DEFAULT_USER_PROMPT,
)
from auto_argue.prompts.requires_citation import REQUIRES_CITATION_DEFAULT_RESPONSE
from auto_argue.prompts.sentence_answers_question import (
    DEFAULT_SYSTEM_PROMPT as SENTENCE_ANSWERS_QUESTION_DEFAULT_SYSTEM_PROMPT,
)
from auto_argue.prompts.sentence_answers_question import (
    DEFAULT_USER_PROMPT as SENTENCE_ANSWERS_QUESTION_DEFAULT_USER_PROMPT,
)
from auto_argue.prompts.sentence_answers_question import (
    SENTENCE_ANSWERS_QUESTION_DEFAULT_RESPONSE,
)
from auto_argue.prompts.document_answers_question import (
    DEFAULT_SYSTEM_PROMPT as DOCUMENT_ANSWERS_QUESTION_DEFAULT_SYSTEM_PROMPT,
)
from auto_argue.prompts.document_answers_question import (
    DEFAULT_USER_PROMPT as DOCUMENT_ANSWERS_QUESTION_DEFAULT_USER_PROMPT,
)
from auto_argue.prompts.document_answers_question import (
    DOCUMENT_ANSWERS_QUESTION_DEFAULT_RESPONSE,
)
from auto_argue.prompts.first_instance import (
    DEFAULT_SYSTEM_PROMPT as FIRST_INSTANCE_DEFAULT_SYSTEM_PROMPT,
)
from auto_argue.prompts.first_instance import (
    DEFAULT_USER_PROMPT as FIRST_INSTANCE_DEFAULT_USER_PROMPT,
)
from auto_argue.prompts.first_instance import FIRST_INSTANCE_DEFAULT_RESPONSE
from auto_argue.prompts.check_relevance import (
    DEFAULT_SYSTEM_PROMPT as CITED_DOCUMENT_RELEVANCE_DEFAULT_SYSTEM_PROMPT,
)
from auto_argue.prompts.check_relevance import (
    DEFAULT_USER_PROMPT as CITED_DOCUMENT_RELEVANCE_DEFAULT_USER_PROMPT,
)
from auto_argue.prompts.check_relevance import CITED_DOCUMENT_RELEVANCE_DEFAULT_RESPONSE
from auto_argue.prompts.sentence_attested import (
    DEFAULT_SYSTEM_PROMPT as SENTENCE_ATTESTED_DEFAULT_SYSTEM_PROMPT,
)
from auto_argue.prompts.sentence_attested import (
    DEFAULT_USER_PROMPT as SENTENCE_ATTESTED_DEFAULT_USER_PROMPT,
)
from auto_argue.prompts.sentence_attested import SENTENCE_ATTESTED_DEFAULT_RESPONSE


class DefaultResponse(Enum):
    """Enum for default prompt responses."""

    YES = "YES"
    NO = "NO"


def get_default_response(
    response_str_or_none: Optional[str],
) -> Optional[DefaultResponse]:
    """Get the default response enum from a string or None."""
    if response_str_or_none is None:
        return None
    response_str = response_str_or_none.upper()
    if response_str == "YES":
        return DefaultResponse.YES
    elif response_str == "NO":
        return DefaultResponse.NO
    else:
        raise ValueError(f"Invalid default response: {response_str}")


class PromptConfig(BaseModel):
    """Configuration for prompts."""

    judgment_type: JudgmentType
    user_prompt: str
    system_prompt: str
    default_response: Optional[DefaultResponse] = None


class BasePromptConfig(PromptConfig):
    def __init__(self, **data):
        super().__init__(**data)

    @model_validator(mode="after")
    def validate_user_prompt(self) -> Self:
        """Validate the user prompt."""
        if "{sentence}" not in self.user_prompt:
            raise ValueError(
                f"{self.judgment_type} user prompts must contain the placeholder for the sentence text named "
                "'{sentence}'"
            )
        return self


class NegativeAssertionPromptConfig(BasePromptConfig):
    """Configuration for negative assertion prompts."""

    system_prompt: str = NEGATIVE_ASSERTION_DEFAULT_SYSTEM_PROMPT
    default_response: Optional[DefaultResponse] = get_default_response(
        NEGATIVE_ASSERTION_DEFAULT_RESPONSE
    )

    def __init__(self, **data):
        super().__init__(
            judgment_type=JudgmentType.NEGATIVE_ASSERTION,
            user_prompt=NEGATIVE_ASSERTION_DEFAULT_USER_PROMPT,
            **data,
        )


class RequiresCitationPromptConfig(BasePromptConfig):
    """Configuration for requires citation prompts."""

    system_prompt: str = REQUIRES_CITATION_DEFAULT_SYSTEM_PROMPT
    default_response: Optional[DefaultResponse] = get_default_response(
        REQUIRES_CITATION_DEFAULT_RESPONSE
    )

    def __init__(self, **data):
        super().__init__(
            judgment_type=JudgmentType.REQUIRES_CITATION,
            user_prompt=REQUIRES_CITATION_DEFAULT_USER_PROMPT,
            **data,
        )


class FirstInstancePromptConfig(BasePromptConfig):
    """Configuration for first instance prompts."""

    system_prompt: str = FIRST_INSTANCE_DEFAULT_SYSTEM_PROMPT
    default_response: Optional[DefaultResponse] = get_default_response(
        FIRST_INSTANCE_DEFAULT_RESPONSE
    )

    def __init__(self, **data):
        super().__init__(
            judgment_type=JudgmentType.FIRST_INSTANCE,
            user_prompt=FIRST_INSTANCE_DEFAULT_USER_PROMPT,
            **data,
        )


class SentenceAnswersQuestionPromptConfig(PromptConfig):
    """Configuration for sentence answers question prompts."""

    user_prompt: str = SENTENCE_ANSWERS_QUESTION_DEFAULT_USER_PROMPT
    system_prompt: str = SENTENCE_ANSWERS_QUESTION_DEFAULT_SYSTEM_PROMPT
    default_response: Optional[DefaultResponse] = get_default_response(
        SENTENCE_ANSWERS_QUESTION_DEFAULT_RESPONSE
    )

    def __init__(self, **data):
        super().__init__(judgment_type=JudgmentType.SENTENCE_ANSWERS_QUESTION, **data)

    @model_validator(mode="after")
    def validate_user_prompt(self) -> Self:
        """Validate the user prompt."""
        if "{sentence}" not in self.user_prompt:
            raise ValueError(
                "SENTENCE_ANSWERS_QUESTION user prompts must contain the placeholder for the sentence text named '{sentence}'"
            )
        if "{nugget_question}" not in self.user_prompt:
            raise ValueError(
                "SENTENCE_ANSWERS_QUESTION user prompts must contain the placeholder for the nugget question text named '{nugget_question}'"
            )
        if "{nugget_answer}" not in self.user_prompt:
            raise ValueError(
                "SENTENCE_ANSWERS_QUESTION user prompts must contain the placeholder for the nugget answer text named '{nugget_answer}'"
            )
        return self


class DocumentAnswersQuestionPromptConfig(PromptConfig):
    """Configuration for document answers question prompts.

    This can be used to assess document relevance (a document is
    relevant iff it answers a nugget question).
    """

    user_prompt: str = DOCUMENT_ANSWERS_QUESTION_DEFAULT_USER_PROMPT
    system_prompt: str = DOCUMENT_ANSWERS_QUESTION_DEFAULT_SYSTEM_PROMPT
    default_response: Optional[DefaultResponse] = get_default_response(
        DOCUMENT_ANSWERS_QUESTION_DEFAULT_RESPONSE
    )

    def __init__(self, **data):
        super().__init__(judgment_type=JudgmentType.DOCUMENT_ANSWERS_QUESTION, **data)

    @model_validator(mode="after")
    def validate_user_prompt(self) -> Self:
        """Validate the user prompt."""
        if "{document}" not in self.user_prompt:
            raise ValueError(
                "DOCUMENT_ANSWERS_QUESTION user prompts must contain the placeholder for the document text named '{document}'"
            )
        if "{nugget_question}" not in self.user_prompt:
            raise ValueError(
                "DOCUMENT_ANSWERS_QUESTION user prompts must contain the placeholder for the nugget question text named '{nugget_question}'"
            )
        if "{nugget_answer}" not in self.user_prompt:
            raise ValueError(
                "DOCUMENT_ANSWERS_QUESTION user prompts must contain the placeholder for the nugget answer text named '{nugget_answer}'"
            )
        return self


class CitedDocumentRelevancePromptConfig(BasePromptConfig):
    """Configuration for cited document relevance prompts."""

    system_prompt: str = CITED_DOCUMENT_RELEVANCE_DEFAULT_SYSTEM_PROMPT
    default_response: Optional[DefaultResponse] = get_default_response(
        CITED_DOCUMENT_RELEVANCE_DEFAULT_RESPONSE
    )

    def __init__(self, **data):
        super().__init__(
            judgment_type=JudgmentType.CITED_DOCUMENT_RELEVANCE,
            user_prompt=CITED_DOCUMENT_RELEVANCE_DEFAULT_USER_PROMPT,
            **data,
        )


class SentenceAttestedPromptConfig(PromptConfig):
    """Configuration for sentence attested prompts."""

    user_prompt: str = SENTENCE_ATTESTED_DEFAULT_USER_PROMPT
    system_prompt: str = SENTENCE_ATTESTED_DEFAULT_SYSTEM_PROMPT
    default_response: Optional[DefaultResponse] = get_default_response(
        SENTENCE_ATTESTED_DEFAULT_RESPONSE
    )

    def __init__(self, **data):
        super().__init__(judgment_type=JudgmentType.SENTENCE_ATTESTED, **data)

    @model_validator(mode="after")
    def validate_user_prompt(self) -> Self:
        """Validate the user prompt."""
        if "{sentence}" not in self.user_prompt:
            raise ValueError(
                "SENTENCE_ATTESTED user prompts must contain the placeholder for the sentence text named '{sentence}'"
            )
        if "{document}" not in self.user_prompt:
            raise ValueError(
                "SENTENCE_ATTESTED user prompts must contain the placeholder for the document text named '{document}'"
            )
        return self


class ArguePromptConfig(BaseModel):
    """Configuration for all ARGUE prompts."""

    negative_assertion: NegativeAssertionPromptConfig = NegativeAssertionPromptConfig()
    requires_citation: RequiresCitationPromptConfig = RequiresCitationPromptConfig()
    first_instance: FirstInstancePromptConfig = FirstInstancePromptConfig()
    cited_document_relevance: CitedDocumentRelevancePromptConfig = (
        CitedDocumentRelevancePromptConfig()
    )
    sentence_attested: SentenceAttestedPromptConfig = SentenceAttestedPromptConfig()
    sentence_answers_question: SentenceAnswersQuestionPromptConfig = (
        SentenceAnswersQuestionPromptConfig()
    )
    document_answers_question: DocumentAnswersQuestionPromptConfig = (
        DocumentAnswersQuestionPromptConfig()
    )


if __name__ == "__main__":
    # Example usage
    with open("prompt_config.json", "r") as f:
        import json

        config_data = json.load(f)
    config = ArguePromptConfig(**config_data)
    print(config)
