from unittest.mock import AsyncMock, MagicMock, patch

# Suppress all RuntimeWarnings about unawaited coroutines - must be first
# Note: Some AsyncMock cleanup warnings may still appear from sys:1 during test teardown
# but don't affect test functionality
import pytest
from auto_argue.utils import (
    CLIENT_CACHE,
    DEFAULT_MODELS_BY_PROVIDER,
    ModelProvider,
    Report,
    batch_model_responses,
    get_model,
    get_model_response,
    load_jsonl,
    load_nuggets_from_dir,
    load_nuggets_json,
    load_nuggets_jsonl,
    load_nuggets,
)
from langchain_together import ChatTogether
from pathlib import Path

from auto_argue.validation.nugget_data import (
    Answer,
    Reference,
    filter_answers_with_no_references,
    NuggetBank,
    hash_answers,
    NuggetQuestion,
    filter_questions_with_no_answers,
)

AVENGERS_REPORT_TOPIC_ID = "300"


def test_nugget_conversion_v1_to_v3():
    def nugget_conversion_v1_to_v3(nugget_file_v1: Path, output_nugget_v3: Path):
        from auto_argue.validation.nugget_data_conversions_v1 import (
            convert_nugget_file_v1,
        )

        bank = convert_nugget_file_v1(nugget_file_v1, output_nugget_v3, is_human=True)

        print(bank.nugget_bank.keys)
        return True

    assert nugget_conversion_v1_to_v3(
        Path("assets/example_nuggets.jsonl"), Path("assets/example_nuggets.v3.json.gz")
    )


def test_nugget_conversion_v2_to_v3():
    def nugget_conversion_v2_to_v3(nugget_file_v2: Path, output_nugget_v3: Path):
        from auto_argue.validation.nugget_data_conversions_v2 import (
            convert_nugget_file_v2,
        )

        bank = convert_nugget_file_v2(
            nugget_file_v2,
            output_nugget_v3,
            is_human=True,
            query_id="300",
            query_text="dont know",
        )

        q1 = "How many years has it been since Japan had the same high suicide rate as it did during the COVID 19 pandemic?"
        a1 = "More than 10"
        r1 = "27164e1c-9793-4506-8069-cb44d5f967c3"
        assert q1 in bank.nugget_bank.keys()
        assert a1 in bank.nugget_bank[q1].answers.keys()
        assert len(bank.nugget_bank[q1].answers[a1].references) == 4
        assert r1 in set(r.doc_id for r in bank.nugget_bank[q1].answers[a1].references)

        return True

    assert nugget_conversion_v2_to_v3(
        Path("assets/nuggets_with_some_missing_citations_300.json"),
        Path("assets/nuggets_missing_300.v3.json.gz"),
    )


def test_create_answer():
    answer: Answer = Answer(answer="this is my answer")
    assert answer.answer == "this is my answer"
    answer.add_references(Reference(doc_id="doc_id_1"))
    assert answer.references[0].doc_id == "doc_id_1"


def test_create_answer_no_citations():
    answer: Answer = Answer(answer="this is my answer")
    assert answer.answer == "this is my answer"
    upd_answer = filter_answers_with_no_references(hash_answers([answer]))
    assert upd_answer == {}


def test_create_question():

    question = NuggetQuestion(query_id="300", question="What is the capital of France?")
    assert question.query_id == "300"
    assert question.question == "What is the capital of France?"
    assert question.answers is None  # No answers initially


def test_create_question_with_answers():

    question = NuggetQuestion(query_id="300", question="What is the capital of France?")
    question.add_answers(["Paris"])
    assert question.answers is not None
    assert "Paris" in question.answers
    assert question.answers["Paris"].references is None  # No references initially


def test_create_question_with_answers_and_references():

    question = NuggetQuestion(query_id="300", question="What is the capital of France?")
    question.add_answers(["Paris"])

    # Add references to the answer
    question.answers["Paris"].add_references(
        [Reference(doc_id="D1"), Reference(doc_id="D2")]
    )

    assert question.answers is not None
    assert "Paris" in question.answers
    assert len(question.answers["Paris"].references) == 2  # Two references added
    assert question.answers["Paris"].references[0].doc_id == "D1"
    assert question.answers["Paris"].references[1].doc_id == "D2"


def test_filter_answers_with_no_references():

    # Create answers with and without references
    answer_with_refs = Answer(answer="This is a valid answer")
    answer_with_refs.add_references([Reference(doc_id="D1")])

    answer_without_refs = Answer(answer="This answer has no references")

    # Filter answers
    filtered_answers = filter_answers_with_no_references(
        hash_answers([answer_with_refs, answer_without_refs])
    )

    # Check that only the answer with references is retained
    assert len(filtered_answers) == 1
    assert next(iter(filtered_answers.values())).answer == "This is a valid answer"


def test_filter_questions_with_no_answers():

    # Create questions with and without answers
    question_with_answers = NuggetQuestion(
        query_id="300", question="What is the capital of France?"
    )
    question_with_answers.add_answers(["Paris"])

    question_without_answers = NuggetQuestion(
        query_id="300", question="What is the capital of Germany?"
    )

    nuggetbank: NuggetBank = NuggetBank(query_id="300", title_query="Test Query")
    nuggetbank.add_nuggets([question_with_answers, question_without_answers])
    # Filter questions
    filtered_questions = filter_questions_with_no_answers(nuggetbank.nugget_bank)

    # Check that only the question with answers is retained
    assert len(filtered_questions) == 1
    assert (
        next(iter(filtered_questions.values())).question
        == "What is the capital of France?"
    )


def test_load_nugget_example():
    assert load_nuggets_jsonl(
        Path("assets/example_nuggets.jsonl"),
        Report(**load_jsonl("assets/example_input_one_only.jsonl")[0]),
        False,
    ) == [
        {
            "gold_answers": [
                {"answer": "3.7%", "citations": ["D1"]},
                {"answer": "about four percent", "citations": ["D2"]},
            ],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_test",
            "question_text": "How much did suicides rise by in 2020?",
        }
    ]


def test_load_nugget_example_with_one_missing_citation():
    assert load_nuggets_jsonl(
        Path("assets/example_nuggets_with_one_missing_citation.jsonl"),
        Report(**load_jsonl("assets/example_input_one_only.jsonl")[0]),
        False,
    ) == [
        {
            "gold_answers": [
                {"answer": "3.7%", "citations": ["D1"]}
            ],  # second answer is missing citation, shouldn't be loaded
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_test",
            "question_text": "How much did suicides rise by in 2020?",
        }
    ]


def test_load_nugget_example_with_all_citations_missing():
    with pytest.raises(ValueError) as e_info:
        load_nuggets_jsonl(
            Path("assets/example_nuggets_with_all_citations_missing.jsonl"),
            Report(**load_jsonl("assets/example_input_one_only.jsonl")[0]),
            False,
        )
    assert (
        str(e_info.value)
        == "No nuggets found for query_id 300 in file assets/example_nuggets_with_all_citations_missing.jsonl"
    )


def test_load_nugget_jsonl():
    assert load_nuggets_jsonl(
        Path("assets/avengers_nuggets_fix.jsonl"),
        Report(**load_jsonl("assets/avengers_report.jsonl")[0]),
        False,
    ) == [
        {
            "gold_answers": [{"answer": "2010", "citations": ["D1"]}],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_bcb4c843099c4f6688b8f4ff0be297e1",
            "question_text": "When did Avatar first become the highest grossing film?",
        },
        {
            "gold_answers": [
                {
                    "answer": "2019",
                    "citations": ["D1", "D2", "D3", "D8", "D10", "D12", "D13"],
                }
            ],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_7e37bab4e7bb4e02bf11a15cb636d24e",
            "question_text": "When did Avengers: Endgame become the highest grossing "
            "film?",
        },
        {
            "gold_answers": [
                {"answer": "July 2019", "citations": ["D3", "D12", "D13"]}
            ],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_c8279ff6b8864a98ba1b0221d2d77e6e",
            "question_text": "When did Avengers: Endgame become the highest grossing "
            "film?",
        },
        {
            "gold_answers": [{"answer": "July 20, 2019", "citations": ["D3"]}],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_7f3c4472b8e04a1c9be6dcd6e38a27e7",
            "question_text": "When did Avengers: Endgame become the highest grossing "
            "film?",
        },
        {
            "gold_answers": [{"answer": "July 21, 2019", "citations": ["D13"]}],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_edb02abb402c4d0dac9c173068d722d5",
            "question_text": "When did Avengers: Endgame become the highest grossing "
            "film?",
        },
        {
            "gold_answers": [
                {
                    "answer": "Added six minutes of additional footage",
                    "citations": ["D4"],
                }
            ],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_0ef6eb7b2f9b493d956ba04f79a4fbd3",
            "question_text": "What did studio executives do to the Avengers: Endgame "
            "film to become the highest grossing film?",
        },
        {
            "gold_answers": [{"answer": "Added footage", "citations": ["D4"]}],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_966e94341498417998b6bbba934544e1",
            "question_text": "What did studio executives do to the Avengers: Endgame "
            "film to become the highest grossing film?",
        },
        {
            "gold_answers": [{"answer": "Added 6 minutes", "citations": ["D4"]}],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_498ecdb4e3044bc280e0daed5d0f1c5f",
            "question_text": "What did studio executives do to the Avengers: Endgame "
            "film to become the highest grossing film?",
        },
        {
            "gold_answers": [
                {
                    "answer": "Additional footage at the end of the film",
                    "citations": ["D14"],
                }
            ],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_96feb31765c64bed83f2d951f03d81d3",
            "question_text": "What did studio executives do to the Avengers: Endgame "
            "film to become the highest grossing film?",
        },
        {
            "gold_answers": [
                {"answer": "2021", "citations": ["D1", "D2", "D6", "D7", "D9", "D11"]}
            ],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_56f4cc852e0f472a869530246f08e518",
            "question_text": "When did Avatar retake the title of highest grossing "
            "film?",
        },
        {
            "gold_answers": [
                {"answer": "March 2021", "citations": ["D1", "D6", "D7", "D9", "D11"]}
            ],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_915efe95bf594b369bdc7c45e9bf32a6",
            "question_text": "When did Avatar retake the title of highest grossing "
            "film?",
        },
        {
            "gold_answers": [
                {"answer": "March 13, 2021", "citations": ["D1", "D6", "D9"]}
            ],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_a5f2496169e64002bec48e96d23593bb",
            "question_text": "When did Avatar retake the title of highest grossing "
            "film?",
        },
        {
            "gold_answers": [
                {
                    "answer": "Two years after the Avengers: Endgame became "
                    "the highest grossing film",
                    "citations": ["D2"],
                }
            ],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_bd58e1aa41b64078b3d22712fc6a9470",
            "question_text": "When did Avatar retake the title of highest grossing "
            "film?",
        },
        {
            "gold_answers": [
                {
                    "answer": "Re-release in Mainland China",
                    "citations": ["D1", "D2", "D5", "D7", "D8", "D9", "D10"],
                }
            ],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_f0f903998f934b9da1b2a39d39fc41c9",
            "question_text": "What event led to Avatar becoming the highest grossing "
            "film?",
        },
        {
            "gold_answers": [
                {
                    "answer": "Re-release in China",
                    "citations": ["D1", "D2", "D5", "D6", "D7", "D8", "D9", "D10"],
                }
            ],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_9babc589d9df4aa5b4c0b25c6d585724",
            "question_text": "What event led to Avatar becoming the highest grossing "
            "film?",
        },
        {
            "gold_answers": [
                {
                    "answer": "Release in Mainland China for a second time",
                    "citations": ["D1", "D2", "D5", "D6", "D7", "D8", "D9", "D10"],
                }
            ],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_dd24d02244fa4dc38cc8dfd991aa5d28",
            "question_text": "What event led to Avatar becoming the highest grossing "
            "film?",
        },
        {
            "gold_answers": [
                {"answer": "Returned to theaters in China", "citations": ["D11"]}
            ],
            "info": {"importance": "vital", "used": False, "aggregator_type": "OR"},
            "query_id": "300",
            "question_id": "300_d89a5f78372d45bf926f4e42be9164c3",
            "question_text": "What event led to Avatar becoming the highest grossing "
            "film?",
        },
    ]


def test_load_nuggets_json():
    assert load_nuggets_json(
        Path("assets/nuggets_300.json"),
        Report(**load_jsonl("assets/avengers_report.jsonl")[0]),
        False,
    ) == [
        {
            "info": {"aggregator_type": "OR"},
            "query_id": "300",
            "question_text": "How many years has it been since Japan had the same high suicide rate as it did "
            "during the COVID 19 pandemic?",
            "gold_answers": [
                {
                    "answer": "More than 10",
                    "citations": [
                        "91ab57a5-8cb9-4ddb-baa8-b1f0a302bde2",
                        "27164e1c-9793-4506-8069-cb44d5f967c3",
                        "df866869-6c9c-4d0e-9c51-3e4f437431ba",
                        "56b44b0f-fd8d-4d81-bae9-7f8d80e6b745",
                    ],
                },
                {
                    "answer": "a decade",
                    "citations": [
                        "7e19709c-0f56-4d67-a450-d97baf8c0f00",
                        "56b44b0f-fd8d-4d81-bae9-7f8d80e6b745",
                    ],
                },
            ],
        },
        {
            "question_text": "What were some general problems that the pandemic caused?",
            "query_id": "300",
            "info": {"aggregator_type": "AND"},
            "gold_answers": [
                {
                    "answer": "Economic difficulties",
                    "citations": [
                        "91ab57a5-8cb9-4ddb-baa8-b1f0a302bde2",
                        "27164e1c-9793-4506-8069-cb44d5f967c3",
                        "53882109-3da6-4eb2-aa83-e2596676ff6c",
                    ],
                },
                {
                    "answer": "Family difficulties",
                    "citations": ["91ab57a5-8cb9-4ddb-baa8-b1f0a302bde2"],
                },
                {
                    "answer": "Travel restrictions",
                    "citations": [
                        "ae7d752c-3d0c-4c66-b775-4d7f833cab57",
                        "165931f5-4a50-467e-bc8f-95360446a42d",
                    ],
                },
            ],
        },
    ]


def test_load_300_nuggets():
    assert (
        len(
            load_nuggets_json(
                Path("assets/nuggets_300.json"),
                Report(**load_jsonl("assets/avengers_report.jsonl")[0]),
                False,
            )
        )
        > 1
    )


def test_load_nuggets_json_with_some_missing_citations():
    nuggets = load_nuggets_json(
        Path("assets/nuggets_with_some_missing_citations_300.json"),
        Report(**load_jsonl("assets/avengers_report.jsonl")[0]),
        False,
    )

    # one nugget has no answers with supporting docs
    assert len(nuggets) == 1

    # two answers for the first nugget in the JSON,
    # but only one with citations
    assert len(nuggets[0]["gold_answers"]) == 1


def test_load_nuggets_json_with_some_missing_citations_v3():
    nuggets = load_nuggets(
        Path("assets/nuggets_with_some_missing_citations_300.json"),
        AVENGERS_REPORT_TOPIC_ID,
        False,
    )

    # one nugget has no answers with supporting docs
    assert len(nuggets.nuggets_as_list()) == 1

    # two answers for the first nugget in the JSON,
    # but only one with citations
    assert len(nuggets.nuggets_as_list()[0].answers) == 1


def test_load_nuggets_json_with_all_citations_missing():
    with pytest.raises(ValueError) as e_info:
        load_nuggets(
            Path("assets/nuggets_with_all_citations_missing_300.json"),
            AVENGERS_REPORT_TOPIC_ID,
            False,
        )
    assert (
        str(e_info.value)
        == "No nuggets found in file assets/nuggets_with_all_citations_missing_300.json"
    )


def test_load_nuggets_json_with_some_missing_citations_v3_no_filter():
    nuggets = load_nuggets(
        Path("assets/nuggets_with_some_missing_citations_300.json"),
        AVENGERS_REPORT_TOPIC_ID,
        False,
        filter_citations=False,
    )

    # one nugget has no answers with supporting docs, but we are not filtering it
    assert len(nuggets.nuggets_as_list()) == 2

    # two answers for the first nugget in the JSON,
    # but only one with citations, but we are not filtering it
    assert len(nuggets.nuggets_as_list()[0].answers) == 2


def test_load_nuggets_json_with_all_citations_missing_no_filter():
    nuggets = load_nuggets(
        Path("assets/nuggets_with_all_citations_missing_300.json"),
        AVENGERS_REPORT_TOPIC_ID,
        False,
        filter_citations=False,
    )
    # all nuggets have no answers with supporting docs, but we are not filtering it
    assert len(nuggets.nuggets_as_list()) == 2


def test_load_all_nuggets():
    assert (
        len(
            load_nuggets_from_dir(
                Path("assets/neuclir-nuggets/"),
                AVENGERS_REPORT_TOPIC_ID,
                False,
            )
        )
        > 1
    )


STOP_SEQUENCES = ["<|eot_id|>"]  # for llama models


class TestModelProviderTogether:
    """Test cases for TOGETHER model provider."""

    YES_RESPONSE = "  Yes, this is correct  "
    NO_RESPONSE = "  No, this is wrong  "

    def setup_method(self):
        """Clear the client cache before each test."""
        CLIENT_CACHE.clear()

    # Tests for get_model
    def test_get_model(self):
        """Test that get_model returns a ChatTogether instance for TOGETHER provider.

        Should create a ChatTogether client with the correct model name, temperature=0, max_tokens=50
        """
        stop_sequences = STOP_SEQUENCES
        model = get_model(
            provider=ModelProvider.TOGETHER, max_tokens=50, stop=stop_sequences
        )

        print(type(model))
        assert isinstance(model, ChatTogether)
        assert model.model_name == DEFAULT_MODELS_BY_PROVIDER[ModelProvider.TOGETHER]
        assert model.max_tokens == 50
        assert model.stop == stop_sequences

    def test_get_model_caching(self):
        """Test that get_model caches TOGETHER model instances.

        Should return the same model instance when called multiple times with
        the same provider and parameters to avoid reinstantiation overhead.
        """
        # Test with same parameters - should return cached instance
        model1 = get_model(provider=ModelProvider.TOGETHER, max_tokens=20)
        model2 = get_model(provider=ModelProvider.TOGETHER, max_tokens=20)

        # Should return the same cached instance
        assert model1 is model2

        # Verify cache structure
        default_model = DEFAULT_MODELS_BY_PROVIDER[ModelProvider.TOGETHER]
        cache_key = (default_model, 20, None)
        assert cache_key in CLIENT_CACHE[ModelProvider.TOGETHER]

        # Test with different parameters should create different cached instances
        model3 = get_model(
            provider=ModelProvider.TOGETHER, max_tokens=50, stop=STOP_SEQUENCES
        )
        assert model1 is not model3

        # Should have two different cache entries
        cache_key2 = (default_model, 50, tuple(STOP_SEQUENCES))
        assert cache_key2 in CLIENT_CACHE[ModelProvider.TOGETHER]
        assert len(CLIENT_CACHE[ModelProvider.TOGETHER]) == 2

    # Tests for get_model_response
    @pytest.mark.asyncio
    async def test_get_model_response_modify(self):
        """Test successful model response from Together AI, for both modify=True and modify=False."""
        mock_response = MagicMock()
        mock_response.content = self.YES_RESPONSE

        system_prompt = "You are a helpful assistant."
        user_prompt = "Is this correct?"

        with patch("auto_argue.utils.get_model") as mock_get_model:
            mock_model = AsyncMock()
            mock_model.ainvoke.return_value = mock_response
            mock_get_model.return_value = mock_model

            result = await get_model_response(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                provider=ModelProvider.TOGETHER,
                modify=True,
            )

            assert result == "YES, THIS IS CORRECT"
            mock_get_model.assert_called_once()
            mock_model.ainvoke.assert_called_once()

            result_no_modify = await get_model_response(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                provider=ModelProvider.TOGETHER,
                modify=False,
            )
            assert result_no_modify == self.YES_RESPONSE.strip()

    @pytest.mark.asyncio
    async def test_get_model_response_retry_logic(self):
        """Test retry logic in get_model_response with rate limiting.

        Should retry with exponential backoff when encountering 429 rate limit
        errors, up to max_retries times before raising RuntimeError.
        """
        with patch("auto_argue.utils.get_model") as mock_get_model:
            mock_model = AsyncMock()
            mock_model.ainvoke.side_effect = Exception("429 Rate limit exceeded")
            mock_get_model.return_value = mock_model

            with patch("time.sleep") as mock_sleep:  # Mock sleep to speed up test
                with pytest.raises(RuntimeError) as exc_info:
                    await get_model_response(
                        system_prompt="Test prompt",
                        user_prompt="Test user prompt",
                        provider=ModelProvider.TOGETHER,
                        max_retries=2,
                    )

                assert "Model response error after 2 attempts" in str(exc_info.value)
                assert mock_model.ainvoke.call_count == 2
                assert mock_sleep.call_count == 1  # Should sleep once between retries

    @pytest.mark.asyncio
    async def test_get_model_response_unsupported_provider(self):
        """Test get_model_response raises ValueError for unsupported provider.

        Should raise ValueError when an unsupported provider is specified.
        """
        with pytest.raises(ValueError) as exc_info:
            await get_model_response(
                system_prompt="Test prompt",
                user_prompt="Test user prompt",
                provider="unsupported_provider",
            )

        assert "Unsupported model provider: unsupported_provider" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_get_model_response_with_cache_disabled(self):
        """Test get_model_response with cache disabled.

        Should pass extra_body with cache disabled when use_cache=False.
        """
        mock_response = MagicMock()
        mock_response.content = "cached response"

        with patch("auto_argue.utils.get_model") as mock_get_model:
            mock_model = AsyncMock()
            mock_model.ainvoke.return_value = mock_response
            mock_get_model.return_value = mock_model

            await get_model_response(
                system_prompt="Test system prompt",
                user_prompt="Test user prompt",
                provider=ModelProvider.TOGETHER,
                use_cache=False,
            )

            # Verify that ainvoke was called with extra_body containing cache settings
            call_args = mock_model.ainvoke.call_args
            assert call_args[1]["extra_body"]["cache"]["no-cache"] is True

    # Tests for batch_model_responses
    @pytest.mark.asyncio
    async def test_batch_model_responses_basic(self):
        """Test basic batch_model_responses functionality with mock responses."""
        system_prompt = "You are a helpful assistant."
        user_prompts = ["Question 1?", "Question 2?", "Question 3?"]

        with patch("auto_argue.utils.tqdm_asyncio.gather") as mock_gather:
            # Return strings directly since get_model_response returns strings
            mock_gather.return_value = [
                "YES",
                "NO",
                "YES",
            ]

            results = await batch_model_responses(
                system_prompts=system_prompt,
                user_prompts=user_prompts,
                provider=ModelProvider.TOGETHER,
            )

            assert results == ["YES", "NO", "YES"]
            # Verify gather was called once with the correct number of coroutines
            mock_gather.assert_called_once()
            # Verify the gather was called with 3 coroutines (one per user prompt)
            call_args = mock_gather.call_args
            assert len(call_args[0]) == 3  # 3 coroutines passed to gather

    @pytest.mark.asyncio
    async def test_batch_model_responses_modify(self):
        """Test batch_model_responses with both modify=True and modify=False."""
        system_prompt = "You are a helpful assistant."
        user_prompts = ["Question 1?", "Question 2?"]

        with patch("auto_argue.utils.tqdm_asyncio.gather") as mock_gather:
            # When modify=True, get_model_response returns modified strings (uppercase)
            mock_gather.return_value = ["YES, THIS IS CORRECT", "NO, THIS IS WRONG"]

            # Test modify=True (default)
            results_modified = await batch_model_responses(
                system_prompts=system_prompt,
                user_prompts=user_prompts,
                provider=ModelProvider.TOGETHER,
                modify=True,
            )
            assert results_modified == ["YES", "NO"]

            # When modify=False, get_model_response returns unmodified strings
            mock_gather.return_value = [
                self.YES_RESPONSE.strip(),
                self.NO_RESPONSE.strip(),
            ]

            # Test modify=False
            results_unmodified = await batch_model_responses(
                system_prompts=system_prompt,
                user_prompts=user_prompts,
                provider=ModelProvider.TOGETHER,
                modify=False,
            )
            assert results_unmodified == [
                self.YES_RESPONSE.strip(),
                self.NO_RESPONSE.strip(),
            ]

    @pytest.mark.asyncio
    async def test_batch_model_responses_exception_handling(self):
        """Test that exceptions from gather propagate correctly in batch_model_responses."""
        user_prompts = ["Question 1?", "Question 2?"]

        with patch("auto_argue.utils.tqdm_asyncio.gather") as mock_gather:
            # Simulate an exception during gather
            mock_gather.side_effect = RuntimeError("Connection error")

            with pytest.raises(RuntimeError) as exc_info:
                await batch_model_responses(
                    system_prompts="Test prompt",
                    user_prompts=user_prompts,
                    provider=ModelProvider.TOGETHER,
                )

            assert "Connection error" in str(exc_info.value)
            assert mock_gather.call_count == 1  # Should fail on first attempt

    @pytest.mark.asyncio
    async def test_batch_model_responses_empty_list(self):
        """Test batch_model_responses with empty prompt list."""
        results = await batch_model_responses(
            system_prompts="Test prompt",
            user_prompts=[],
            provider=ModelProvider.TOGETHER,
        )
        assert results == []

    @pytest.mark.asyncio
    async def test_batch_model_responses_single_prompt(self):
        """Test batch_model_responses with single prompt."""
        with patch("auto_argue.utils.tqdm_asyncio.gather") as mock_gather:
            # Return string directly since get_model_response returns strings
            mock_gather.return_value = ["YES"]

            results = await batch_model_responses(
                system_prompts="Test prompt",
                user_prompts=["Single question?"],
                provider=ModelProvider.TOGETHER,
            )

            assert results == ["YES"]
            mock_gather.assert_called_once()
