import asyncio
import json
import math
import sqlite3
import sys
from types import SimpleNamespace

import pytest

from autoargue.components import attestation, citation_need, nugget_match
from autoargue.judging.backend import ENGINE_ARGS_WITHOUT_EFFECT_ON_OUTPUTS, HttpBackend, VllmBackend
from autoargue.judging.cache import LabelCache
from autoargue.judging.judge import judge
from autoargue.records.bank import Answer, Nugget, NuggetBank
from autoargue.records.report import Report, Sentence


class APIError(Exception):
    pass


class APIConnectionError(APIError):
    pass


class APIStatusError(APIError):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def completion(text, candidates=None, finish_reason="stop", reasoning_content=None):
    logprobs = SimpleNamespace(content=[SimpleNamespace(top_logprobs=[SimpleNamespace(token=token, logprob=math.log(p)) for token, p in candidates])]) if candidates else None
    message = SimpleNamespace(content=text, reasoning_content=reasoning_content)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, logprobs=logprobs, finish_reason=finish_reason)])


class FakeServer:
    def __init__(self, answer):
        self.answer = answer
        self.requests = []
        self.in_flight = 0
        self.peak = 0
        server = self

        class AsyncOpenAI:
            def __init__(self, **options):
                server.options = options
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exception):
                return False

            async def create(self, **request):
                server.requests.append(request)
                server.in_flight += 1
                server.peak = max(server.peak, server.in_flight)
                await asyncio.sleep(0.001)
                server.in_flight -= 1
                outcome = server.answer(request)
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome

        self.module = SimpleNamespace(AsyncOpenAI=AsyncOpenAI, APIError=APIError, APIConnectionError=APIConnectionError, APIStatusError=APIStatusError)


@pytest.fixture
def serve(monkeypatch):
    def serve(answer):
        server = FakeServer(answer)
        monkeypatch.setitem(sys.modules, "openai", server.module)
        return server
    return serve


def test_http_backend_sends_argue_eval_messages_and_retries_a_rate_limit(serve):
    outcomes = iter([APIStatusError(429), completion("YES", [("YES", 0.9), ("NO", 0.1)])])
    server = serve(lambda request: next(outcomes))
    backend = HttpBackend("served-model", "http://fake/v1", prompt_versions={"citation_need": "v1"}, extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                          retry_delay=0)
    [(value, probability, raw, error)] = backend.judge("citation_need", [citation_need.Item("S.")])
    assert (value, raw, error) == (True, "YES", None) and probability == pytest.approx(0.9)
    assert len(server.requests) == 2
    system, user = citation_need.Item("S.").prompt("v1")
    assert server.requests[0] == {
        "model": "served-model",
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0,
        "max_tokens": 10,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        "logprobs": True,
        "top_logprobs": 5,
    }
    assert server.options == {"base_url": "http://fake/v1", "api_key": "EMPTY", "max_retries": 0, "timeout": 120.0}


def test_http_backend_does_not_retry_a_client_error_and_gives_up_on_connection_errors_after_the_retries(serve):
    server = serve(lambda request: APIStatusError(400))
    assert HttpBackend("m", "http://fake/v1", retry_delay=0).judge("citation_need", [citation_need.Item("S.")]) == [(None, None, None, "APIStatusError: HTTP 400")]
    assert len(server.requests) == 1
    server = serve(lambda request: APIConnectionError("refused"))
    assert HttpBackend("m", "http://fake/v1", max_retries=2, retry_delay=0).judge("citation_need", [citation_need.Item("S.")]) == [(None, None, None, "APIConnectionError: refused")]
    assert len(server.requests) == 3


def test_probability_is_p_yes_over_yes_and_no_on_the_first_token_and_none_without_logprobs(serve):
    serve(lambda request: completion("Yes", [("Yes", 0.6), (" YES", 0.2), ("NO", 0.1), ("Maybe", 0.1)]))
    [(value, probability, _, _)] = HttpBackend("m", "http://fake/v1").judge("citation_need", [citation_need.Item("S.")])
    assert value is True and probability == pytest.approx(0.8 / 0.9)
    server = serve(lambda request: completion("NO"))
    assert HttpBackend("m", "http://fake/v1", top_logprobs=0).judge("citation_need", [citation_need.Item("S.")]) == [(False, None, "NO", None)]
    assert "logprobs" not in server.requests[0] and "top_logprobs" not in server.requests[0]


def test_concurrency_is_bounded_and_progress_is_printed_every_100_answers(serve, capsys):
    server = serve(lambda request: completion("NO"))
    HttpBackend("m", "http://fake/v1", concurrency=3).judge("citation_need", [citation_need.Item(f"S{index}.") for index in range(250)])
    assert len(server.requests) == 250 and server.peak == 3
    assert capsys.readouterr().out.splitlines() == ["citation_need: 100 of 250 answered in this chunk", "citation_need: 200 of 250 answered in this chunk"]


def test_a_parse_failure_keeps_its_cause(serve):
    serve(lambda request: completion("", finish_reason="length", reasoning_content="Let me think"))
    assert HttpBackend("m", "http://fake/v1").judge("citation_need", [citation_need.Item("S.")]) == [
        (None, None, "", "expected YES or NO, got ''; finish_reason=length, with reasoning_content")
    ]


def test_unparseable_answers_are_written_to_failures_and_the_rerun_sends_only_them(serve, tmp_path):
    banks = {"T1": NuggetBank("T1", (Nugget("n0", "q?", "OR", None, (Answer("n0a0", "x", ("d1",)),)),))}
    report = Report("r", "T1", (Sentence("A.", ()), Sentence("B.", ()), Sentence("C.", ())))
    cache = LabelCache(tmp_path / "cache.sqlite")
    serve(lambda request: completion("MAYBE" if "Sentence: C.\n" in request["messages"][1]["content"] else "YES"))
    with pytest.raises(RuntimeError, match="1 citation_need items failed \\(first: expected YES or NO, got 'MAYBE'; finish_reason=stop, without reasoning_content\\); written to"):
        judge([report], banks, HttpBackend("m", "http://fake/v1"), "reference_filter", cache, ("citation_need",), failures_path=tmp_path / "out.failures.jsonl")
    [failure] = [json.loads(line) for line in open(tmp_path / "out.failures.jsonl")]
    assert failure == {
        "component": "citation_need",
        "content_key": LabelCache.content_key("citation_need", {"sentence": "C."}),
        "error": "expected YES or NO, got 'MAYBE'; finish_reason=stop, without reasoning_content",
        "raw": "MAYBE",
    }
    assert sqlite3.connect(tmp_path / "cache.sqlite").execute("SELECT COUNT(*) FROM labels").fetchone() == (2,)

    server = serve(lambda request: completion("NO"))
    labels = judge([report], banks, HttpBackend("m", "http://fake/v1"), "reference_filter", cache, ("citation_need",), failures_path=tmp_path / "out.failures.jsonl")
    assert len(server.requests) == 1 and "Sentence: C.\n" in server.requests[0]["messages"][1]["content"]
    assert [(label.sentence_index, label.value) for label in labels] == [(0, True), (1, True), (2, False)]


def test_a_chunk_where_every_item_fails_stops_the_component_at_once(serve, tmp_path):
    banks = {"T1": NuggetBank("T1", (Nugget("n0", "q?", "OR", None, (Answer("n0a0", "x", ("d1",)),)),))}
    report = Report("r", "T1", tuple(Sentence(f"S{index}.", ()) for index in range(10)))
    server = serve(lambda request: APIStatusError(404))
    with pytest.raises(RuntimeError, match="2 citation_need items failed .*every item of a 2-item chunk failed, so judging stopped there"):
        judge([report], banks, HttpBackend("no-such-model", "http://fake/v1"), "reference_filter", LabelCache(tmp_path / "cache.sqlite"), ("citation_need",),
              chunk_size=2, failures_path=tmp_path / "out.failures.jsonl")
    assert len(server.requests) == 2 and len(open(tmp_path / "out.failures.jsonl").readlines()) == 2


def test_evaluator_changes_with_every_output_setting_and_not_with_transport_settings(serve):
    serve(lambda request: completion("YES"))
    reference = HttpBackend("m", "http://fake/v1").evaluator("citation_need")
    assert reference == "http:m max_tokens=10 prompt=v2 temperature=0 top_logprobs=5"
    assert HttpBackend("m", "http://fake/v1", extra_body={"b": 1, "a": {"y": True}}).evaluator("citation_need") == (
        'http:m extra_body={"a":{"y":true},"b":1} max_tokens=10 prompt=v2 temperature=0 top_logprobs=5'
    )
    for change in [{"model": "m2"}, {"prompt_versions": {"citation_need": "v1"}}, {"max_tokens": 5}, {"top_logprobs": 0}, {"extra_body": {"structured_outputs": {"choice": ["YES", "NO"]}}}]:
        assert HttpBackend(**({"model": "m", "base_url": "http://fake/v1"} | change)).evaluator("citation_need") != reference
    for change in [{"concurrency": 1}, {"max_retries": 0}, {"retry_delay": 9.0}, {"base_url": "http://other/v1"}, {"api_key": "secret"},
                   {"prompt_versions": {"nugget_match": "v1"}}]:
        assert HttpBackend(**({"model": "m", "base_url": "http://fake/v1"} | change)).evaluator("citation_need") == reference


class FakeTokenizer:
    def apply_chat_template(self, conversation, tokenize, add_generation_prompt, **chat_template_kwargs):
        assert (tokenize, add_generation_prompt) == (False, True)
        return " ".join(message["content"] for message in conversation) + " " + " ".join(f"{name}={value}" for name, value in chat_template_kwargs.items())

    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        return text.split()


@pytest.fixture
def fake_vllm(monkeypatch):
    created = {}

    class LLM:
        model_config = SimpleNamespace(max_model_len=2000)

        def __init__(self, model, **engine_args):
            created["llm"] = (model, engine_args)

        def get_tokenizer(self):
            return FakeTokenizer()

        def chat(self, conversations, sampling_params, use_tqdm, chat_template_kwargs):
            created["chat"] = (conversations, sampling_params, use_tqdm, chat_template_kwargs)
            first_token = {1: SimpleNamespace(decoded_token="YES", logprob=math.log(0.7)), 2: SimpleNamespace(decoded_token="NO", logprob=math.log(0.3))}
            texts = iter(["YES", "NO", "maybe"])
            return [SimpleNamespace(outputs=[SimpleNamespace(text=next(texts), logprobs=[first_token], finish_reason="stop")]) for _ in conversations]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=LLM, SamplingParams=lambda **options: options))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(StructuredOutputsParams=lambda **options: options))
    return created


def test_vllm_backend_chats_with_structured_yes_no_and_reads_first_token_logprobs(fake_vllm):
    backend = VllmBackend("Qwen/Qwen3-8B", engine_args={"max_model_len": 8192}, chat_template_kwargs={"enable_thinking": False})
    items = [nugget_match.Item("S.", "Q?", "A", "Title", "Background", "Problem"), attestation.Item("S.", "Title: \n\nContent: D."), citation_need.Item("S.")]
    results = backend.judge("mixed", items)

    assert [(value, raw, error) for value, _, raw, error in results] == [
        (True, "YES", None), (False, "NO", None), (None, "maybe", "expected YES or NO, got 'maybe'; finish_reason=stop")
    ]
    assert results[0][1] == pytest.approx(0.7) and results[1][1] == pytest.approx(0.7) and results[2][1] is None
    assert fake_vllm["llm"] == ("Qwen/Qwen3-8B", {"max_model_len": 8192})
    conversations, sampling, use_tqdm, chat_template_kwargs = fake_vllm["chat"]
    assert conversations[1] == [{"role": "system", "content": items[1].prompt("v2")[0]}, {"role": "user", "content": items[1].prompt("v2")[1]}]
    assert sampling == {"temperature": 0, "max_tokens": 10, "logprobs": 5, "structured_outputs": {"choice": ["YES", "NO"]}}
    assert (use_tqdm, chat_template_kwargs) == (False, {"enable_thinking": False})
    assert backend.evaluator("attestation") == (
        'vllm:Qwen/Qwen3-8B chat_template_kwargs={"enable_thinking":false} engine_args={"max_model_len":8192} max_tokens=10 prompt=v2 '
        'structured_outputs=["YES","NO"] temperature=0 top_logprobs=5'
    )


def test_vllm_prompts_longer_than_max_model_len_become_failures_without_reaching_the_model(fake_vllm):
    long_document = " ".join(["word"] * 2000)
    items = [citation_need.Item("S."), attestation.Item("S.", long_document), citation_need.Item("T.")]
    results = VllmBackend("m").judge("mixed", items)
    assert [result[0] for result in results] == [True, None, False]
    assert results[1][3].startswith("prompt of ") and results[1][3].endswith("tokens leaves no room for an answer within max_model_len 2000")
    assert len(fake_vllm["chat"][0]) == 2


def test_vllm_evaluator_ignores_memory_and_scheduling_engine_args_only(fake_vllm):
    reference = VllmBackend("m", engine_args={"dtype": "bfloat16", "gpu_memory_utilization": 0.9}).evaluator("attestation")
    assert reference == 'vllm:m engine_args={"dtype":"bfloat16"} max_tokens=10 prompt=v2 structured_outputs=["YES","NO"] temperature=0 top_logprobs=5'
    assert ENGINE_ARGS_WITHOUT_EFFECT_ON_OUTPUTS >= {"gpu_memory_utilization", "max_num_seqs", "enable_prefix_caching", "trust_remote_code"}
    for unchanged in [{"gpu_memory_utilization": 0.5}, {"max_num_seqs": 64, "enforce_eager": True, "enable_prefix_caching": True}]:
        assert VllmBackend("m", engine_args={"dtype": "bfloat16", "gpu_memory_utilization": 0.9} | unchanged).evaluator("attestation") == reference
    for changed in [{"dtype": "float16"}, {"max_model_len": 4096}, {"tensor_parallel_size": 2}, {"seed": 1}, {"quantization": "fp8"}]:
        assert VllmBackend("m", engine_args={"dtype": "bfloat16", "gpu_memory_utilization": 0.9} | changed).evaluator("attestation") != reference


def test_a_malformed_http_200_becomes_a_failure_record_and_the_other_answers_of_the_chunk_are_cached(serve, tmp_path):
    banks = {"T1": NuggetBank("T1", (Nugget("n0", "q?", "OR", None, (Answer("n0a0", "x", ("d1",)),)),))}
    report = Report("r", "T1", tuple(Sentence(f"S{index}.", ()) for index in range(50)))
    malformed = {
        "S7.": SimpleNamespace(choices=[]),
        "S8.": SimpleNamespace(choices=None, error={"message": "upstream timeout"}),
        "S9.": SimpleNamespace(choices=[SimpleNamespace(message=None, logprobs=None, finish_reason="stop")]),
    }
    serve(lambda request: next((response for sentence, response in malformed.items() if f"Sentence: {sentence}\n" in request["messages"][1]["content"]),
                               completion("YES")))
    cache = LabelCache(tmp_path / "cache.sqlite")
    with pytest.raises(RuntimeError, match=r"3 citation_need items failed \(first: malformed response: no choices in namespace\(choices=\[\]\)\)"):
        judge([report], banks, HttpBackend("m", "http://fake/v1"), "reference_filter", cache, ("citation_need",), failures_path=tmp_path / "out.failures.jsonl")
    failures = [json.loads(line) for line in open(tmp_path / "out.failures.jsonl")]
    assert failures == [
        {"component": "citation_need", "content_key": LabelCache.content_key("citation_need", {"sentence": sentence}), "error": error, "raw": None}
        for sentence, error in [
            ("S7.", "malformed response: no choices in namespace(choices=[])"),
            ("S8.", "malformed response: no choices in namespace(choices=None, error={'message': 'upstream timeout'})"),
            ("S9.", "malformed response: a choice without a message in namespace(choices=[namespace(message=None, logprobs=None, finish_reason='stop')])"),
        ]
    ]
    assert sqlite3.connect(tmp_path / "cache.sqlite").execute("SELECT COUNT(*) FROM labels").fetchone() == (47,)
