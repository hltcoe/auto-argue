import dataclasses
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from autoargue.components import attestation, citation_need, first_instance, nugget_match
from autoargue.components.prompt import DEFAULT_VERSION, PROMPTS, Prompt
from autoargue.evaluation.legacy_score import main as score_main
from autoargue.formats.argue_eval import read_judgments, write_judgments
from autoargue.judging.backend import Backend, HttpBackend, Judgment, StubBackend
from autoargue.judging.cache import LabelCache
from autoargue.judging.judge import judge
from autoargue.judging.judge import main as judge_main
from autoargue.records.bank import Answer, Nugget, NuggetBank
from autoargue.records.documents import DocumentStore
from autoargue.records.label import Label
from autoargue.records.report import Report, Request, Sentence

BANKS = {"T1": NuggetBank("T1", (
    Nugget("n0", "q0?", "OR", None, (Answer("n0a0", "x", ("d1",)), Answer("n0a1", "y", ("d2",)))),
    Nugget("n1", "q1?", "AND", None, (Answer("n1a0", "z", ("d3",)),)),
))}
REPORT = Report("r", "T1", (
    Sentence("First.", ()),
    Sentence("A.", ("d1",)),
    Sentence("B.", ()),
    Sentence("C.", ()),
    Sentence("D.", ("d9",)),
))
DOC1 = attestation.document("", "Document one.")


@pytest.fixture
def documents(tmp_path):
    store = DocumentStore(tmp_path / "documents.sqlite")
    store.put({"d1": ("", "Document one."), "d2": ("", "Document two."), "d9": (None, None)})
    return store


class ScriptedBackend(Backend):
    def __init__(self, evaluator="scripted", fail_after=None):
        self.name = evaluator
        self.fail_after = fail_after
        self.calls = []

    def evaluator(self, component):
        return self.name

    def judge(self, component, items):
        if self.fail_after is not None and len(self.calls) + len(items) > self.fail_after:
            raise RuntimeError("killed")
        self.calls += [(component, item) for item in items]
        return [Judgment(item.sentence != "C.", 0.75, "YES" if item.sentence != "C." else "NO") for item in items]


def positions(labels, component):
    return {(label.sentence_index, label.doc_id or label.answer_id): label.value for label in labels if label.component == component}


def test_eligibility_modes(documents):
    assert [answer.answer_id for _, answer in nugget_match.eligible_answers(BANKS["T1"], ("d1", "d9"), "reference_filter")] == ["n0a0"]
    assert [answer.answer_id for _, answer in nugget_match.eligible_answers(BANKS["T1"], ("d9",), "all_answers")] == ["n0a0", "n0a1", "n1a0"]
    assert [answer.answer_id for _, answer in nugget_match.eligible_answers(BANKS["T1"], (), "all_answers")] == ["n0a0", "n0a1", "n1a0"]
    assert nugget_match.eligible_answers(BANKS["T1"], (), "reference_filter") == []
    assert positions(judge([REPORT], BANKS, StubBackend(True), "reference_filter", documents=documents), "nugget_match") == {(1, "n0a0"): True}
    assert set(positions(judge([REPORT], BANKS, StubBackend(True), "all_answers", documents=documents), "nugget_match")) == {
        (index, answer_id) for index in range(5) for answer_id in ("n0a0", "n0a1", "n1a0")
    }


def test_first_instance_runs_only_on_uncited_sentences_that_need_a_citation_and_skips_the_first_sentence(documents):
    backend = ScriptedBackend()
    labels = judge([REPORT], BANKS, backend, "reference_filter", documents=documents)
    assert positions(labels, "citation_need") == {(0, None): True, (2, None): True, (3, None): False}
    assert [item for component, item in backend.calls if component == "first_instance"] == [first_instance.Item("B.", ("First.", "A."))]
    first_labels = [label for label in labels if label.component == "first_instance"]
    assert {(label.sentence_index, label.value, label.probability, label.evaluator) for label in first_labels} == {
        (0, True, None, "scripted"),
        (2, True, 0.75, "scripted"),
    }
    assert positions(labels, "doc_relevance") == {(None, "d1"): True, (None, "d9"): False}
    with pytest.raises(ValueError, match="first_instance needs citation_need"):
        judge([REPORT], BANKS, backend, "reference_filter", components=("first_instance",))


def test_parse_accepts_only_yes_or_no():
    assert Prompt.parse(" yes\n") is True
    assert Prompt.parse("No") is False
    for text in ["YES, but", "", "Maybe", "NO."]:
        with pytest.raises(ValueError, match="expected YES or NO"):
            Prompt.parse(text)


def test_prompts_fill_every_template_field():
    rendered = [
        attestation.Item("S1", "DOC1").prompt("v1"),
        nugget_match.Item("S2", "Q2", "A2").prompt("v1"),
        citation_need.Item("S3").prompt("v1"),
        first_instance.Item("S4", ("P4a", "P4b")).prompt("v1"),
    ]
    for (system, user), values in zip(rendered, [["S1", "DOC1"], ["S2", "Q2", "A2"], ["S3"], ["S4", "P4a\nP4b"]]):
        assert system and not re.search(r"\{\w+\}", user)
        assert user.endswith(":") and all(value in user for value in values)
    with pytest.raises(ValueError, match=re.escape("the prompt names ['sentence'], which the item does not have; it has ['document']")):
        Prompt.load("citation_need", "v1").render({"document": "D"})
    assert Prompt.load("citation_need", "v1").render({"sentence": "S", "document": "D"}) == citation_need.Item("S").prompt("v1")


def test_cache_round_trip_and_evaluators_kept_apart(tmp_path, documents):
    cache = LabelCache(tmp_path / "cache.sqlite")
    cache.put("attestation", "model-a", {"k1": (True, 0.9, "YES"), "k2": (False, None, "NO")})
    cache.close()
    cache = LabelCache(tmp_path / "cache.sqlite")
    assert cache.get("attestation", "model-a", ["k1", "k2", "k3"]) == {"k1": (True, 0.9, "YES"), "k2": (False, None, "NO")}
    assert cache.get("attestation", "model-b", ["k1"]) == {}
    assert cache.get("nugget_match", "model-a", ["k1"]) == {}
    cache.put("attestation", "model-a", {"k1": (False, 0.1, "NO")})
    assert cache.get("attestation", "model-a", ["k1"]) == {"k1": (True, 0.9, "YES")}

    judge([REPORT], BANKS, StubBackend(True), "all_answers", cache, documents=documents)
    model_b = ScriptedBackend("model-b")
    judge([REPORT], BANKS, model_b, "all_answers", cache, documents=documents)
    assert len(model_b.calls) == 1 + 3 + 1 + 5 * 3
    model_b_again = ScriptedBackend("model-b")
    judge([REPORT], BANKS, model_b_again, "all_answers", cache, documents=documents)
    assert model_b_again.calls == []


def test_killed_run_resumes_with_calls_only_for_missing_items(tmp_path, documents):
    cache = LabelCache(tmp_path / "cache.sqlite")
    with pytest.raises(RuntimeError, match="killed"):
        judge([REPORT], BANKS, ScriptedBackend(fail_after=3), "all_answers", cache, chunk_size=2, documents=documents)
    stored = sqlite3.connect(tmp_path / "cache.sqlite").execute("SELECT component, COUNT(*) FROM labels GROUP BY component").fetchall()
    assert dict(stored) == {"attestation": 1, "citation_need": 2}

    resumed = ScriptedBackend()
    labels = judge([REPORT], BANKS, resumed, "all_answers", cache, chunk_size=2, documents=documents)
    assert [(component, item.sentence) for component, item in resumed.calls] == [
        ("citation_need", "C."), ("first_instance", "B."), *[("nugget_match", sentence.text) for sentence in REPORT.sentences for _ in range(3)]
    ]
    assert labels == judge([REPORT], BANKS, ScriptedBackend(), "all_answers", documents=documents)


def test_same_content_at_two_positions_is_one_row_and_one_call_with_a_cache_and_two_calls_without(tmp_path, documents):
    reports = [REPORT, Report("other-run", "T1", REPORT.sentences)]
    cache = LabelCache(tmp_path / "cache.sqlite")
    cached = ScriptedBackend()
    judge(reports, BANKS, cached, "reference_filter", cache, components=("attestation",), documents=documents)
    assert [item for _, item in cached.calls] == [attestation.Item("A.", DOC1)]
    assert sqlite3.connect(tmp_path / "cache.sqlite").execute("SELECT COUNT(*) FROM labels").fetchone() == (1,)
    uncached = ScriptedBackend()
    labels = judge(reports, BANKS, uncached, "reference_filter", components=("attestation",), documents=documents)
    assert len(uncached.calls) == 2 and len(labels) == 4


def test_cited_documents_missing_or_empty_in_the_store_are_false_without_a_call_and_never_cached(tmp_path, documents, capsys):
    cache = LabelCache(tmp_path / "cache.sqlite")
    backend = ScriptedBackend()
    labels = judge([REPORT], BANKS, backend, "reference_filter", cache, components=("attestation",), documents=documents)
    assert "attestation: 1 items, 1 to judge, 0 cache hits, 1 backend calls, 0 failed, 0 without probability" in capsys.readouterr().out
    assert {(label.sentence_index, label.doc_id, label.value, label.probability, label.evaluator) for label in labels} == {
        (1, "d1", True, 0.75, "scripted"),
        (4, "d9", False, None, "scripted"),
    }
    assert backend.calls == [("attestation", attestation.Item("A.", DOC1))]
    assert sqlite3.connect(tmp_path / "cache.sqlite").execute("SELECT COUNT(*) FROM labels").fetchone() == (1,)

    empty = DocumentStore(tmp_path / "empty.sqlite")
    empty.put({"d1": ("", " \n"), "d9": ("", "Document nine.")})
    never_looked_up = DocumentStore(tmp_path / "never.sqlite")
    never_looked_up.put({"d1": ("", "Document one.")})
    with pytest.raises(ValueError, match=re.escape("1 cited doc ids were never looked up for the document store, e.g. ['d9']; top it up")):
        judge([REPORT], BANKS, ScriptedBackend(), "reference_filter", components=("attestation",), documents=never_looked_up)
    backend = ScriptedBackend()
    labels = judge([REPORT], BANKS, backend, "reference_filter", components=("attestation",), documents=empty)
    assert positions(labels, "attestation") == {(1, "d1"): False, (4, "d9"): True}
    assert [item.document for _, item in backend.calls] == [attestation.document("", "Document nine.")]
    with pytest.raises(ValueError, match="attestation needs a document store"):
        judge([REPORT], BANKS, backend, "reference_filter", components=("attestation",))


def test_labels_and_runs_load_back(tmp_path, documents):
    labels = judge([REPORT], BANKS, ScriptedBackend(), "all_answers", documents=documents)
    Label.save_jsonl(labels, tmp_path / "labels.jsonl")
    assert Label.load_jsonl(tmp_path / "labels.jsonl") == labels

    records = [
        {"metadata": {"run_id": "r", "topic_id": "T1", "team_id": "t"}, "responses": [{"text": "A.", "citations": {"d2": 0.5, "d1": 0.9}}]},
        {"metadata": {"run_id": "r", "topic_id": "T2", "team_id": "t"}, "responses": [{"text": "B.", "citations": ["d3", "d1"]}, {"text": "C.", "citations": []}]},
    ]
    (tmp_path / "run").write_text("".join(json.dumps(record) + "\n" for record in records))
    assert Report.load_run(tmp_path / "run") == [
        Report("r", "T1", (Sentence("A.", ("d2", "d1")),)),
        Report("r", "T2", (Sentence("B.", ("d3", "d1")), Sentence("C.", ()))),
    ]


def test_lossy_judgments_keep_positive_matches_and_drop_negatives(tmp_path, documents):
    labels = judge([REPORT], BANKS, ScriptedBackend(), "all_answers", documents=documents)
    write_judgments(tmp_path / "judgments.jsonl", [REPORT], labels, BANKS)
    reports, read_back = read_judgments(tmp_path / "judgments.jsonl", BANKS)
    assert reports == [REPORT]
    assert set(read_back) == {dataclasses.replace(label, probability=None, raw=None) for label in labels if label.component != "nugget_match" or label.value}
    assert {label.raw for label in labels if label.component == "citation_need"} == {"YES", "NO"}

    sentence = [json.loads(line) for line in open(tmp_path / "judgments.jsonl")][0]["sentence_judgments"][1]
    saq = [judgment for judgment in sentence["judgments"] if judgment["judgment_type_id"] == "SENTENCE_ANSWERS_QUESTION"]
    assert [(judgment["provenance"]["doc_id"], judgment["response"]["matched_nuggets"]) for judgment in saq] == [
        ("d1", [{"question_text": "q0?", "matched_answer": ["x"], "importance": None}]),
        (None, [{"question_text": "q0?", "matched_answer": ["y"], "importance": None}, {"question_text": "q1?", "matched_answer": ["z"], "importance": None}]),
    ]


def test_duplicate_reports_are_refused_before_any_backend_call():
    backend = ScriptedBackend()
    with pytest.raises(ValueError, match=re.escape("more than one report for (run, topic) [('r', 'T1')]")):
        judge([REPORT, REPORT], BANKS, backend, "reference_filter", components=("citation_need",))
    assert backend.calls == []


def test_writer_refuses_two_different_labels_for_one_key(tmp_path, documents):
    labels = judge([REPORT], BANKS, ScriptedBackend(), "reference_filter", documents=documents)
    attested = next(label for label in labels if label.component == "attestation" and label.value)
    with pytest.raises(ValueError, match="two different labels"):
        write_judgments(tmp_path / "judgments.jsonl", [REPORT], labels + [dataclasses.replace(attested, value=False)], BANKS)


def write_cli_inputs(tmp_path):
    export = {"metadata": {"topic_id": "T1"}, "nugget_bank": [
        {"question": nugget.question, "aggregator_type": nugget.aggregator, "answers": [
            {"answer": answer.text, "references": list(answer.references), "snippets": []} for answer in nugget.answers
        ]}
        for nugget in BANKS["T1"].nuggets
    ]}
    (tmp_path / "banks").mkdir()
    (tmp_path / "banks" / "T1.json").write_text(json.dumps(export))
    for run_id, topic_ids in [("r", ["T1", "T9"]), ("s", ["T1", "T9"]), ("only-T9", ["T9"])]:
        records = [
            {"metadata": {"run_id": run_id, "topic_id": topic_id, "team_id": "t"}, "responses": [{"text": s.text, "citations": list(s.citations)} for s in REPORT.sentences]}
            for topic_id in topic_ids
        ]
        (tmp_path / run_id).write_text("".join(json.dumps(record) + "\n" for record in records))
    store = DocumentStore(tmp_path / "documents.sqlite")
    store.put({"d1": ("", "Document one."), "d9": (None, None)})
    store.close()
    return [str(tmp_path / "r"), str(tmp_path / "s")], ["--banks", str(tmp_path / "banks")], ["--documents", str(tmp_path / "documents.sqlite")]


def test_clis_name_skipped_topics_write_per_run_legacy_files_and_refuse_empty_input(tmp_path, capsys):
    runs, banks, documents = write_cli_inputs(tmp_path)
    legacy = tmp_path / "legacy"
    judge_main([*runs, *banks, *documents, "--backend", "stub-yes", "--eligibility", "reference_filter", "--out", str(tmp_path / "out"), "--legacy-dir", str(legacy)])
    assert "skipping 2 reports on topics without a nugget bank: T9" in capsys.readouterr().out
    score_main(["--labels", str(tmp_path / "out.labels.jsonl"), "--runs", *runs, *banks, "--out", str(tmp_path / "out"), "--legacy-dir", str(legacy)])
    assert "skipping 2 run reports on topics without a nugget bank: T9" in capsys.readouterr().out

    assert sorted(path.name for path in legacy.iterdir()) == ["all-scores.tsv", "r.judgments.jsonl", "s.judgments.jsonl"]
    for run_id in ("r", "s"):
        reports, _ = read_judgments(legacy / f"{run_id}.judgments.jsonl", BANKS)
        assert reports == [Report(run_id, "T1", REPORT.sentences)]
    assert (legacy / "all-scores.tsv").read_text() == (tmp_path / "out.scores.tsv").read_text()
    score_main([str(legacy / "r.judgments.jsonl"), str(legacy / "s.judgments.jsonl"), *banks, "--out", str(tmp_path / "from-legacy")])
    assert (tmp_path / "from-legacy.scores.tsv").read_text() == (tmp_path / "out.scores.tsv").read_text()

    with pytest.raises(ValueError, match="no reports left to judge"):
        judge_main([str(tmp_path / "only-T9"), *banks, *documents, "--backend", "stub-yes", "--eligibility", "reference_filter", "--out", str(tmp_path / "none")])
    with pytest.raises(ValueError, match="no reports left to score"):
        score_main(["--labels", str(tmp_path / "out.labels.jsonl"), "--runs", str(tmp_path / "only-T9"), *banks, "--out", str(tmp_path / "none")])


def test_scoring_labels_without_nugget_matches_fails(tmp_path):
    runs, banks, documents = write_cli_inputs(tmp_path)
    components = ["doc_relevance", "attestation", "citation_need", "first_instance"]
    judge_main([*runs, *banks, *documents, "--backend", "stub-yes", "--eligibility", "reference_filter", "--out", str(tmp_path / "out"), "--components", *components])
    with pytest.raises(ValueError, match=re.escape("--labels have no ['nugget_match'] labels for run r topic T1")):
        score_main(["--labels", str(tmp_path / "out.labels.jsonl"), "--runs", *runs, *banks, "--out", str(tmp_path / "out")])


def test_live_backends_need_a_cache_and_topics_narrow_the_reports(tmp_path, capsys):
    runs, banks, documents = write_cli_inputs(tmp_path)
    with pytest.raises(SystemExit):
        judge_main([*runs, *banks, "--backend", "http", "--model", "m", "--base-url", "http://fake/v1", "--eligibility", "reference_filter",
                    "--out", str(tmp_path / "out"), "--components", "citation_need"])
    assert "--backend http needs --cache" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        judge_main([*runs, *banks, "--backend", "http", "--model", "m", "--base-url", "http://fake/v1", "--eligibility", "reference_filter",
                    "--cache", str(tmp_path / "cache.sqlite"), "--out", str(tmp_path / "out"), "--components", "nugget_match"])
    assert "the nugget_match prompt v2 names ['background', 'problem_statement', 'title']; give --requests" in capsys.readouterr().err

    judge_main([*runs, *banks, *documents, "--backend", "stub-no", "--eligibility", "reference_filter", "--out", str(tmp_path / "out"), "--topics", "T1"])
    output = capsys.readouterr().out
    assert "--topics keeps 2 reports" in output
    assert "citation_need: 6 items, 6 to judge, 0 cache hits, 6 backend calls, 0 failed, 6 without probability" in output
    with pytest.raises(ValueError, match="--topics T9: no reports with a nugget bank for these topics"):
        judge_main([*runs, *banks, *documents, "--backend", "stub-no", "--eligibility", "reference_filter", "--out", str(tmp_path / "out"), "--topics", "T9"])
    score_main(["--labels", str(tmp_path / "out.labels.jsonl"), "--runs", *runs, *banks, "--out", str(tmp_path / "out"), "--topics", "T1"])
    assert "--topics keeps 2 reports" in capsys.readouterr().out


def test_templates_may_use_a_subset_of_the_item_fields_but_never_a_field_the_item_lacks():
    prompt = Prompt("system", "Sentence: {sentence}")
    assert prompt.fields == {"sentence"} and prompt.render({"sentence": "S.", "title": "unused"}) == ("system", "Sentence: S.")
    with pytest.raises(ValueError, match=re.escape("the prompt names ['sentense'], which the item does not have")):
        Prompt("system", "Sentence: {sentense}").render({"sentence": "S."})
    with pytest.raises(ValueError, match=re.escape("the prompt names ['title']")):
        Prompt("Request: {title}", "{sentence}").render({"sentence": "S.", "title": None})
    assert Prompt("Request: {title}", "{sentence}").render({"sentence": "S.", "title": "T"}) == ("Request: T", "S.")


def test_v1_renders_byte_identically_to_argue_eval_and_keeps_its_content_keys():
    sentence = "Nordic walking reduces impact load on the joints by about 30% {not a field}."
    document = "Title: Nordic walking\n\nContent: Compared with running, it reduces joint load by 30%."
    items = {
        "attestation": attestation.Item(sentence, document),
        "nugget_match": nugget_match.Item(sentence, "Why is it good?", "less joint load", "A title", "A background", "A problem"),
        "citation_need": citation_need.Item(sentence),
        "first_instance": first_instance.Item(sentence, ("Nordic walking uses poles.", "It was developed in Finland.")),
    }
    phase2_proof = {"attestation": "d13d91fed511a546", "nugget_match": "14876faa1593d56c", "citation_need": "7d04c44eb4b762c9", "first_instance": "ab0a2fd163f6da74"}
    for component, item in items.items():
        system, user = item.prompt("v1")
        assert hashlib.sha256((system + "\x00" + user).encode()).hexdigest()[:16] == phase2_proof[component], component
    old_key = hashlib.sha256(json.dumps(["nugget_match", {"answer": "less joint load", "question": "Why is it good?", "sentence": sentence}],
                                        ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    assert LabelCache.content_key("nugget_match", items["nugget_match"].content("v1")) == old_key
    assert items["first_instance"].content("v1") == {"sentence": sentence, "previous_sentences": ("Nordic walking uses poles.", "It was developed in Finland.")}


def test_v2_is_the_default_and_keeps_v1_first_instance(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace())
    backend = HttpBackend("m", "http://fake/v1")
    for component in ("attestation", "citation_need", "nugget_match"):
        assert "prompt=v2" in backend.evaluator(component) and backend.prompt_hash(component) == Prompt.load(component, "v2").sha256, component
    assert Prompt.load("first_instance", "v2") == Prompt.load("first_instance", "v1")


@pytest.fixture
def prompts_with_a_request_version(tmp_path, monkeypatch):
    shutil.copytree(PROMPTS, tmp_path / "prompts")
    (tmp_path / "prompts" / "test-request").mkdir()
    (tmp_path / "prompts" / "test-request" / "nugget_match.system.txt").write_text("Report request: {title}\n{problem_statement}\n", encoding="utf-8")
    (tmp_path / "prompts" / "test-request" / "nugget_match.user.txt").write_text("{sentence} / {nugget_question} / {nugget_answer}\n", encoding="utf-8")
    monkeypatch.setattr("autoargue.components.prompt.PROMPTS", tmp_path / "prompts")
    Prompt.load.cache_clear()
    yield
    Prompt.load.cache_clear()


def test_per_component_prompt_versions_need_requests_and_key_and_name_each_component(tmp_path, prompts_with_a_request_version, monkeypatch, capsys):
    item = nugget_match.Item("A.", "q0?", "x", "Title", "Background", "Problem")
    assert item.prompt("test-request") == ("Report request: Title\nProblem", "A. / q0? / x")
    assert item.content("test-request") == {"sentence": "A.", "question": "q0?", "answer": "x", "title": "Title", "problem_statement": "Problem"}
    assert LabelCache.content_key("nugget_match", item.content("test-request")) != LabelCache.content_key("nugget_match", item.content("v1"))
    with pytest.raises(ValueError, match=re.escape("the prompt names ['problem_statement', 'title'], which the item does not have")):
        nugget_match.Item("A.", "q0?", "x").prompt("test-request")

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace())
    backend = HttpBackend("m", "http://fake/v1", prompt_versions={"nugget_match": "test-request"})
    assert "prompt=test-request" in backend.evaluator("nugget_match") and "prompt=v2" in backend.evaluator("attestation")

    runs, banks, documents = write_cli_inputs(tmp_path)
    common = [*runs, *banks, "--eligibility", "reference_filter", "--backend", "http", "--model", "m", "--base-url", "http://fake/v1",
              "--cache", str(tmp_path / "cache.sqlite"), "--out", str(tmp_path / "out"), "--components", "citation_need", "nugget_match"]
    with pytest.raises(SystemExit):
        judge_main([*common, "--prompt-version", "nugget_match=test-request"])
    assert "the nugget_match prompt test-request names ['problem_statement', 'title']; give --requests" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        judge_main([*common, "--prompt-version", "citation_need=test-request"])
    assert "prompt test-request/citation_need: [Errno 2] No such file or directory" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        judge_main([*common, "--prompt-version", "v1", "nugget_match=test-request"])
    assert "--prompt-version takes one VERSION, or COMPONENT=VERSION pairs" in capsys.readouterr().err

    (tmp_path / "requests.jsonl").write_text(json.dumps({"topic_id": "T1", "title": "Title", "background": "Background", "problem_statement": "Problem",
                                                         "collection_id": "c", "limit": 10}) + "\n", encoding="utf-8")
    seen = []

    def answer_yes(self, component, items):
        seen.extend((component, item.prompt(self.prompt_versions.get(component, DEFAULT_VERSION))) for item in items)
        return [Judgment(True, 0.9, "YES") for _ in items]

    monkeypatch.setattr(HttpBackend, "judge", answer_yes)
    judge_main([*common, "--prompt-version", "nugget_match=test-request", "--requests", str(tmp_path / "requests.jsonl")])
    # runs r and s cite d1 in the same sentence, so their two nugget_match items render one prompt and share one call
    assert [prompt for component, prompt in seen if component == "nugget_match"] == [("Report request: Title\nProblem", "A. / q0? / x")]
    evaluators = dict(sqlite3.connect(tmp_path / "cache.sqlite").execute("SELECT component, evaluator FROM labels GROUP BY component").fetchall())
    assert "prompt=test-request" in evaluators["nugget_match"] and "prompt=v2" in evaluators["citation_need"]
    labels = Label.load_jsonl(tmp_path / "out.labels.jsonl")
    assert [label.evaluator for label in labels if label.component == "nugget_match"] == [evaluators["nugget_match"]] * 2

    every_component = [*runs, *banks, *documents, "--eligibility", "reference_filter", "--backend", "http", "--model", "m", "--base-url", "http://fake/v1",
                       "--cache", str(tmp_path / "cache.sqlite"), "--requests", str(tmp_path / "requests.jsonl")]
    judge_main([*every_component, "--out", str(tmp_path / "default")])
    judge_main([*every_component, "--out", str(tmp_path / "mixed"), "--prompt-version", "nugget_match=test-request"])
    default_labels = Label.load_jsonl(tmp_path / "default.labels.jsonl")
    Label.save_jsonl(default_labels + [label for label in Label.load_jsonl(tmp_path / "mixed.labels.jsonl") if label.component == "nugget_match"],
                     tmp_path / "both.labels.jsonl")
    scoring = ["--labels", str(tmp_path / "both.labels.jsonl"), "--runs", *runs, *banks, "--out", str(tmp_path / "both")]
    with pytest.raises(ValueError, match="nugget_match labels in the scored reports come from several evaluators"):
        score_main(scoring)
    score_main([*scoring, "--evaluator", f"nugget_match={evaluators['nugget_match']}"])
    chosen = json.loads((tmp_path / "both.rules.json").read_text())["evaluators"]
    assert chosen == {label.component: label.evaluator for label in default_labels} | {"nugget_match": evaluators["nugget_match"]}
    assert "prompt=v2" in chosen["attestation"] and "prompt=test-request" in chosen["nugget_match"]

    (tmp_path / "requests.jsonl").write_text(json.dumps({"topic_id": "T2", "title": "t", "background": "b", "problem_statement": "p"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape("topics missing from the requests: ['T1']")):
        judge_main([*common, "--prompt-version", "nugget_match=test-request", "--requests", str(tmp_path / "requests.jsonl")])


def test_a_prompt_edited_under_the_same_version_name_is_refused_by_the_cache(tmp_path, prompts_with_a_request_version, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace())
    monkeypatch.setattr(HttpBackend, "judge", lambda self, component, items: [Judgment(True, 0.9, "YES") for _ in items])
    backend = HttpBackend("m", "http://fake/v1", prompt_versions={"nugget_match": "test-request"})
    requests = {"T1": Request("T1", "Title", "Background", "Problem")}

    def judge_with_the_cache(backend, components):
        cache = LabelCache(tmp_path / "cache.sqlite")
        labels = judge([REPORT], BANKS, backend, "reference_filter", cache, components, requests=requests)
        cache.close()
        return labels

    first = judge_with_the_cache(backend, ("citation_need", "nugget_match"))
    assert judge_with_the_cache(backend, ("citation_need", "nugget_match")) == first
    registered = dict(sqlite3.connect(tmp_path / "cache.sqlite").execute("SELECT component, prompt_sha256 FROM prompts"))
    assert registered == {"citation_need": Prompt.load("citation_need", "v2").sha256, "nugget_match": Prompt.load("nugget_match", "test-request").sha256}
    judge_with_the_cache(StubBackend(True), ("citation_need",))
    assert sqlite3.connect(tmp_path / "cache.sqlite").execute("SELECT COUNT(*) FROM prompts").fetchone() == (2,)

    (tmp_path / "prompts" / "test-request" / "nugget_match.user.txt").write_text("{sentence} / {nugget_question} / {nugget_answer}, edited\n", encoding="utf-8")
    Prompt.load.cache_clear()
    with pytest.raises(ValueError, match=r"prompt files for nugget_match under evaluator '.*prompt=test-request.*' changed since this cache was written .*; use a new version name"):
        judge_with_the_cache(backend, ("citation_need", "nugget_match"))

    (tmp_path / "prompts" / "test-request" / "citation_need.system.txt").write_text("Answer YES or NO. {\n", encoding="utf-8")
    (tmp_path / "prompts" / "test-request" / "citation_need.user.txt").write_text("{sentence}\n", encoding="utf-8")
    runs, banks, documents = write_cli_inputs(tmp_path)
    with pytest.raises(SystemExit):
        judge_main([*runs, *banks, "--eligibility", "reference_filter", "--backend", "http", "--model", "m", "--base-url", "http://fake/v1",
                    "--cache", str(tmp_path / "cli.sqlite"), "--out", str(tmp_path / "out"), "--components", "citation_need", "--prompt-version", "test-request"])
    assert "prompt test-request/citation_need: Single '{' encountered in format string" in capsys.readouterr().err

