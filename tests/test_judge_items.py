import dataclasses
import json
import re

import pytest

from autoargue.components import citation_need
from autoargue.judging.backend import Backend, Judgment
from autoargue.judging.cache import LabelCache
from autoargue.judging.judge import JudgingFailed, judge, judge_items
from autoargue.judging.judge import main as judge_main
from autoargue.records.bank import Answer, Nugget, NuggetBank
from autoargue.records.label import Label
from autoargue.records.report import Report, Sentence

UNPARSEABLE = Judgment(None, None, "MAYBE", "expected YES or NO, got 'MAYBE'")
BANK = NuggetBank("T1", (Nugget("n0", "q?", "OR", None, (Answer("n0a0", "x", ("d1",)),)),))


class ScriptedBackend(Backend):
    def __init__(self, unparseable=()):
        self.unparseable = unparseable
        self.calls = []

    def evaluator(self, component):
        return "scripted"

    def judge(self, component, items):
        self.calls += [item.sentence for item in items]
        return [UNPARSEABLE if item.sentence in self.unparseable else Judgment(item.sentence != "B.", 0.8, "YES" if item.sentence != "B." else "NO") for item in items]


def test_items_without_reports_get_one_judgment_each_in_order_and_equal_content_shares_one_call_with_a_cache(tmp_path):
    items = [citation_need.Item("A."), citation_need.Item("B."), citation_need.Item("A.")]
    expected = [Judgment(True, 0.8, "YES"), Judgment(False, 0.8, "NO"), Judgment(True, 0.8, "YES")]
    cache = LabelCache(tmp_path / "cache.sqlite")
    backend = ScriptedBackend()
    assert judge_items("citation_need", items, backend, cache) == expected
    assert backend.calls == ["A.", "B."]
    again = ScriptedBackend()
    assert judge_items("citation_need", items, again, cache) == expected and again.calls == []
    assert (cache.count("scripted"), cache.count("%script%"), cache.count("other")) == (2, 2, 0)
    uncached = ScriptedBackend()
    assert judge_items("citation_need", items, uncached) == expected and uncached.calls == ["A.", "B.", "A."]


def test_failed_items_raise_judging_failed_with_their_records_and_the_rerun_sends_only_them(tmp_path):
    items = [citation_need.Item("A."), citation_need.Item("C."), citation_need.Item("B.")]
    cache = LabelCache(tmp_path / "cache.sqlite")
    with pytest.raises(JudgingFailed, match="1 citation_need items failed \\(first: expected YES or NO, got 'MAYBE'\\); written to") as raised:
        judge_items("citation_need", items, ScriptedBackend(unparseable=("C.",)), cache, failures_path=tmp_path / "out.failures.jsonl")
    record = {"component": "citation_need", "content_key": LabelCache.content_key("citation_need", dataclasses.asdict(items[1])), "error": UNPARSEABLE.error, "raw": "MAYBE"}
    assert raised.value.failures == [record]
    assert [json.loads(line) for line in open(tmp_path / "out.failures.jsonl")] == [record]
    assert cache.count("scripted") == 2

    rerun = ScriptedBackend()
    assert judge_items("citation_need", items, rerun, cache) == [Judgment(True, 0.8, "YES"), Judgment(True, 0.8, "YES"), Judgment(False, 0.8, "NO")]
    assert rerun.calls == ["C."]


def test_the_call_limit_refuses_before_sending_anything_and_is_not_a_judging_failure(tmp_path):
    backend = ScriptedBackend()
    with pytest.raises(RuntimeError, match="citation_need: 2 backend calls needed, over the call limit of 1; nothing was sent") as raised:
        judge_items("citation_need", [citation_need.Item("A."), citation_need.Item("B.")], backend, LabelCache(tmp_path / "cache.sqlite"), call_limit=1)
    assert not isinstance(raised.value, JudgingFailed) and backend.calls == []


def test_without_a_failures_path_or_a_cache_the_failure_message_claims_neither():
    with pytest.raises(JudgingFailed) as raised:
        judge_items("citation_need", [citation_need.Item("A."), citation_need.Item("C.")], ScriptedBackend(unparseable=("C.",)))
    assert str(raised.value) == ("1 citation_need items failed (first: expected YES or NO, got 'MAYBE'); not written to a file (no failures_path); "
                                 "the records are on JudgingFailed.failures; no cache, so a re-run sends every item again")
    assert [failure["raw"] for failure in raised.value.failures] == ["MAYBE"]


def test_only_with_more_than_one_component_is_refused_before_any_call():
    backend = ScriptedBackend()
    with pytest.raises(ValueError, match=re.escape("only needs exactly one component, got ['citation_need', 'first_instance']: label keys differ in shape")):
        judge([Report("r", "T1", (Sentence("A.", ()), Sentence("B.", ())))], {"T1": BANK}, backend, "reference_filter",
              components=("first_instance", "citation_need"), only={("r", "T1", 1)})
    assert backend.calls == []


def test_the_judge_cli_renames_the_failures_file_of_an_earlier_run_and_never_overwrites_a_renamed_one(tmp_path, capsys):
    (tmp_path / "run").write_text(json.dumps({"metadata": {"run_id": "r", "topic_id": "T1"}, "responses": [{"text": "A.", "citations": []}]}) + "\n", encoding="utf-8")
    (tmp_path / "banks").mkdir()
    BANK.save_export(tmp_path / "banks" / "T1.json")
    arguments = [str(tmp_path / "run"), "--banks", str(tmp_path / "banks"), "--backend", "stub-yes", "--eligibility", "reference_filter",
                 "--components", "citation_need", "--out", str(tmp_path / "out")]
    for earlier in ("first earlier run\n", "second earlier run\n"):
        (tmp_path / "out.failures.jsonl").write_text(earlier, encoding="utf-8")
        judge_main(arguments)
    assert not (tmp_path / "out.failures.jsonl").exists() and len(Label.load_jsonl(tmp_path / "out.labels.jsonl")) == 1
    superseded = sorted(tmp_path.glob("out.failures.jsonl.deprecated-superseded-*"))
    assert [path.read_text(encoding="utf-8") for path in superseded] == ["first earlier run\n", "second earlier run\n"]
    assert all(re.fullmatch(r"out\.failures\.jsonl\.deprecated-superseded-\d{8}T\d{6}\.\d{6}Z", path.name) for path in superseded)
    assert f"renamed the failures file of an earlier run to {superseded[1]}" in capsys.readouterr().out
