import gzip
import json
import re

import pytest

from autoargue.components import attestation
from autoargue.judging.backend import StubBackend
from autoargue.judging.judge import judge
from autoargue.records.bank import Answer, Nugget, NuggetBank
from autoargue.records.documents import DocumentStore
from autoargue.records.documents import main as documents_main
from autoargue.records.report import Report, Sentence


def write_jsonl(path, records, opener=open):
    with opener(path, "wt", encoding="utf-8") as jsonl:
        jsonl.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in records)


def run_record(run_id, citations):
    return {"metadata": {"run_id": run_id, "topic_id": "T1", "team_id": "t"}, "responses": [{"text": "S.", "citations": citations}]}


def test_store_keeps_cited_documents_records_missing_ones_tops_up_and_formats_title_less_records_like_argue_eval(tmp_path, capsys):
    write_jsonl(tmp_path / "eng-docs.jsonl.gz", [
        {"id": "d1", "text": "One.", "url": "u1", "date": "2024"},
        {"id": "d2", "text": "Two.", "url": "u2", "date": "2024"},
        {"id": "d3", "text": "Three.", "url": "u3", "date": "2024"},
    ], gzip.open)
    write_jsonl(tmp_path / "zho-docs.jsonl.gz", [{"text": "四。", "id": "d4", "title": "Four"}, {"id": "d5", "text": "", "url": "u5"}, {"id": "d1", "text": "Other one."}], gzip.open)
    write_jsonl(tmp_path / "late-docs.jsonl.gz", [{"id": "d9", "text": "Nine."}], gzip.open)
    write_jsonl(tmp_path / "run-a", [run_record("a", {"d1": 1.0, "d4": 0.5, "d9": 0.1})])
    write_jsonl(tmp_path / "run-b", [run_record("b", ["d2", "d5"])])
    collections = [str(tmp_path / "eng-docs.jsonl.gz"), str(tmp_path / "zho-docs.jsonl.gz")]
    store_path = tmp_path / "documents.sqlite"

    documents_main([*collections, "--runs", str(tmp_path / "run-a"), "--out", str(store_path)])
    output = capsys.readouterr().out
    assert "3 cited doc ids in 1 run files; 0 already stored; looking for 3" in output
    assert "eng-docs.jsonl.gz: found 1, 0 of them already stored from an earlier file and kept as they were; 2 still missing" in output
    assert "zho-docs.jsonl.gz: found 2, 1 of them already stored from an earlier file and kept as they were: d1; 1 still missing" in output
    assert "done: 2 of 3 cited doc ids have a document" in output and "0 of them with empty text" in output
    assert "1 are in no collection and are recorded as missing: d9" in output
    assert DocumentStore(store_path).get(["d1", "d4", "d9"]) == {"d1": ("", "One."), "d4": ("Four", "四。"), "d9": (None, None)}

    bank = {"T1": NuggetBank("T1", (Nugget("n0", "q?", "OR", None, (Answer("n0a0", "x", ("d1",)),)),))}
    known_missing = judge([Report("a", "T1", (Sentence("S.", ("d1", "d9")),))], bank, StubBackend(True), "reference_filter",
                          components=("attestation",), documents=DocumentStore(store_path))
    assert {(label.doc_id, label.value) for label in known_missing} == {("d1", True), ("d9", False)}
    with pytest.raises(ValueError, match=re.escape("1 cited doc ids were never looked up for the document store, e.g. ['d2']")):
        judge([Report("b", "T1", (Sentence("S.", ("d2",)),))], bank, StubBackend(True), "reference_filter", components=("attestation",), documents=DocumentStore(store_path))

    documents_main([*collections, "--runs", str(tmp_path / "run-a"), str(tmp_path / "run-b"), "--out", str(store_path)])
    output = capsys.readouterr().out
    assert "5 cited doc ids in 2 run files; 2 already stored; looking for 3" in output and "1 of them with empty text" in output
    documents_main([str(tmp_path / "late-docs.jsonl.gz"), "--runs", str(tmp_path / "run-a"), "--out", str(store_path)])
    assert "3 cited doc ids in 1 run files; 2 already stored; looking for 1" in capsys.readouterr().out

    store = DocumentStore(store_path)
    assert store.get(["d1", "d2", "d3", "d4", "d5", "d9"]) == {
        "d1": ("", "One."), "d2": ("", "Two."), "d4": ("Four", "四。"), "d5": ("", ""), "d9": ("", "Nine."),
    }
    assert attestation.document(*store.get(["d1"])["d1"]) == "Title: \n\nContent: One."
    assert attestation.document(*store.get(["d4"])["d4"]) == "Title: Four\n\nContent: 四。"
