import copy
import csv
import dataclasses
import math
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pytest

from autoargue.evaluation.agreement import bootstrap_kappa_difference, calibration, cohen_kappa
from autoargue.evaluation.agreement import main as agreement_main
from autoargue.formats.argue_dump import ArgueDump
from autoargue.formats.argue_dump import main as human_labels_main
from autoargue.judging.backend import StubBackend
from autoargue.judging.judge import judge
from autoargue.records.bank import Answer, Nugget, NuggetBank
from autoargue.records.documents import DocumentStore
from autoargue.records.label import Label
from autoargue.records.report import Report, Sentence


TABLES = {
    "topics": (["id", "topic_id", "title"], [["1", "T1", "a\\ttitle"], ["2", "toy-9", "toy"]]),
    "task_assignments": (["id", "user_fk", "topic_fk", "phase", "status"], [["1", "7", "1", "2", "done"], ["2", "7", "1", "3", "done"], ["3", "7", "1", "4", "done"]]),
    "high_level_questions": (["id", "topic_fk", "title", "order_index"], [["10", "1", "later", "1"], ["11", "1", "first", "0"]]),
    "nuggets": (["id", "topic_fk", "high_level_question_fk", "question", "aggregator_type", "order_index"], [
        ["20", "1", "10", "q-late?", "OR", "0"],
        ["21", "1", "11", "q-first?", "AND", "1"],
        ["22", "1", "11", "q-second?", "OR", "0"],
        ["23", "1", "\\N", "draft?", "OR", "0"],
    ]),
    "nugget_answers": (["id", "nugget_fk", "answer_text"], [["30", "22", "a"], ["32", "21", "b1"], ["31", "21", "b2"], ["33", "20", "c"], ["34", "23", "draft"]]),
    "nugget_answer_snippets": (["id", "nugget_answer_fk", "snippet_fk"], [["1", "30", "40"], ["2", "30", "41"], ["3", "31", "42"], ["4", "32", "43"], ["5", "32", "40"], ["6", "33", "42"]]),
    "snippets": (["id", "document_fk", "span_text"], [["40", "50", "x"], ["41", "50", "y"], ["42", "51", "z"], ["43", "52", "w"]]),
    "documents": (["id", "doc_id", "content_cached"], [["50", "d1", "one"], ["51", "d2", "two"], ["52", "d3", "three"]]),
    "rag_runs": (["id", "topic_fk", "topic_id", "run_id"], [["60", "1", "T1", "r"], ["61", "2", "9", "r"]]),
    "rag_sentences": (["id", "rag_run_fk", "sentence_index", "text"], [
        ["70", "60", "0", "Cited one."], ["71", "60", "1", "Uncited\\tflagged."], ["72", "60", "2", "Cited two."], ["73", "60", "3", "Uncited."], ["74", "61", "0", "Toy."],
    ]),
    "rag_citations": (["id", "rag_sentence_fk", "doc_id"], [["1", "70", "d1"], ["2", "72", "d2"], ["3", "72", "d3"]]),
    "citation_groundings": (["id", "rag_sentence_fk", "doc_id", "annotator_fk", "support_level"], [
        ["1", "70", "d1", "7", "partially_supported"], ["2", "72", "d2", "7", "fully_supported"], ["3", "72", "d2", "8", "fully_supported"],
    ]),
    "nugget_links": (["id", "rag_sentence_fk", "annotator_fk", "link_type", "nugget_answer_fk", "nugget_fk", "high_level_question_fk"], [
        ["1", "70", "7", "nugget_answer", "30", "\\N", "\\N"], ["2", "70", "7", "nugget_not_applicable", "\\N", "21", "\\N"],
        ["3", "70", "7", "nugget_not_applicable", "\\N", "20", "\\N"],
        ["4", "71", "7", "hlq_not_applicable", "\\N", "\\N", "11"], ["5", "71", "7", "hlq_not_applicable", "\\N", "\\N", "10"],
        ["6", "71", "7", "no_citation_needed", "\\N", "\\N", "\\N"],
        ["7", "72", "7", "nugget_answer", "32", "\\N", "\\N"], ["8", "72", "7", "other_relevant_answer", "\\N", "20", "\\N"],
        ["9", "73", "7", "hlq_not_applicable", "\\N", "\\N", "11"], ["10", "73", "7", "hlq_not_applicable", "\\N", "\\N", "10"],
        ["11", "73", "7", "other_irrelevant_information", "\\N", "\\N", "\\N"],
    ]),
}
REPORT = Report("r", "T1", (Sentence("Cited one.", ("d1",)), Sentence("Uncited\tflagged.", ()), Sentence("Cited two.", ("d2", "d3")), Sentence("Uncited.", ())))


def write_dump(path, tables):
    with gzip.open(path, "wt", encoding="utf-8") as dump:
        dump.write("--\n-- PostgreSQL database dump\n--\n\\restrict key\n")
        for table, (columns, rows) in tables.items():
            dump.write(f"COPY public.{table} ({', '.join(columns)}) FROM stdin;\n")
            dump.writelines("\t".join(row) + "\n" for row in rows)
            dump.write("\\.\n\n")
    return path


@pytest.fixture
def dump_path(tmp_path):
    return write_dump(tmp_path / "dump.sql.gz", TABLES)


def positions(labels, component):
    return {(label.sentence_index, label.doc_id or label.answer_id): (label.value, label.raw) for label in labels if label.component == component}


def test_dump_banks_follow_the_board_order_and_export(dump_path, tmp_path):
    dump = ArgueDump.read(dump_path)
    expected = NuggetBank("T1", (
        Nugget("n0", "q-second?", "OR", None, (Answer("n0a0", "a", ("d1",)),)),
        Nugget("n1", "q-first?", "AND", None, (Answer("n1a0", "b2", ("d2",)), Answer("n1a1", "b1", ("d1", "d3")))),
        Nugget("n2", "q-late?", "OR", None, (Answer("n2a0", "c", ("d2",)),)),
    ))
    assert dump.banks() == {"T1": expected}
    expected.save_export(tmp_path / "T1.json")
    assert NuggetBank.load_export(tmp_path / "T1.json") == expected
    assert dump.completeness() == {"T1": {"p2_approved": True, "p3_done": 1, "p3_assignments": 1, "p4_done": 1, "p4_assignments": 1, "complete": True}}
    unapproved = copy.deepcopy(TABLES)
    unapproved["task_assignments"][1][0] = unapproved["task_assignments"][1][0][:4] + ["under_review"]
    assert ArgueDump.read(write_dump(tmp_path / "unapproved.sql.gz", unapproved)).completeness()["T1"]["complete"] is False


def test_nugget_match_raw_says_how_the_annotator_resolved_the_answers_nugget(tmp_path):
    # sentence 2 links n1a1 (q-first?); marking q-second? not applicable finishes it, with q-late? resolved by the given link (row 8 replaced)
    def raw_on_sentence_2(q_late_link, *more_links):
        tables = copy.deepcopy(TABLES)
        tables["nugget_links"][1][7] = q_late_link
        tables["nugget_links"][1].extend([["13", "72", "7", "nugget_not_applicable", "\\N", "22", "\\N"], *more_links])
        labels, _, _ = ArgueDump.read(write_dump(tmp_path / "dump.sql.gz", tables)).labels({("r", "T1"): REPORT})
        return {answer_id: (value, raw) for (index, answer_id), (value, raw) in positions(labels, "nugget_match").items() if index == 2}

    other_answer = ["8", "72", "7", "other_relevant_answer", "\\N", "20", "\\N"]
    assert raw_on_sentence_2(other_answer) == {"n0a0": (False, "nugget_na"), "n1a0": (False, "sibling"), "n1a1": (True, "linked"), "n2a0": (False, "other_answer")}
    assert raw_on_sentence_2(["8", "72", "7", "hlq_not_applicable", "\\N", "\\N", "10"])["n2a0"] == (False, "hlq_na")
    assert raw_on_sentence_2(other_answer, ["14", "72", "7", "nugget_not_applicable", "\\N", "20", "\\N"])["n2a0"] == (False, "nugget_na+other_answer")


def test_dump_labels_only_on_done_sentences_with_citation_need_justified_in_raw_and_gaps_counted(dump_path):
    labels, counts, gaps = ArgueDump.read(dump_path).labels({("r", "T1"): REPORT})
    assert positions(labels, "attestation") == {(0, "d1"): (False, "partially_supported"), (2, "d2"): (True, "fully_supported")}
    assert positions(labels, "nugget_match") == {
        (0, "n0a0"): (True, "linked"), (0, "n1a0"): (False, "nugget_na"), (0, "n1a1"): (False, "nugget_na"), (0, "n2a0"): (False, "nugget_na"),
        # the uncited sentences 1 and 3 are done too: both high-level questions marked not applicable
        **{(index, answer_id): (False, "hlq_na") for index in (1, 3) for answer_id in ("n0a0", "n1a0", "n1a1", "n2a0")},
    }
    assert positions(labels, "citation_need") == {(1, None): (False, "no_citation_needed"), (3, None): (True, "other_irrelevant_information")}
    assert {label.evaluator for label in labels} == {"human:phase3", "human:phase4"}
    assert (counts["sentences done"], counts["sentences not done"], counts["other_relevant_answer"]) == (3, 1, 1)
    assert counts["nugget_answer links on sentences that are not done (no label)"] == 1
    assert gaps["T1"] == {"cited pairs without a Phase 3 level": 1, "sentences not done": 1}


def test_link_on_an_uncited_sentence_is_a_nugget_match_label(tmp_path):
    # sentence 3 cites nothing; its q-late? link replaces the high-level question q-late? being marked not applicable
    tables = copy.deepcopy(TABLES)
    tables["nugget_links"][1][9] = ["10", "73", "7", "nugget_answer", "33", "\\N", "\\N"]
    labels, _, _ = ArgueDump.read(write_dump(tmp_path / "dump.sql.gz", tables)).labels({("r", "T1"): REPORT})
    on_sentence_3 = {answer_id: found for (index, answer_id), found in positions(labels, "nugget_match").items() if index == 3}
    assert on_sentence_3 == {"n0a0": (False, "hlq_na"), "n1a0": (False, "hlq_na"), "n1a1": (False, "hlq_na"), "n2a0": (True, "linked")}


@pytest.mark.parametrize("table, row, change, message", [
    ("citation_groundings", ["4", "70", "d1", "8", "not_supported"], None, "two different Phase 3 levels"),
    ("nugget_links", ["12", "70", "8", "nugget_not_applicable", "\\N", "22", "\\N"], None, "Phase 4 links from more than one annotator"),
    ("nugget_links", ["12", "70", "7", "nugget_answer", "34", "\\N", "\\N"], None, "targets answer row 34, which is not on the topic's approved board"),
])
def test_inconsistent_dump_rows_fail(tmp_path, table, row, change, message):
    tables = copy.deepcopy(TABLES)
    tables[table][1].append(row)
    with pytest.raises(ValueError, match=message):
        ArgueDump.read(write_dump(tmp_path / "dump.sql.gz", tables)).labels({("r", "T1"): REPORT})


def test_dump_text_that_differs_from_the_run_file_fails(dump_path):
    changed = Report("r", "T1", (Sentence("Cited 1.", ("d1",)), *REPORT.sentences[1:]))
    with pytest.raises(ValueError, match="run r topic T1 sentence 0: the dump's text differs from the run file's"):
        ArgueDump.read(dump_path).labels({("r", "T1"): changed})
    with pytest.raises(ValueError, match="the report is not in the given run files"):
        ArgueDump.read(dump_path).labels({})


def test_kappa_and_calibration():
    assert cohen_kappa(20, 5, 10, 15) == pytest.approx(0.4)
    assert math.isnan(cohen_kappa(10, 0, 0, 0))
    assert calibration([(0.05, False), (0.15, True), (0.95, True), (1.0, True)]) == [
        (0.0, 0.1, 1, 0.05, 0.0), (0.1, 0.2, 1, 0.15, 1.0), (0.9, 1.0, 2, 0.975, 1.0),
    ]


def test_agreement_on_judge_labels_pairs_by_position_leaves_out_missing_documents_and_reports_eligibility_drift(dump_path, tmp_path, capsys):
    (tmp_path / "run").write_text(json.dumps({"metadata": {"run_id": "r", "topic_id": "T1", "team_id": "t"},
                                              "responses": [{"text": s.text, "citations": list(s.citations)} for s in REPORT.sentences]}) + "\n", encoding="utf-8")
    human_labels_main([str(dump_path), "--runs", str(tmp_path / "run"), "--out", str(tmp_path / "human")])
    banks = NuggetBank.load_export_dir(tmp_path / "human.banks")
    documents = DocumentStore(tmp_path / "documents.sqlite")
    documents.put({"d1": ("", "One."), "d2": ("", "Two."), "d3": (None, None)})
    Label.save_jsonl(judge([REPORT], banks, StubBackend(True), "reference_filter", documents=documents), tmp_path / "model.labels.jsonl")
    drifted = NuggetBank("T1", (banks["T1"].nuggets[0], banks["T1"].nuggets[1], Nugget("n2", "q-late?", "OR", None, (Answer("n2a0", "c", ("d2", "d9")),))))
    (tmp_path / "drifted").mkdir()
    drifted.save_export(tmp_path / "drifted" / "T1.json")
    capsys.readouterr()

    agreement_main(["--human", str(tmp_path / "human.labels.jsonl"), "--human-banks", str(tmp_path / "human.banks"), "--banks", str(tmp_path / "drifted"),
                    "--labels", str(tmp_path / "model.labels.jsonl"), "--runs", str(tmp_path / "run"), "--examples", "1", "--out", str(tmp_path / "agree")])
    output = capsys.readouterr().out
    assert "model attestation: 1 labels for cited documents missing from the document store (False without a call) left out" in output
    assert "eligibility drift: on 1 topics the banks agree in content but not in references" in output and "nugget_match left out" not in output
    with open(tmp_path / "agree.agreement.tsv", encoding="utf-8") as tsv:
        pairing = {(row["component"], row["column"]): int(row["value"]) for row in csv.DictReader(tsv, delimiter="\t") if row["table"] == "pairing"}
    columns = ["human_in_scope", "model_in_scope", "paired", "human_only", "model_only"]
    assert {component: [pairing[component, column] for column in columns] for component, _ in pairing} == {
        "attestation": [2, 2, 2, 0, 0],
        "citation_need": [2, 2, 2, 0, 0],
        "doc_relevance": [0, 3, 0, 0, 3],
        "first_instance": [0, 2, 0, 0, 2],
        "nugget_match": [12, 5, 2, 10, 3],  # the human labels the uncited sentences 1 and 3 too; reference_filter judges no uncited sentence
    }
    assert "human other_irrelevant_information: model YES 1, model NO 0" in output and "human no_citation_needed: model YES 1, model NO 0" in output


def test_bootstrap_kappa_difference_shares_each_topic_draw_between_the_two_judges():
    perfect, half = [5, 0, 0, 5], [3, 2, 2, 3]
    # topic A: the first judge reaches kappa 1, the second 0.2; topic B the other way round; pooled over A and B both reach 0.6
    cells = np.array([[perfect, half], [half, perfect]], dtype=float)
    assert cohen_kappa(*cells.sum(1).T).tolist() == pytest.approx([0.6, 0.6])
    difference = bootstrap_kappa_difference(cells, 2000, seed=1)
    # draws AA, BB and AB give +0.8, -0.8 and 0; a draw not shared by the two judges would give other values, e.g. AA against AB: 1 - 0.6
    assert set(np.round(difference, 9)) == {-0.8, 0.0, 0.8}
    draws = np.random.default_rng(1).integers(0, 2, size=(2000, 2))
    assert np.mean(difference > 0) == np.mean((draws == 0).all(1)) and 0.2 < np.mean(difference > 0) < 0.3


def test_agreement_reads_several_label_files_keeps_to_the_runs_and_topics_and_compares_with_a_baseline(dump_path, tmp_path, capsys):
    (tmp_path / "run").write_text(json.dumps({"metadata": {"run_id": "r", "topic_id": "T1", "team_id": "t"},
                                              "responses": [{"text": s.text, "citations": list(s.citations)} for s in REPORT.sentences]}) + "\n", encoding="utf-8")
    human_labels_main([str(dump_path), "--runs", str(tmp_path / "run"), "--out", str(tmp_path / "human")])
    agrees_with_human = [dataclasses.replace(human, raw="YES" if human.value else "NO", evaluator="perfect") for human in Label.load_jsonl(tmp_path / "human.labels.jsonl")]
    other_run = [dataclasses.replace(label, run_id="other", value=not label.value) for label in agrees_with_human]
    # human labels on a run outside --runs must not be paired either
    humans = Label.load_jsonl(tmp_path / "human.labels.jsonl")
    Label.save_jsonl(humans + [dataclasses.replace(human, run_id="other") for human in humans], tmp_path / "human-two-runs.labels.jsonl")
    Label.save_jsonl([label for label in agrees_with_human if label.component == "attestation"], tmp_path / "attestation.labels.jsonl")
    Label.save_jsonl([label for label in agrees_with_human if label.component != "attestation"] + other_run, tmp_path / "rest.labels.jsonl")
    documents = DocumentStore(tmp_path / "documents.sqlite")
    documents.put({"d1": ("", "One."), "d2": ("", "Two."), "d3": ("", "Three.")})
    banks = NuggetBank.load_export_dir(tmp_path / "human.banks")
    Label.save_jsonl(judge([REPORT], banks, StubBackend(False), "reference_filter", documents=documents), tmp_path / "baseline.labels.jsonl")
    common = ["--human", str(tmp_path / "human-two-runs.labels.jsonl"), "--human-banks", str(tmp_path / "human.banks"), "--banks", str(tmp_path / "human.banks"),
              "--labels", str(tmp_path / "attestation.labels.jsonl"), str(tmp_path / "rest.labels.jsonl"), "--runs", str(tmp_path / "run")]
    with pytest.raises(SystemExit):
        agreement_main([*common, "--topics", "T7"])
    assert "--topics T7: no reports on these topics" in capsys.readouterr().err
    flipped = dataclasses.replace(agrees_with_human[0], value=not agrees_with_human[0].value)
    Label.save_jsonl([flipped], tmp_path / "conflicting.labels.jsonl")
    with pytest.raises(ValueError, match=re.escape("model labels: 1 (evaluator, label key) pairs are both YES and NO")):
        agreement_main([*common[:6], "--labels", str(tmp_path / "attestation.labels.jsonl"), str(tmp_path / "rest.labels.jsonl"),
                        str(tmp_path / "conflicting.labels.jsonl"), "--runs", str(tmp_path / "run")])
    Label.save_jsonl([dataclasses.replace(flipped, evaluator="stub-no", value=True)], tmp_path / "conflicting-baseline.labels.jsonl")
    with pytest.raises(ValueError, match=re.escape("baseline labels: 1 (evaluator, label key) pairs are both YES and NO")):
        agreement_main([*common, "--baseline-labels", str(tmp_path / "baseline.labels.jsonl"), str(tmp_path / "conflicting-baseline.labels.jsonl")])

    agreement_main([*common, "--baseline-labels", str(tmp_path / "baseline.labels.jsonl"), "--out", str(tmp_path / "agree")])
    with open(tmp_path / "agree.agreement.tsv", encoding="utf-8") as tsv:
        table = {(row["component"], row["table"], row["column"]): row["value"] for row in csv.DictReader(tsv, delimiter="\t")}
    for component in ("attestation", "citation_need", "nugget_match"):
        assert table[component, "pairing", "model_in_scope"] == table[component, "pairing", "human_in_scope"] == table[component, "pairing", "paired"], component
        assert int(table[component, "pairing", "human_in_scope"]) == sum(human.component == component for human in humans), component
    # one topic: every resample draws T1, so the interval collapses on the point difference
    for component in ("attestation", "citation_need"):
        comparison = {name: float(table[component, "baseline comparison", name]) for name in
                      ("n", "kappa_model", "kappa_baseline", "difference", "ci_low", "ci_high", "share_above_0")}
        assert comparison == {"n": 2.0, "kappa_model": 1.0, "kappa_baseline": 0.0, "difference": 1.0, "ci_low": 1.0, "ci_high": 1.0, "share_above_0": 1.0}

