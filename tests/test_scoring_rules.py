import dataclasses
import json
import re

import pytest

from autoargue.evaluation.legacy_score import PRESETS, ScoringRules, score, score_report
from autoargue.formats.argue_eval import read_judgments
from autoargue.records.bank import Answer, Nugget, NuggetBank
from autoargue.records.label import KEY_FIELDS, Label
from autoargue.records.report import Report, Sentence


def bank(topic_id, *nuggets):
    return NuggetBank(topic_id, tuple(
        Nugget(f"n{i}", question, aggregator, None, tuple(Answer(f"n{i}a{j}", text, references) for j, (text, references) in enumerate(answers)))
        for i, (question, aggregator, answers) in enumerate(nuggets)
    ))


BANKS = {
    "T1": bank(
        "T1",
        ("capital?", "OR", [("Paris", ("d1",)), ("France", ("d2",))]),
        ("colors?", "AND", [("red", ("d1",)), ("green", ("d1",)), ("blue", ("d3",))]),
        ("answer?", "OR", [("yes", ("d1",)), ("maybe", ())]),
        ("never?", "OR", [("never", ())]),
    ),
    "T2": bank("T2", ("a?", "OR", [("x", ("d1",))]), ("b?", "OR", [("y", ("d1",))])),
    "T3": bank("T3", ("c?", "AND", [("u", ("d1",)), ("v", ("d2",))])),
}

REPORTS = [
    Report("r", "T1", (
        Sentence("Paris is red and green.", ("d1", "d2")),
        Sentence("Paris, maybe.", ("d3",)),
        Sentence("Yes.", ()),
        Sentence("Hello.", ()),
        Sentence("Red, yes.", ("d4",)),
    )),
    Report("r", "T2", ()),
]


def sentence_label(component, sentence_index, value, **key):
    return Label(component=component, run_id="r", topic_id="T1", sentence_index=sentence_index, value=value, evaluator="test", **key)


LABELS = [
    Label(component="doc_relevance", topic_id="T1", doc_id="d1", value=True, evaluator="test"),
    Label(component="doc_relevance", topic_id="T1", doc_id="d2", value=False, evaluator="test"),
    Label(component="doc_relevance", topic_id="T1", doc_id="d3", value=True, evaluator="test"),
    Label(component="doc_relevance", topic_id="T1", doc_id="d4", value=False, evaluator="test"),
    sentence_label("attestation", 0, True, doc_id="d1"),
    sentence_label("attestation", 0, False, doc_id="d2"),
    sentence_label("attestation", 1, True, doc_id="d3"),
    sentence_label("attestation", 4, False, doc_id="d4"),
    sentence_label("citation_need", 2, True),
    sentence_label("first_instance", 2, True),
    sentence_label("citation_need", 3, False),
    *[
        sentence_label("nugget_match", index, True, answer_id=answer_id)
        for index, answer_id in [(0, "n0a0"), (0, "n1a0"), (0, "n1a1"), (1, "n0a0"), (1, "n2a1"), (4, "n1a0"), (4, "n2a0")]
    ],
]


def test_sentence_metrics_do_not_depend_on_rules():
    for rules in [ScoringRules(), PRESETS["argue-eval-2026"]]:
        scores, _ = score(REPORTS, LABELS, BANKS, rules)
        row = scores["r"]["T1"]
        assert (row["sentences"], row["citations"], row["relevant_citations"], row["supporting_citations"]) == (5, 4, 2, 2)
        assert row["correctly_cited_sentences"] == 1
        assert row["first_instance_sentences_missing_citation"] == 1
        assert row["sentences_with_citations_or_requiring_citations"] == 4
        assert row["sentence_support"] == 1 / 4


# sentence credits: s0 cites d1 (attested) and d2 (not): partial 0.5, all_attested 0; s1 is fully attested: 1;
# s4 cites only the unattested d4: 0 under partial and all_attested, 1 under none.
# n0 (OR) is matched by s0 and s1, so the max wins; n1 (AND) has 2 of 3 answers matched by s0, and "red" again by the later s4,
# whose lower credit must not win; n2 (OR) has "yes" matched by s4 and the reference-less "maybe" matched by s1;
# n3 (OR) has only a reference-less answer.
@pytest.mark.parametrize("rules, nuggets, correct_nuggets", [
    (ScoringRules(and_rule="per_answer", support="partial"), 5, 1.0 + 0.5 + 0.5 + 0.0 + 0.0),
    (ScoringRules(and_rule="all", support="partial"), 3, 1.0 + 0.0 + 0.0),
    (ScoringRules(and_rule="any", support="partial"), 3, 1.0 + 0.5 + 0.0),
    (ScoringRules(and_rule="per_answer", support="all_attested"), 5, 1.0 + 0.0 + 0.0 + 0.0 + 0.0),
    (ScoringRules(and_rule="per_answer", support="none"), 5, 1.0 + 1.0 + 1.0 + 0.0 + 1.0),
    (PRESETS["argue-eval-2026"], 3, 1.0 + 0.0 + 1.0),
    (ScoringRules(and_rule="any", support="none"), 3, 1.0 + 1.0 + 1.0),
    (ScoringRules(and_rule="per_answer", support="partial", drop_answers_without_references=False), 6, 1.0 + 0.5 + 0.5 + 0.0 + 1.0 + 0.0),
    (ScoringRules(and_rule="all", support="none", drop_answers_without_references=False), 4, 1.0 + 0.0 + 1.0 + 0.0),
])
def test_nugget_credit(rules, nuggets, correct_nuggets):
    scores, _ = score(REPORTS, LABELS, BANKS, rules)
    row = scores["r"]["T1"]
    assert (row["nuggets"], row["correct_nuggets"]) == (nuggets, correct_nuggets)
    assert row["nugget_coverage"] == correct_nuggets / nuggets
    assert (row["nuggets_weighted"], row["correct_nuggets_weighted"]) == (nuggets, correct_nuggets)


@pytest.mark.parametrize("support", ["partial", "all_attested", "none"])
def test_uncited_match_earns_no_credit(support):
    # "blue" (n1a2) and the reference-less "never" (n3a0) are matched only by the uncited sentence 2
    uncited_matches = [sentence_label("nugget_match", 2, True, answer_id=answer_id) for answer_id in ("n1a2", "n3a0")]
    for rules in [ScoringRules(support=support), ScoringRules(support=support, drop_answers_without_references=False)]:
        assert score(REPORTS, LABELS + uncited_matches, BANKS, rules) == score(REPORTS, LABELS, BANKS, rules)


def test_empty_report_scores_zero_against_the_bank_denominator():
    scores, _ = score(REPORTS, LABELS, BANKS, ScoringRules())
    row = scores["r"]["T2"]
    assert {metric: value for metric, value in row.items() if value} == {"nuggets": 2, "nuggets_weighted": 2.0}
    assert "first_instance_sentences_missing_citation" in row


def test_missing_topic_counts_only_with_penalize_missing_topics():
    scores, _ = score(REPORTS, LABELS, BANKS, ScoringRules())
    kept = scores["r"]
    assert set(kept) == {"T1", "T2", "all"}
    assert kept["all"]["nugget_coverage_macro"] == (0.4 + 0.0) / 2

    scores, _ = score(REPORTS, LABELS, BANKS, ScoringRules(penalize_missing_topics=True))
    penalized = scores["r"]
    assert {metric: value for metric, value in penalized["T3"].items() if value} == {"nuggets": 2, "nuggets_weighted": 2.0}
    assert penalized["all"]["nuggets"] == 5 + 2 + 2
    assert penalized["all"]["nugget_coverage_macro"] == (0.4 + 0.0 + 0.0) / 3
    assert penalized["all"]["character_count_median"] == 0


def test_importance_weights_count_per_unit():
    weighted_bank = NuggetBank("T5", (
        Nugget("n0", "who?", "OR", "vital", (Answer("n0a0", "p", ("d1",)),)),
        Nugget("n1", "which?", "AND", "okay", (Answer("n1a0", "u", ("d1",)), Answer("n1a1", "v", ("d1",)))),
    ))
    labels = [
        Label(component="doc_relevance", topic_id="T5", doc_id="d1", value=True, evaluator="test"),
        Label(component="attestation", run_id="r", topic_id="T5", sentence_index=0, doc_id="d1", value=True, evaluator="test"),
        Label(component="nugget_match", run_id="r", topic_id="T5", sentence_index=0, answer_id="n1a0", value=True, evaluator="test"),
    ]
    scores, _ = score([Report("r", "T5", (Sentence("U.", ("d1",)),))], labels, {"T5": weighted_bank}, ScoringRules())
    row = scores["r"]["T5"]
    assert (row["nuggets"], row["nuggets_weighted"], row["correct_nuggets"], row["correct_nuggets_weighted"]) == (3, 4.0, 1.0, 1.0)
    assert row["nugget_coverage_weighted"] == 0.25

    mixed_bank = NuggetBank("T5", (weighted_bank.nuggets[0], Nugget("n1", "which?", "AND", None, weighted_bank.nuggets[1].answers)))
    with pytest.raises(ValueError, match="importance"):
        score([], [], {"T5": mixed_bank}, ScoringRules())


def test_cited_document_without_attestation_label_fails():
    without_d3_attestation = [label for label in LABELS if label.doc_id != "d3" or label.component != "attestation"]
    with pytest.raises(ValueError, match=re.escape("no attestation label for run_id='r', topic_id='T1', sentence_index=1, doc_id='d3'")):
        score(REPORTS, without_d3_attestation, BANKS, ScoringRules())


@pytest.mark.parametrize("stray_label, message", [
    (sentence_label("nugget_match", 5, True, answer_id="n0a0"), "for sentence 5, but the report has 5 sentences"),
    (sentence_label("attestation", 0, True, doc_id="d3"), "for d3, which sentence 0 does not cite"),
    (sentence_label("citation_need", 0, True), "on sentence 0, which has citations"),
    (sentence_label("first_instance", 1, False), "on sentence 1, which has citations"),
    (sentence_label("nugget_match", 1, True, answer_id="n9a0"), "for answer n9a0, which is not in the bank"),
])
def test_label_that_does_not_fit_a_scored_report_fails(stray_label, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        score(REPORTS, LABELS + [stray_label], BANKS, ScoringRules())


def test_score_report_refuses_labels_of_another_report():
    other_run = Label(component="citation_need", run_id="other", topic_id="T1", sentence_index=2, value=True, evaluator="test")
    with pytest.raises(ValueError, match="belongs to run other topic T1"):
        score_report(REPORTS[0], [other_run], BANKS["T1"], ScoringRules())


def test_labels_outside_the_scored_reports_are_ignored():
    unscored = [
        Label(component="nugget_match", run_id="other", topic_id="T1", sentence_index=99, answer_id="n9a0", value=True, evaluator="test"),
        Label(component="attestation", run_id="r", topic_id="T9", sentence_index=0, doc_id="d1", value=True, evaluator="test"),
        Label(component="doc_relevance", topic_id="T1", doc_id="d9", value=True, evaluator="test"),
    ]
    assert score(REPORTS, LABELS + unscored, BANKS, ScoringRules()) == score(REPORTS, LABELS, BANKS, ScoringRules())


def test_conflicting_labels_name_both_evaluators():
    disagreeing = Label(component="attestation", run_id="r", topic_id="T1", sentence_index=0, doc_id="d1", value=False, evaluator="test")
    with pytest.raises(ValueError, match="test says True, test says False"):
        score(REPORTS, LABELS + [disagreeing], BANKS, ScoringRules())


def test_given_evaluator_wins_and_two_evaluators_without_a_choice_fail():
    flipped = [dataclasses.replace(label, value=not label.value, evaluator="other") for label in LABELS if label.component == "attestation"]
    with pytest.raises(ValueError, match=re.escape("attestation labels in the scored reports come from several evaluators ['other', 'test']")):
        score(REPORTS, LABELS + flipped, BANKS, ScoringRules())
    assert score(REPORTS, LABELS + flipped, BANKS, ScoringRules(), {"attestation": "test"}) == score(REPORTS, LABELS, BANKS, ScoringRules())
    other_scores, other_evaluators = score(REPORTS, LABELS + flipped, BANKS, ScoringRules(), {"attestation": "other"})
    assert (other_scores["r"]["T1"]["supporting_citations"], other_scores["r"]["T1"]["correctly_cited_sentences"]) == (2, 1)
    assert other_evaluators == {component: "other" if component == "attestation" else "test" for component in KEY_FIELDS}
    with pytest.raises(ValueError, match="no attestation labels from evaluator 'human'"):
        score(REPORTS, LABELS, BANKS, ScoringRules(), {"attestation": "human"})
    without_matches = [label for label in LABELS if label.component != "nugget_match"]
    with pytest.raises(ValueError, match=re.escape("evaluators were chosen for ['nugget_match'], but the scored reports have no labels")):
        score(REPORTS, without_matches, BANKS, ScoringRules(), {"nugget_match": "test"})


@pytest.mark.parametrize("fields, message", [
    (dict(component="support", run_id="r", topic_id="T1", sentence_index=0, doc_id="d1", value=True), "unknown component 'support'"),
    (dict(component="attestation", run_id="r", topic_id="T1", sentence_index=-1, doc_id="d1", value=True), "negative sentence_index"),
    (dict(component="attestation", run_id="r", topic_id="T1", sentence_index=0, value=True), "must be keyed by exactly"),
    (dict(component="attestation", run_id="r", topic_id="T1", sentence_index=0, doc_id="d1", value="NO"), "value must be a bool, got 'NO'"),
])
def test_malformed_label_fails(fields, message):
    with pytest.raises(ValueError, match=message):
        Label(**fields, evaluator="test")


def write_legacy_judgments(path, matched_answer):
    judgments = [
        judgment
        for doc_id in ("d1", "d2")
        for judgment in [
            {"judgment_type_id": "CITED_DOCUMENT_RELEVANCE", "response": {"doc_id": doc_id, "is_relevant": True}, "evaluator": "null"},
            {
                "judgment_type_id": "SENTENCE_ANSWERS_QUESTION",
                "response": {"matched_nuggets": [{"question_text": "where?", "matched_answer": [matched_answer], "importance": None}]},
                "evaluator": "from_env",
            },
            {"judgment_type_id": "SENTENCE_ATTESTED", "response": {"is_attested": True}, "evaluator": "from_env", "provenance": {"doc_id": doc_id}},
        ]
    ]
    record = {
        "report": {"metadata": {"topic_id": "T4", "run_id": "r"}, "responses": [{"text": "Egypt.", "citations": {"d2": 90.0, "d1": 80.0}}]},
        "sentence_judgments": [{"text": "Egypt.", "citations": [{"doc_id": "d1"}, {"doc_id": "d2"}], "judgments": judgments}],
        "citation_judgments": [],
    }
    path.write_text(json.dumps(record) + "\n")


DUPLICATE_TEXT_BANKS = {"T4": bank("T4", ("where?", "OR", [("Egypt", ("d1",)), ("Egypt", ("d2",)), ("Libya", ("d3",))]))}


def test_duplicate_answer_text_maps_to_every_answer_id_once(tmp_path):
    write_legacy_judgments(tmp_path / "judgments.jsonl", "Egypt")
    reports, labels = read_judgments(tmp_path / "judgments.jsonl", DUPLICATE_TEXT_BANKS)
    assert reports == [Report("r", "T4", (Sentence("Egypt.", ("d2", "d1")),))]
    assert sorted(label.answer_id for label in labels if label.component == "nugget_match") == ["n0a0", "n0a1"]
    assert sorted(label.doc_id for label in labels if label.component == "doc_relevance") == ["d1", "d2"]
    scores, _ = score(reports, labels, DUPLICATE_TEXT_BANKS, ScoringRules())
    assert scores["r"]["T4"]["nugget_coverage"] == 1.0


def test_matched_answer_missing_from_the_bank_fails(tmp_path):
    write_legacy_judgments(tmp_path / "judgments.jsonl", "Egypt.")
    with pytest.raises(ValueError, match="not in the bank"):
        read_judgments(tmp_path / "judgments.jsonl", DUPLICATE_TEXT_BANKS)
