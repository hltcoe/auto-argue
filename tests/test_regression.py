import csv
import json
import os
from collections import Counter, defaultdict, deque
from pathlib import Path

import pytest

from autoargue.components import attestation, citation_need, first_instance, nugget_match
from autoargue.evaluation.legacy_score import PRESETS, main, score
from autoargue.formats.argue_eval import read_judgments, write_judgments
from autoargue.judging.backend import Backend, Judgment
from autoargue.judging.judge import judge
from autoargue.records.bank import NuggetBank
from autoargue.records.documents import DocumentStore

RELEASE_DIR = os.environ.get("AUTOARGUE_RELEASE_DIR")
BANK_DIR = os.environ.get("AUTOARGUE_BANK_DIR")
pytestmark = pytest.mark.skipif(not (RELEASE_DIR and BANK_DIR), reason="set AUTOARGUE_RELEASE_DIR and AUTOARGUE_BANK_DIR")


def read_scores_tsv(path):
    with open(path) as tsv:
        return {(row["run_id"], row["request_id"], row["metric"]): float(row["value"]) for row in csv.DictReader(tsv, delimiter="\t")}


@pytest.fixture(scope="module")
def release():
    banks = NuggetBank.load_export_dir(BANK_DIR)
    reports, labels, released_scores = [], [], {}
    for path in sorted(Path(RELEASE_DIR).glob("*.judgments.jsonl")):
        file_reports, file_labels = read_judgments(path, banks)
        reports += file_reports
        labels += file_labels
    for path in sorted(Path(RELEASE_DIR).glob("*.scores.tsv")):
        released_scores |= read_scores_tsv(path)
    return reports, labels, banks, released_scores


def positions(labels, component):
    return {(label.run_id, label.topic_id, label.sentence_index, label.doc_id or label.answer_id): label.value for label in labels if label.component == component}


class ReplayBackend(Backend):
    def evaluator(self, component):
        return "from_env"

    def __init__(self, reports, labels, banks, document_texts):
        released = {(label.component, label.run_id, label.topic_id, label.sentence_index, label.doc_id or label.answer_id): label.value for label in labels}
        self.answers = defaultdict(deque)
        for report in reports:
            for index, sentence in enumerate(report.sentences):
                position = (report.run_id, report.topic_id, index)
                for doc_id in sentence.citations:
                    self.answers["attestation", attestation.Item(sentence.text, document_texts[doc_id])].append(released["attestation", *position, doc_id])
                if not sentence.citations:
                    needs_citation = released["citation_need", *position, None]
                    self.answers["citation_need", citation_need.Item(sentence.text)].append(needs_citation)
                    if needs_citation and index > 0:
                        item = first_instance.Item(sentence.text, tuple(previous.text for previous in report.sentences[:index]))
                        self.answers["first_instance", item].append(released["first_instance", *position, None])
                for nugget in banks[report.topic_id].nuggets:
                    for answer in nugget.answers:
                        if set(answer.references) & set(sentence.citations):
                            item = nugget_match.Item(sentence.text, nugget.question, answer.text, topic_id=report.topic_id, **nugget_match.previous_sentences(report, index))
                            self.answers["nugget_match", item].append(("nugget_match", *position, answer.answer_id) in released)

    def judge(self, component, items):
        return [Judgment(self.answers[component, item].popleft(), None, "replayed") for item in items]


def test_argue_eval_2026_preset_reproduces_released_scores(tmp_path):
    judgments = sorted(Path(RELEASE_DIR).glob("*.judgments.jsonl"))
    main([*map(str, judgments), "--banks", BANK_DIR, "--out", str(tmp_path / "rescore"), "--preset", "argue-eval-2026"])

    released = {}
    for path in sorted(Path(RELEASE_DIR).glob("*.scores.tsv")):
        released |= read_scores_tsv(path)
    ours = read_scores_tsv(tmp_path / "rescore.scores.tsv")
    compared = released.keys() & ours.keys()
    equal = sum(released[cell] == ours[cell] for cell in compared)
    max_diff = max(abs(released[cell] - ours[cell]) for cell in compared)
    missing = released.keys() - ours.keys()
    extra = ours.keys() - released.keys()
    extra_by_metric = Counter(metric for _, _, metric in extra)
    print(f"runs {len(judgments)}, cells compared {len(compared)}, exactly equal {equal}, max |diff| {max_diff}")
    print(f"cells missing on our side {len(missing)}, extra cells {dict(extra_by_metric)}")

    assert judgments and released
    assert not missing
    assert equal == len(released)
    assert set(extra_by_metric) <= {"first_instance_sentences_missing_citation"}
    assert all(ours[cell] == 0.0 for cell in extra)


def test_replaying_released_answers_through_judge_reproduces_released_scores(release, tmp_path):
    reports, labels, banks, released_scores = release
    cited = {doc_id for report in reports for sentence in report.sentences for doc_id in sentence.citations}
    documents = DocumentStore(tmp_path / "documents.sqlite")
    documents.put({doc_id: ("", f"text of {doc_id}") for doc_id in cited})
    document_texts = {doc_id: attestation.document("", f"text of {doc_id}") for doc_id in cited}
    ours = judge(reports, banks, ReplayBackend(reports, labels, banks, document_texts), "reference_filter", documents=documents)
    scores, _ = score(reports, ours, banks, PRESETS["argue-eval-2026"])
    equal = sum(scores[run_id][topic_id][metric] == value for (run_id, topic_id, metric), value in released_scores.items())
    max_diff = max(abs(scores[run_id][topic_id][metric] - value) for (run_id, topic_id, metric), value in released_scores.items())
    print(f"replay: cells compared {len(released_scores)}, exactly equal {equal}, max |diff| {max_diff}")
    assert equal == len(released_scores)

    for component in ("doc_relevance", "attestation", "citation_need", "first_instance"):
        assert positions(ours, component) == positions(labels, component), component

    answer_text = {(topic_id, answer.answer_id): (nugget.question, answer.text) for topic_id, bank in banks.items() for nugget in bank.nuggets for answer in nugget.answers}
    eligible = set(positions(ours, "nugget_match"))
    eligible_by_text = {(run_id, topic_id, index, answer_text[topic_id, answer_id]) for run_id, topic_id, index, answer_id in eligible}
    released_matches = set(positions(labels, "nugget_match"))
    outside_by_id = released_matches - eligible
    outside_by_text = [match for match in outside_by_id if (*match[:3], answer_text[match[1], match[3]]) not in eligible_by_text]
    print(f"released matches {len(released_matches)}, outside our eligible set by answer id {len(outside_by_id)}, by answer text {len(outside_by_text)}")
    assert not outside_by_text

    write_judgments(tmp_path / "replay.judgments.jsonl", reports, ours, banks)
    for record in map(json.loads, open(tmp_path / "replay.judgments.jsonl")):
        for sentence in record["sentence_judgments"]:
            kinds = Counter(judgment["judgment_type_id"] for judgment in sentence["judgments"])
            relevant = sum(judgment["response"]["is_relevant"] for judgment in sentence["judgments"] if judgment["judgment_type_id"] == "CITED_DOCUMENT_RELEVANCE")
            assert kinds["SENTENCE_ANSWERS_QUESTION"] == relevant
            assert kinds["SENTENCE_ATTESTED"] == kinds["CITED_DOCUMENT_RELEVANCE"] == len(sentence["citations"])


def test_old_format_round_trip_keeps_reports_labels_and_scores(release, tmp_path):
    reports, labels, banks, _ = release
    write_judgments(tmp_path / "release.judgments.jsonl", reports, labels, banks)
    reports_back, labels_back = read_judgments(tmp_path / "release.judgments.jsonl", banks)
    assert reports_back == reports
    assert Counter(labels_back) == Counter(labels)
    rules = PRESETS["argue-eval-2026"]
    assert score(reports_back, labels_back, banks, rules) == score(reports, labels, banks, rules)
