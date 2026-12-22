import dataclasses
import hashlib
import json
import gzip
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autoargue.components import nugget_match
from autoargue.evaluation.legacy_score import check_label_completeness, choose_evaluators
from autoargue.judging.backend import StubBackend
from autoargue.judging.cache import LabelCache
from autoargue.judging.classifier import ClassifierBackend, ClassifierManifest, TopicAdapter, file_hashes
from autoargue.judging.judge import judge
from autoargue.records.bank import Answer, Nugget, NuggetBank
from autoargue.records.documents import DocumentStore
from autoargue.records.label import Label
from autoargue.records.report import Report, Request, Sentence
from autoargue.tuning.threshold import max_f1_threshold
from autoargue.tuning.training_rows import DOCUMENT, QUERY, TrainingRow, phase4_done_topics

BANKS = {"T1": NuggetBank("T1", (
    Nugget("n0", "q0?", "OR", None, (Answer("n0a0", "alpha", ("d1",)), Answer("n0a1", "beta", ("d2",)))),
    Nugget("n1", "q1?", "AND", None, (Answer("n1a0", "gamma", ("d3",)),)),
))}
SENTENCES = (Sentence("It is alpha.", ("d1",)), Sentence("Nothing here.", ("d2",)), Sentence("Uncited.", ()))
REPORT = Report("r", "T1", SENTENCES)


class FakeModel:
    # P = 0.9 when the query's answer occurs in the sentence, else 0.1; records which adapter answered each call
    def __init__(self):
        self.calls = []
        self.adapter = None
        self.adapters_loaded = []

    def use_adapter(self, name, path):
        if name not in self.adapters_loaded:
            self.adapters_loaded.append(name)
        self.adapter = name

    def probabilities(self, pairs, dtype):
        self.calls += [(self.adapter, query, document) for query, document in pairs]
        return np.array([0.9 if query.split(") ")[-1] in document else 0.1 for query, document in pairs], dtype=np.float32)


def write_bundle(directory: Path, **changes) -> Path:
    (directory / "best").mkdir(parents=True, exist_ok=True)
    (directory / "best" / "model.safetensors").write_bytes(b"weights")
    manifest = ClassifierManifest(
        name="toy", component="nugget_match", family="monot5", query=QUERY, document=DOCUMENT, max_length=512, threshold=0.5, dtype="bfloat16",
        weights="best", weights_sha256=file_hashes(directory / "best"), trained_on=(("trained-run", "T1"),),
    )
    dataclasses.replace(manifest, **changes).save(directory)
    return directory


def write_topic_bundle(directory: Path, thresholds: dict[str, float]) -> Path:
    write_bundle(directory)
    topics = {}
    for topic, threshold in thresholds.items():
        (directory / "final" / topic).mkdir(parents=True)
        (directory / "final" / topic / "adapter_model.safetensors").write_bytes(f"adapter {topic}".encode())
        topics[topic] = TopicAdapter(f"final/{topic}", file_hashes(directory / "final" / topic), threshold)
    dataclasses.replace(ClassifierManifest.load(directory), threshold=None, topics=topics).save(directory)
    return directory


def test_labels_carry_the_model_probability_and_the_bundle_threshold_decides(tmp_path):
    model = FakeModel()
    backend = ClassifierBackend(write_bundle(tmp_path / "bundle"), load_model=lambda path: model)
    assert backend.evaluator("nugget_match") == "classifier:toy dtype=bfloat16 max_length=512 threshold=0.5"
    cache = LabelCache(tmp_path / "cache.sqlite")
    labels = judge([REPORT], BANKS, backend, "all_answers", cache, components=("nugget_match",))
    assert {(label.sentence_index, label.answer_id): (label.value, label.probability, label.raw) for label in labels} == {
        (0, "n0a0"): (True, pytest.approx(0.9), "p=0.900000"), (0, "n0a1"): (False, pytest.approx(0.1), "p=0.100000"), (0, "n1a0"): (False, pytest.approx(0.1), "p=0.100000"),
        (1, "n0a0"): (False, pytest.approx(0.1), "p=0.100000"), (1, "n0a1"): (False, pytest.approx(0.1), "p=0.100000"), (1, "n1a0"): (False, pytest.approx(0.1), "p=0.100000"),
        (2, "n0a0"): (False, pytest.approx(0.1), "p=0.100000"), (2, "n0a1"): (False, pytest.approx(0.1), "p=0.100000"), (2, "n1a0"): (False, pytest.approx(0.1), "p=0.100000"),
    }
    assert model.calls[0] == (None, "q0? (Reference answers) alpha", "It is alpha.")
    # the report request is not model input, so it does not change the cache key: no new call
    requests = {"T1": Request("T1", "title", "background", "problem")}
    judge([REPORT], BANKS, backend, "all_answers", cache, components=("nugget_match",), requests=requests)
    assert len(model.calls) == 9


def test_each_topic_is_judged_by_its_own_adapter_and_threshold_and_a_topic_without_one_fails_before_any_call(tmp_path):
    model = FakeModel()
    banks = BANKS | {"T2": dataclasses.replace(BANKS["T1"], topic_id="T2")}
    backend = ClassifierBackend(write_topic_bundle(tmp_path / "bundle", {"T1": 0.95, "T2": 0.5}), load_model=lambda path: model)
    assert backend.evaluator("nugget_match") == "classifier:toy dtype=bfloat16 max_length=512"
    labels = judge([REPORT, Report("r", "T2", SENTENCES)], banks, backend, "all_answers", LabelCache(tmp_path / "cache.sqlite"), components=("nugget_match",))
    matched = {(label.topic_id, label.sentence_index, label.answer_id): (label.value, round(label.probability, 2)) for label in labels if label.probability > 0.5}
    assert matched == {("T1", 0, "n0a0"): (False, 0.9), ("T2", 0, "n0a0"): (True, 0.9)}  # 0.9 is below T1's threshold, above T2's
    assert {adapter for adapter, _, _ in model.calls} == {"T1", "T2"} and model.adapters_loaded == ["T1", "T2"]
    # the same item in two topics is two cache rows, one per adapter
    assert backend.content("nugget_match", nugget_match.Item("s", "q", "a", topic_id="T1")) != backend.content("nugget_match", nugget_match.Item("s", "q", "a", topic_id="T2"))
    calls = len(model.calls)
    with pytest.raises(KeyError, match="no adapter for topic T3"):
        judge([Report("r", "T3", SENTENCES)], banks | {"T3": dataclasses.replace(BANKS["T1"], topic_id="T3")}, backend, "all_answers", components=("nugget_match",))
    assert len(model.calls) == calls


def test_a_classifier_judges_annotated_runs_like_any_other(tmp_path):
    # fitting the topic's annotators is the purpose, so runs the model was trained on are judged too
    backend = ClassifierBackend(write_bundle(tmp_path / "bundle"), load_model=lambda path: FakeModel())
    assert len(judge([Report("trained-run", "T1", SENTENCES)], BANKS, backend, "all_answers", components=("nugget_match",))) == 9


def test_a_classifier_judges_only_its_component(tmp_path):
    backend = ClassifierBackend(write_bundle(tmp_path / "bundle"), load_model=lambda path: FakeModel())
    with pytest.raises(ValueError, match="judges nugget_match, not attestation"):
        backend.evaluator("attestation")


def test_a_changed_bundle_under_the_same_name_is_refused_by_the_cache(tmp_path):
    cache = LabelCache(tmp_path / "cache.sqlite")
    judge([REPORT], BANKS, ClassifierBackend(write_bundle(tmp_path / "old"), load_model=lambda path: FakeModel()), "all_answers", cache, components=("nugget_match",))
    retrained = ClassifierBackend(write_bundle(tmp_path / "new", threshold=0.5, weights_sha256={"model.safetensors": "0" * 64}), load_model=lambda path: FakeModel())
    with pytest.raises(ValueError, match="changed since this cache was written"):
        judge([REPORT], BANKS, retrained, "all_answers", cache, components=("nugget_match",))


def test_weights_and_adapters_that_differ_from_the_manifest_are_refused_before_loading(tmp_path):
    loaded = []
    directory = write_topic_bundle(tmp_path / "bundle", {"T1": 0.5})
    (directory / "final" / "T1" / "adapter_model.safetensors").write_bytes(b"other adapter")
    with pytest.raises(ValueError, match=r"files in .*final/T1 differ from classifier.json: \['adapter_model.safetensors'\]"):
        ClassifierBackend(directory, load_model=lambda path: loaded.append(path) or FakeModel()).judge("nugget_match", [nugget_match.Item("s", "q", "a", topic_id="T1")])
    (directory / "best" / "model.safetensors").write_bytes(b"other weights")
    with pytest.raises(ValueError, match=r"differ from classifier.json: \['model.safetensors'\]"):
        ClassifierBackend(directory, load_model=lambda path: loaded.append(path) or FakeModel()).judge("nugget_match", [nugget_match.Item("s", "q", "a", topic_id="T1")])
    assert len(loaded) == 1  # the shared model loaded once, before its adapter failed the check; never after its own weights changed


def test_manifest_round_trips_with_the_same_hash_and_one_threshold_rule(tmp_path):
    directory = write_bundle(tmp_path / "bundle")
    manifest = ClassifierManifest.load(directory)
    manifest.save(tmp_path)
    assert ClassifierManifest.load(tmp_path) == manifest and ClassifierManifest.load(tmp_path).sha256 == manifest.sha256
    assert manifest.trained_on == (("trained-run", "T1"),)
    # a bundle without per-topic adapters hashes as before they existed, so caches written then stay valid
    before = {name: value for name, value in dataclasses.asdict(manifest).items() if name != "topics"}
    assert manifest.sha256 == hashlib.sha256(json.dumps(before, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    topic_manifest = ClassifierManifest.load(write_topic_bundle(tmp_path / "topics", {"T1": 0.5}))
    assert topic_manifest.sha256 != manifest.sha256
    with pytest.raises(ValueError, match="one threshold for the model, or per-topic adapters"):
        dataclasses.replace(topic_manifest, threshold=0.5)
    with pytest.raises(ValueError, match="one threshold for the model, or per-topic adapters"):
        dataclasses.replace(manifest, threshold=None)


def test_a_bundle_directory_is_claimed_once_per_set_of_arguments(tmp_path):
    ClassifierManifest.claim(tmp_path / "run", {"seed": 1, "out": tmp_path})
    ClassifierManifest.claim(tmp_path / "run", {"seed": 1, "out": tmp_path})
    with pytest.raises(RuntimeError, match="other arguments"):
        ClassifierManifest.claim(tmp_path / "run", {"seed": 2, "out": tmp_path})
    with pytest.raises(FileExistsError, match="already holds a trained classifier"):
        ClassifierManifest.claim(write_bundle(tmp_path / "bundle"), {"seed": 1})


def test_training_rows_are_typed_by_kind_and_sampled_per_positive():
    def match(index, answer_id, value, topic_id="T1"):
        return Label(component="nugget_match", run_id="r", topic_id=topic_id, sentence_index=index, answer_id=answer_id, value=value, evaluator="human")

    labels = [match(0, "n0a0", True), match(0, "n0a1", False), match(0, "n1a0", False), match(1, "n0a0", False), match(1, "n0a1", False), match(1, "n1a0", False),
              match(0, "n0a0", True, "T9"), Label(component="citation_need", run_id="r", topic_id="T1", sentence_index=2, value=True, evaluator="human")]
    rows = TrainingRow.from_labels(labels, BANKS, {("r", "T1"): REPORT}, {"T1"})
    assert [(row.item.sentence, row.item.answer, row.kind) for row in rows] == [
        ("It is alpha.", "alpha", "positive"), ("It is alpha.", "beta", "sibling negative"), ("It is alpha.", "gamma", "other negative"),
        ("Nothing here.", "alpha", "other negative"), ("Nothing here.", "beta", "reference-filter negative"), ("Nothing here.", "gamma", "other negative"),
    ]
    # a row carries the two sentences before its own, for a classifier whose input format names them
    assert [(row.item.previous_1, row.item.previous_2) for row in rows[2:5]] == [("", ""), ("It is alpha.", ""), ("It is alpha.", "")]
    assert [(item.previous_1, item.previous_2) for _, item in nugget_match.units(Report("r", "T1", SENTENCES + (Sentence("Third.", ("d1",)),)), BANKS["T1"], "all_answers", None)][-1] == ("Uncited.", "Nothing here.")
    sampled = TrainingRow.sample(rows, 2.0, random.Random(0))
    assert [row.kind for row in sampled].count("other negative") == 2 and len(sampled) == 5


def test_the_released_training_set_holds_every_row_with_its_ids_and_fold_and_is_byte_reproducible(tmp_path):
    labels = [Label(component="nugget_match", run_id="r", topic_id="T1", sentence_index=index, answer_id=answer_id, value=value, evaluator="human")
              for index, answer_id, value in ((0, "n0a0", True), (0, "n0a1", False), (1, "n1a0", False))]
    rows = TrainingRow.from_labels(labels, BANKS, {("r", "T1"): REPORT}, {"T1"})
    TrainingRow.save_jsonl_gz(rows, tmp_path / "a.jsonl.gz", {"r": "f1"})
    TrainingRow.save_jsonl_gz(rows, tmp_path / "b.jsonl.gz", {"r": "f1"})
    assert (tmp_path / "a.jsonl.gz").read_bytes() == (tmp_path / "b.jsonl.gz").read_bytes()
    with gzip.open(tmp_path / "a.jsonl.gz", "rt", encoding="utf-8") as lines:
        released = [json.loads(line) for line in lines]
    assert released[0] == {"topic_id": "T1", "run_id": "r", "sentence_index": 0, "answer_id": "n0a0", "question": rows[0].item.question, "answer": "alpha",
                           "sentence": "It is alpha.", "previous_1": "", "previous_2": "", "label": True, "kind": "positive", "resolution": None, "fold": "f1"}
    assert [(row["sentence_index"], row["answer_id"], row["kind"]) for row in released] == [(0, "n0a0", "positive"), (0, "n0a1", "sibling negative"), (1, "n1a0", "other negative")]
    with pytest.raises(KeyError):
        TrainingRow.save_jsonl_gz(rows, tmp_path / "c.jsonl.gz", {})


def test_phase4_done_topics_need_an_approved_bank_and_every_phase4_assignment_done(tmp_path):
    rows = [("T1", "True", "2", "2"), ("T2", "True", "1", "2"), ("T3", "False", "1", "1"), ("T4", "True", "0", "0")]
    (tmp_path / "c.tsv").write_text("topic_id\tp2_approved\tp4_done\tp4_assignments\n" + "".join("\t".join(row) + "\n" for row in rows))
    assert phase4_done_topics(tmp_path / "c.tsv") == ["T1"]


def test_max_f1_threshold_cuts_only_between_distinct_probabilities():
    assert max_f1_threshold(np.array([1, 1, 0, 1, 0]), np.array([0.9, 0.8, 0.7, 0.6, 0.1])) == pytest.approx(0.6)
    assert max_f1_threshold(np.array([1, 0, 1]), np.array([0.9, 0.5, 0.5])) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="only NO labels"):
        max_f1_threshold(np.array([0, 0]), np.array([0.9, 0.5]))


def test_completeness_counts_only_the_chosen_evaluator(tmp_path):
    # a labels file with one evaluator's nugget labels on every run and the classifier's on one: choosing the classifier must not score the other run as unmatched
    store = DocumentStore(tmp_path / "documents.sqlite")
    store.put({"d1": ("", "Document one."), "d2": ("", "Document two.")})
    reports = [REPORT, Report("s", "T1", SENTENCES)]
    labels = judge(reports, BANKS, StubBackend(True), "reference_filter", documents=store)
    labels += [dataclasses.replace(label, evaluator="classifier") for label in labels if label.component == "nugget_match" and label.run_id == "r"]
    evaluators = choose_evaluators(reports, labels, {"nugget_match": "classifier"})
    with pytest.raises(ValueError, match=r"no \['nugget_match'\] labels for run s topic T1"):
        check_label_completeness(reports, labels, BANKS, evaluators)
    check_label_completeness(reports[:1], labels, BANKS, evaluators)


def test_a_bundle_that_is_not_a_local_directory_is_downloaded_from_hugging_face(tmp_path, monkeypatch):
    write_bundle(tmp_path / "snapshot" / "all-topics", name="remote")
    downloads = []
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=lambda repository: downloads.append(repository) or str(tmp_path / "snapshot")))
    monkeypatch.chdir(tmp_path)
    backend = ClassifierBackend(Path("org/name/all-topics"), load_model=lambda path: FakeModel())
    assert (downloads, backend.directory, backend.manifest.name) == (["org/name"], tmp_path / "snapshot" / "all-topics", "remote")
    assert ClassifierBackend(tmp_path / "snapshot" / "all-topics", load_model=lambda path: FakeModel()).manifest.name == "remote" and downloads == ["org/name"]
    for missing in (Path("no-such-bundle"), tmp_path / "no" / "such" / "bundle"):
        with pytest.raises(FileNotFoundError, match="neither a bundle directory nor a Hugging Face repository"):
            ClassifierBackend(missing, load_model=lambda path: FakeModel())


@pytest.mark.skipif(not os.environ.get("AUTOARGUE_CLASSIFIER_DIR"), reason="set AUTOARGUE_CLASSIFIER_DIR to a bundle directory (needs torch and a GPU)")
def test_a_real_bundle_loads_and_answers():
    backend = ClassifierBackend(Path(os.environ["AUTOARGUE_CLASSIFIER_DIR"]))
    judgments = backend.judge("nugget_match", [item for _, item in nugget_match.units(REPORT, BANKS["T1"], "all_answers", None)])
    assert len(judgments) == 6 and all(0.0 <= judgment.probability <= 1.0 and judgment.raw.startswith("p=") for judgment in judgments)
