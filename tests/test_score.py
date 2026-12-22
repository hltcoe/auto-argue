import filecmp
import json
import os
from pathlib import Path

import pytest

from autoargue.evaluation.score import main, nugget_units, score_report
from autoargue.records.bank import Answer, Nugget, NuggetBank
from autoargue.records.label import Label

HUMAN_RELEASE_DIR = os.environ.get("AUTOARGUE_HUMAN_RELEASE_DIR")
BANK_DIR_1205 = os.environ.get("AUTOARGUE_BANK_DIR_1205")


def bank(topic_id, *nuggets):
    return NuggetBank(topic_id, tuple(
        Nugget(f"n{i}", f"q{i}?", aggregator, None, tuple(Answer(f"n{i}a{j}", text, references) for j, (text, references) in enumerate(answers)))
        for i, (aggregator, answers) in enumerate(nuggets)
    ))


def test_the_readme_examples():
    # score_repgen.py's check_rules()
    units = nugget_units(bank("T", ("OR", [("a", ()), ("b", ())]), ("AND", [("c", ()), ("d", ())])))
    assert units == {"n0": {"n0a0", "n0a1"}, "n1a0": {"n1a0"}, "n1a1": {"n1a1"}}
    sentence = lambda i, docs, answers: {"sentence_index": i, "citations": docs, "answers": answers}
    report = [
        sentence(0, ["a", "b", "c", "d", "e"], ["n0a0", "n0a1", "n1a0"]),  # 2 of 5 docs support it: 0.4; two OR answers are one credit
        sentence(1, ["a"], ["n1a0"]),  # fully supported: 1.0
        sentence(2, [], []),  # uncited: 0
    ]
    scores = score_report(report, {0: {"a", "b"}, 1: {"a"}, 2: set()}, units)
    assert scores["sentence_support"] == pytest.approx((0.4 + 1.0 + 0.0) / 3)
    assert scores["nugget_mentioned"] == pytest.approx(2 / 3)  # n0 and n1a0 mentioned, n1a1 not
    assert scores["nugget_coverage"] == pytest.approx((0.4 + 0.7 + 0) / 3)  # n0: 0.4; n1a0: mean(0.4, 1.0); n1a1: 0


# r/T1: s0 cites d1 (YES) and d2 (NO), support 0.5, and states n0a0 and n1a0; the uncited s1 also states n1a0; s2 cites d1 (YES) and states nothing.
# Units n0, n1a0, n1a1: n0 scores 0.5, n1a0 mean(0.5, 0) = 0.25 (the uncited mention adds a 0), n1a1 0. T2 has no report, so it scores 0.
BANKS = {"T1": bank("T1", ("OR", [("a", ("d1",)), ("b", ("d2",))]), ("AND", [("c", ("d1",)), ("e", ())])), "T2": bank("T2", ("OR", [("x", ("d1",))]))}
SENTENCES = [("S0", ["d1", "d2"]), ("S1", []), ("S2", ["d1"])]
STATED = {(0, "n0a0"), (0, "n1a0"), (1, "n1a0")}


def labels(without=()):
    position = lambda index: {"run_id": "r", "topic_id": "T1", "sentence_index": index}
    return [
        *[Label(component="attestation", **position(index), doc_id=doc_id, value=value, evaluator="judge-a") for index, doc_id, value in [(0, "d1", True), (0, "d2", False), (2, "d1", True)]],
        *[Label(component="nugget_match", **position(index), answer_id=answer_id, value=(index, answer_id) in STATED, evaluator="judge-b")
          for index in range(3) for answer_id in ("n0a0", "n0a1", "n1a0", "n1a1") if (index, answer_id) not in without],
        Label(component="citation_need", **position(1), value=True, evaluator="judge-c"),  # not read by these rules
    ]


@pytest.fixture
def inputs(tmp_path):
    (tmp_path / "banks").mkdir()
    for topic_id, topic_bank in BANKS.items():
        topic_bank.save_export(tmp_path / "banks" / f"{topic_id}.json")
    (tmp_path / "topics.txt").write_text("T1\nT2\n")
    responses = [{"text": text, "citations": citations} for text, citations in SENTENCES]
    (tmp_path / "run").write_text(json.dumps({"metadata": {"run_id": "r", "topic_id": "T1"}, "responses": responses}) + "\n")
    return ["--banks", str(tmp_path / "banks"), "--topics", str(tmp_path / "topics.txt")]


def test_labels_become_the_two_files_and_score_like_them(tmp_path, inputs):
    Label.save_jsonl(labels(), tmp_path / "labels.jsonl")
    main(["--labels", str(tmp_path / "labels.jsonl"), "--runs", str(tmp_path / "run"), *inputs, "--out", str(tmp_path / "from-labels")])
    written = lambda name: [json.loads(line) for line in open(tmp_path / "from-labels" / f"r.{name}.jsonl")]
    assert [(row["sentence_index"], row["doc_id"], row["support_level"]) for row in written("citation_support")] == [
        (0, "d1", "fully_supported"), (0, "d2", "not_supported"), (2, "d1", "fully_supported")]
    assert [(row["sentence"], row["citations"], row["answers"]) for row in written("sentence_nuggets")] == [
        ("S0", ["d1", "d2"], ["n0a0", "n1a0"]), ("S1", [], ["n1a0"]), ("S2", ["d1"], [])]
    scores = {(row[1], row[2]): row[3] for row in (line.rstrip("\n").split("\t") for line in open(tmp_path / "from-labels" / "r.scores.tsv"))}
    assert [metric for (topic_id, metric) in scores if topic_id == "T1"] == ["nugget_coverage", "nugget_mentioned", "sentence_support", "sentences", "citations", "nugget_units"]
    assert [scores["T1", metric] for metric in ("nugget_coverage", "nugget_mentioned", "sentence_support", "citations")] == ["0.250000", "0.666667", "0.500000", "3"]
    assert (scores["all", "nugget_coverage"], scores["all", "nugget_units"], scores["T2", "nugget_mentioned"]) == ("0.125000", "4", "0.000000")

    main(["--citation-support", str(tmp_path / "from-labels" / "r.citation_support.jsonl"),
          "--sentence-nuggets", str(tmp_path / "from-labels" / "r.sentence_nuggets.jsonl"), *inputs, "--out", str(tmp_path / "from-files")])
    for name in ("scores.tsv", "citation_support.jsonl", "sentence_nuggets.jsonl"):
        assert filecmp.cmp(tmp_path / "from-labels" / f"r.{name}", tmp_path / "from-files" / f"r.{name}", shallow=False)


def test_a_sentence_not_judged_against_every_answer_fails(tmp_path, inputs):
    Label.save_jsonl(labels(without={(1, "n0a1"), (1, "n1a1")}), tmp_path / "labels.jsonl")
    with pytest.raises(ValueError, match=r"run r topic T1 sentence 1: no nugget_match label for answers \['n0a1', 'n1a1'\]; .* --eligibility all_answers"):
        main(["--labels", str(tmp_path / "labels.jsonl"), "--runs", str(tmp_path / "run"), *inputs, "--out", str(tmp_path / "out")])


@pytest.mark.skipif(not (HUMAN_RELEASE_DIR and BANK_DIR_1205), reason="set AUTOARGUE_HUMAN_RELEASE_DIR (score-release-repgen-human) and AUTOARGUE_BANK_DIR_1205 (nuggets_1205)")
def test_the_human_release_rescores_to_the_same_files(tmp_path):
    release = Path(HUMAN_RELEASE_DIR)
    runs = sorted(path.name.removesuffix(".scores.tsv") for path in release.glob("*.scores.tsv"))
    for run in runs:
        main(["--citation-support", str(release / f"{run}.citation_support.jsonl"), "--sentence-nuggets", str(release / f"{run}.sentence_nuggets.jsonl"),
              "--banks", BANK_DIR_1205, "--topics", str(release / "topics.txt"), "--out", str(tmp_path / run)])
    unequal = [f"{run}.{name}" for run in runs for name in ("citation_support.jsonl", "sentence_nuggets.jsonl")
               if not filecmp.cmp(release / f"{run}.{name}", tmp_path / run / f"{run}.{name}", shallow=False)]
    unequal += [f"{run}.scores.tsv" for run in runs
                if not set(open(tmp_path / run / f"{run}.scores.tsv")) <= set(open(release / f"{run}.scores.tsv"))]
    print(f"{len(runs)} runs rescored, files differing from the release: {unequal}")
    assert len(runs) == 29 and unequal == []
