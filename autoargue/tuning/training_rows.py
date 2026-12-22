import argparse
import csv
import gzip
import hashlib
import io
import json
import random
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from autoargue.components import nugget_match
from autoargue.records.bank import NuggetBank
from autoargue.records.label import Label
from autoargue.records.report import Report

# the monoT5 nugget_match input: the query side carries the question and one answer
QUERY = "{question} (Reference answers) {answer}"
DOCUMENT = "{sentence}"
# the sentence first, so that an over-long input loses context and not the sentence
DOCUMENT_WITH_CONTEXT = "{sentence} (Preceding sentences) {previous_2} {previous_1}"


@dataclass
class RowArguments:
    human: str = field(metadata={"help": "the --out prefix of python -m autoargue.formats.argue_dump (PREFIX.labels.jsonl, PREFIX.banks/, PREFIX.completeness.tsv)"})
    runs: list[str] = field(metadata={"help": "report-generation run files of the labelled runs"})
    topics: list[str] | None = field(default=None, metadata={"help": "default: every topic whose bank is approved and whose Phase 4 is done"})
    other_negatives_per_positive: float = field(default=4.0, metadata={"help": "random 'other negative' training rows per positive"})


@dataclass(frozen=True)
class TrainingRow:
    # one human nugget_match label. A negative is a "sibling negative" when another answer of its nugget is ticked on the sentence, else a
    # "reference-filter negative" when the sentence cites one of the answer's references, else an "other negative"
    run_id: str
    topic_id: str
    sentence_index: int
    answer_id: str
    item: nugget_match.Item
    value: bool
    kind: str
    resolution: str | None = None  # the human label's raw text: how the annotator resolved the answer's nugget (argue_dump.RESOLUTIONS)

    def pair(self, query: str, document: str) -> tuple[str, str]:
        # the classifier's input under a bundle's query and document formats
        return query.format_map(vars(self.item)), document.format_map(vars(self.item))

    @classmethod
    def from_labels(cls, labels: list[Label], banks: dict[str, NuggetBank], reports: dict[tuple[str, str], Report], topics: set[str]) -> list["TrainingRow"]:
        matches = [label for label in labels if label.component == "nugget_match" and label.topic_id in topics]
        if topics - banks.keys():
            raise ValueError(f"no approved bank for topics {sorted(topics - banks.keys())}")
        answers = {topic_id: {answer.answer_id: (nugget, answer) for nugget, answer in banks[topic_id].answers()} for topic_id in topics}
        ticked_nuggets = {(label.run_id, label.topic_id, label.sentence_index, answers[label.topic_id][label.answer_id][0].question_id) for label in matches if label.value}
        rows = []
        for label in matches:
            if (label.run_id, label.topic_id) not in reports:
                raise ValueError(f"no run file for run {label.run_id} topic {label.topic_id}, which has human labels")
            sentence = reports[label.run_id, label.topic_id].sentences[label.sentence_index]
            nugget, answer = answers[label.topic_id][label.answer_id]
            if label.value:
                kind = "positive"
            elif (label.run_id, label.topic_id, label.sentence_index, nugget.question_id) in ticked_nuggets:
                kind = "sibling negative"
            elif set(answer.references) & set(sentence.citations):
                kind = "reference-filter negative"
            else:
                kind = "other negative"
            item = nugget_match.Item(sentence.text, nugget.question, answer.text, **nugget_match.previous_sentences(reports[label.run_id, label.topic_id], label.sentence_index))
            rows.append(cls(label.run_id, label.topic_id, label.sentence_index, label.answer_id, item, label.value, kind, label.raw))
        return rows

    @classmethod
    def load(cls, arguments: RowArguments) -> list["TrainingRow"]:
        topics = sorted(arguments.topics or phase4_done_topics(Path(f"{arguments.human}.completeness.tsv")))
        print(f"{len(topics)} topics: {' '.join(topics)}", flush=True)
        reports = {(report.run_id, report.topic_id): report for report in Report.load_runs([Path(run) for run in arguments.runs])}
        labels = Label.load_jsonl(Path(f"{arguments.human}.labels.jsonl"))
        rows = cls.from_labels(labels, NuggetBank.load_export_dir(Path(f"{arguments.human}.banks")), reports, set(topics))
        print(f"{len(rows):,} labelled (sentence, answer) pairs on {len({row.run_id for row in rows})} runs", flush=True)
        return rows

    @staticmethod
    def sample(rows: list["TrainingRow"], others_per_positive: float, rng: random.Random) -> list["TrainingRow"]:
        # the rows a model trains on: every positive, sibling and reference-filter negative, plus a random sample of the other negatives
        kept = [row for row in rows if row.kind != "other negative"]
        others = [row for row in rows if row.kind == "other negative"]
        wanted = min(len(others), int(others_per_positive * sum(row.kind == "positive" for row in rows)))
        return kept + rng.sample(others, wanted)

    @staticmethod
    def save_jsonl_gz(rows: list["TrainingRow"], path: Path, fold_of_run: dict[str, str]):
        # one JSON object per row, in row order; gzip without a timestamp, so equal rows give byte-equal files
        with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as zipped, io.TextIOWrapper(zipped, encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps({
                    "topic_id": row.topic_id, "run_id": row.run_id, "sentence_index": row.sentence_index, "answer_id": row.answer_id,
                    "question": row.item.question, "answer": row.item.answer, "sentence": row.item.sentence,
                    "previous_1": row.item.previous_1, "previous_2": row.item.previous_2, "label": row.value, "kind": row.kind, "resolution": row.resolution,
                    "fold": fold_of_run[row.run_id],
                }, ensure_ascii=False) + "\n")


def phase4_done_topics(completeness_tsv: Path) -> list[str]:
    # topics whose bank is approved and whose every Phase 4 assignment is done
    with open(completeness_tsv, encoding="utf-8") as tsv:
        return sorted(row["topic_id"] for row in csv.DictReader(tsv, delimiter="\t")
                      if row["p2_approved"] == "True" and row["p4_assignments"] != "0" and row["p4_done"] == row["p4_assignments"])


def sha256(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(prog="python -m autoargue.tuning.training_rows",
                                     description="Write the nugget_match training set (every human-labelled (sentence, answer) pair) for release, with its provenance.")
    parser.add_argument("--human", required=True, help="the --out prefix of python -m autoargue.formats.argue_dump")
    parser.add_argument("--runs", nargs="+", required=True, help="report-generation run files of the labelled runs")
    parser.add_argument("--folds", type=Path, required=True, help="folds.json: team groups and the leave-team-out folds; a run's fold is the one whose test team holds it")
    parser.add_argument("--topics", nargs="+", help="default: every topic whose bank is approved and whose Phase 4 is done")
    parser.add_argument("--out", type=Path, required=True, help="new directory: pairs.jsonl.gz, banks/, folds.json, manifest.json")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists; write a new directory")

    rows = TrainingRow.load(RowArguments(human=args.human, runs=args.runs, topics=args.topics))
    folds = json.loads(args.folds.read_text())
    fold_of_run = {run_id: name for name, fold in folds["folds"].items() for run_id in fold["test"]}
    if {row.run_id for row in rows} - fold_of_run.keys():
        raise ValueError(f"runs in no fold's test team: {sorted({row.run_id for row in rows} - fold_of_run.keys())}")
    topics = sorted({row.topic_id for row in rows})
    with open(f"{args.human}.completeness.tsv", encoding="utf-8") as tsv:
        complete = {row["topic_id"]: row["complete"] == "True" for row in csv.DictReader(tsv, delimiter="\t")}

    args.out.mkdir(parents=True)
    TrainingRow.save_jsonl_gz(rows, args.out / "pairs.jsonl.gz", fold_of_run)
    (args.out / "banks").mkdir()
    for topic in topics:
        shutil.copy(Path(f"{args.human}.banks") / f"{topic}.json", args.out / "banks" / f"{topic}.json")
    shutil.copy(args.folds, args.out / "folds.json")

    package = Path(__file__).resolve().parents[1]
    git = lambda *command: subprocess.run(["git", "-C", str(package), *command], check=True, capture_output=True, text=True).stdout
    kinds = lambda selected: dict(sorted(Counter(row.kind for row in selected).items()))
    by_topic = {topic: [] for topic in topics}
    for row in rows:
        by_topic[row.topic_id].append(row)
    manifest = {
        "command": ["python", "-m", "autoargue.tuning.training_rows", *(argv if argv is not None else sys.argv[1:])],
        "commit": git("rev-parse", "HEAD").strip(),
        "uncommitted_changes_in_autoargue": git("status", "--porcelain", ".").splitlines(),
        "inputs": {str(path): sha256(Path(path)) for path in [f"{args.human}.labels.jsonl", f"{args.human}.completeness.tsv", args.folds, *args.runs]},
        "outputs": {name: sha256(args.out / name) for name in ("pairs.jsonl.gz", "folds.json")} | {f"banks/{topic}.json": sha256(args.out / "banks" / f"{topic}.json") for topic in topics},
        "pairs": len(rows),
        "kinds": kinds(rows),
        "topics": {topic: {"complete": complete[topic], "pairs": len(selected), "runs": len({row.run_id for row in selected}), "kinds": kinds(selected)} for topic, selected in by_topic.items()},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {len(rows):,} pairs on {len(topics)} topics ({sum(complete[topic] for topic in topics)} complete) to {args.out}: {manifest['kinds']}", flush=True)


if __name__ == "__main__":
    main()
