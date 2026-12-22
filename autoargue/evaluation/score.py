import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from autoargue.evaluation.legacy_score import choose_evaluators, from_chosen_evaluator, label_value, labels_fitting
from autoargue.records.bank import NuggetBank
from autoargue.records.label import Label
from autoargue.records.report import Report

# The final RAGTIME 2026 report-generation rules, the rules of the release's score_repgen.py: the same two judgment files in, the same per-run files out. Labels and run files are a second way in, turned into the same two files.
SCORES = ("nugget_coverage", "nugget_mentioned", "sentence_support")
COUNTS = ("sentences", "citations", "nugget_units")
JUDGED_COMPONENTS = ("attestation", "nugget_match")


def nugget_units(bank: NuggetBank) -> dict[str, set[str]]:
    # the units a report is credited for, as {unit: answer ids that mention it}: an OR nugget is one unit, each answer of an AND nugget its own
    units = {}
    for nugget in bank.nuggets:
        if nugget.aggregator == "OR":
            units[nugget.question_id] = {answer.answer_id for answer in nugget.answers}
        else:
            units |= {answer.answer_id: {answer.answer_id} for answer in nugget.answers}
    return units


def support_of(sentence: dict, fully_supporting_docs: set[str]) -> float:
    # the share of the sentence's cited documents that fully support it on their own; 0 without citations
    cited = sentence["citations"]
    return sum(doc in fully_supporting_docs for doc in cited) / len(cited) if cited else 0.0


def score_report(sentences: list[dict], fully_supporting_docs: dict[int, set[str]], units: dict[str, set[str]]) -> dict:
    # sentences: the report's sentence_nuggets rows; fully_supporting_docs: {sentence_index: doc ids}
    support = {s["sentence_index"]: support_of(s, fully_supporting_docs[s["sentence_index"]]) for s in sentences}
    mentions = {unit: [support[s["sentence_index"]] for s in sentences if answer_ids & set(s["answers"])] for unit, answer_ids in units.items()}
    citations = sum(len(s["citations"]) for s in sentences)
    return {
        "sentence_support": mean(support.values()) if sentences else 0.0,
        # a unit scores the mean support of the sentences that mention it; 0 if none does
        "nugget_coverage": mean(mean(supports) if supports else 0.0 for supports in mentions.values()),
        "nugget_mentioned": mean(bool(supports) for supports in mentions.values()),
        "sentences": len(sentences),
        "citations": citations,
        "nugget_units": len(units),
    }


def score_rows(citation_support: list[dict], sentence_nuggets: list[dict], banks: dict[str, NuggetBank], topic_ids: list[str]) -> dict[str, dict[str, dict]]:
    # per run, {"all" or topic: scores}; a run is scored on every topic of topic_ids, a topic it has no sentences for counts as 0
    fully_supporting_docs = defaultdict(lambda: defaultdict(set))  # (run, topic) -> sentence index -> doc ids
    labelled = set()
    for row in citation_support:
        labelled.add((row["run_id"], row["topic_id"], row["sentence_index"], row["doc_id"]))
        if row["support_level"] == "fully_supported":
            fully_supporting_docs[row["run_id"], row["topic_id"]][row["sentence_index"]].add(row["doc_id"])
    reports = defaultdict(list)  # (run, topic) -> sentences
    for row in sentence_nuggets:
        if missing := [doc for doc in row["citations"] if (row["run_id"], row["topic_id"], row["sentence_index"], doc) not in labelled]:
            raise ValueError(f"run {row['run_id']} topic {row['topic_id']} sentence {row['sentence_index']}: no support label for {missing}")
        reports[row["run_id"], row["topic_id"]].append(row)
    units = {topic_id: nugget_units(banks[topic_id]) for topic_id in topic_ids}
    scores = {}
    for run_id in sorted({run_id for run_id, _ in reports}):
        per_topic = {topic_id: score_report(reports[run_id, topic_id], fully_supporting_docs[run_id, topic_id], units[topic_id]) for topic_id in topic_ids}
        overall = {metric: mean(row[metric] for row in per_topic.values()) for metric in SCORES}
        overall |= {metric: sum(row[metric] for row in per_topic.values()) for metric in COUNTS}
        scores[run_id] = {"all": overall, **per_topic}
    return scores


def rows_from_labels(reports: list[Report], labels: list[Label], banks: dict[str, NuggetBank],
                     evaluators: dict[str, str] | None = None) -> tuple[list[dict], list[dict], dict[str, str]]:
    # the two files' rows: a cited document's attestation label is its support level (YES fully_supported, NO not_supported), and a sentence
    # states the answers whose nugget_match label is YES. These rules check every sentence against every answer, so every (sentence, bank
    # answer) needs a nugget_match label (reference_filter labels do not have them). Labels of other components are ignored.
    duplicates = sorted(key for key, count in Counter((report.run_id, report.topic_id) for report in reports).items() if count > 1)
    if duplicates:
        raise ValueError(f"more than one report for (run, topic) {duplicates}")
    labels = [label for label in labels if label.component in JUDGED_COMPONENTS]
    chosen = choose_evaluators(reports, labels, evaluators)
    labels_by_report = defaultdict(list)
    for label in labels:
        if from_chosen_evaluator(label, chosen):
            labels_by_report[label.run_id, label.topic_id].append(label)
    citation_support, sentence_nuggets = [], []
    for report in reports:
        run_id, topic_id = report.run_id, report.topic_id
        found = labels_fitting(report, labels_by_report[run_id, topic_id], banks[topic_id])
        answer_ids = [answer.answer_id for _, answer in banks[topic_id].answers()]
        for index, sentence in enumerate(report.sentences):
            position = {"topic_id": topic_id, "run_id": run_id, "sentence_index": index, "sentence": sentence.text}
            citation_support += [
                position | {"doc_id": doc_id, "support_level": "fully_supported" if label_value(found, "attestation", run_id, topic_id, index, doc_id) else "not_supported"}
                for doc_id in sentence.citations
            ]
            if missing := [answer_id for answer_id in answer_ids if (run_id, topic_id, index, answer_id) not in found["nugget_match"]]:
                raise ValueError(f"run {run_id} topic {topic_id} sentence {index}: no nugget_match label for answers {missing}; "
                                 f"every sentence is checked against every answer, so judge with --eligibility all_answers")
            stated = sorted(answer_id for answer_id in answer_ids if found["nugget_match"][run_id, topic_id, index, answer_id].value)
            sentence_nuggets.append(position | {"citations": list(sentence.citations), "answers": stated})
    return citation_support, sentence_nuggets, chosen


def write_release(scores: dict[str, dict[str, dict]], citation_support: list[dict], sentence_nuggets: list[dict], out_dir: Path):
    # per run: <run>.scores.tsv (the "all" rows are the mean over topics, counts summed) and the run's rows of the two judgment files
    out_dir.mkdir(parents=True)  # raises if it exists: never overwrite a release
    for run_id, run_scores in scores.items():
        with open(out_dir / f"{run_id}.scores.tsv", "w", newline="", encoding="utf-8") as tsv:
            writer = csv.writer(tsv, delimiter="\t", lineterminator="\n")
            writer.writerow(["run_id", "topic_id", "metric", "value"])
            for topic_id, row in run_scores.items():
                writer.writerows([run_id, topic_id, metric, f"{row[metric]:.6f}"] for metric in SCORES)
                writer.writerows([run_id, topic_id, metric, row[metric]] for metric in COUNTS)
        for name, rows in (("citation_support", citation_support), ("sentence_nuggets", sentence_nuggets)):
            with open(out_dir / f"{run_id}.{name}.jsonl", "w", encoding="utf-8") as jsonl:
                jsonl.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows if row["run_id"] == run_id)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(prog="python -m autoargue.evaluation.score",
                                     description="RAGTIME 2026 report-generation scores under the final release rules, from the two judgment files or from labels.")
    parser.add_argument("--citation-support", type=Path, help="JSONL, one row per (sentence, cited document) with its support_level; only fully_supported counts")
    parser.add_argument("--sentence-nuggets", type=Path, help="JSONL, one row per report sentence: its citations and answers, the bank answers it states (n<i>a<j>)")
    parser.add_argument("--labels", nargs="+", type=Path, help="instead of the two files: labels.jsonl files with attestation and nugget_match labels")
    parser.add_argument("--runs", nargs="+", type=Path, help="with --labels: the run files whose reports they judge")
    parser.add_argument("--evaluator", action="append", default=[], metavar="COMPONENT=NAME", help="with --labels: take COMPONENT's labels from evaluator NAME; repeatable")
    parser.add_argument("--banks", type=Path, required=True, help="directory of <topic>.json nugget banks; answer n<i>a<j> is answer j of nugget i")
    parser.add_argument("--topics", type=Path, required=True, help="text file, one scored topic id per line; a topic for which a run has no sentences counts as 0")
    parser.add_argument("--out", type=Path, required=True, help="new directory: <run>.scores.tsv, <run>.citation_support.jsonl, <run>.sentence_nuggets.jsonl per run")
    args = parser.parse_args(argv)
    two_files, labelled = (args.citation_support, args.sentence_nuggets), (args.labels, args.runs)
    if not (all(two_files) and not any(labelled) and not args.evaluator) and not (all(labelled) and not any(two_files)):
        parser.error("give --citation-support and --sentence-nuggets, or --labels and --runs (and optionally --evaluator)")
    if any("=" not in choice for choice in args.evaluator):
        parser.error("--evaluator takes COMPONENT=NAME")

    topic_ids = args.topics.read_text().split()
    banks = NuggetBank.load_export_dir(args.banks)
    if missing := sorted(set(topic_ids) - banks.keys()):
        raise ValueError(f"no nugget bank in {args.banks} for topics {missing}")
    if args.labels:
        reports = Report.load_runs(args.runs)
        if skipped := sorted({report.topic_id for report in reports} - set(topic_ids)):
            print(f"skipping {sum(report.topic_id in skipped for report in reports)} reports on topics outside --topics: {' '.join(skipped)}", flush=True)
        labels = [label for path in args.labels for label in Label.load_jsonl(path)]
        evaluators = dict(choice.split("=", 1) for choice in args.evaluator)
        citation_support, sentence_nuggets, chosen = rows_from_labels([report for report in reports if report.topic_id in topic_ids], labels, banks, evaluators)
        print(f"evaluators: {chosen}", flush=True)
    else:
        # as in score_repgen.py: rows of other topics are skipped and a row's "scored" field is dropped
        read_rows = lambda path: [{k: v for k, v in row.items() if k != "scored"} for row in map(json.loads, path.open(encoding="utf-8")) if row["topic_id"] in topic_ids]
        citation_support, sentence_nuggets = read_rows(args.citation_support), read_rows(args.sentence_nuggets)
    scores = score_rows(citation_support, sentence_nuggets, banks, topic_ids)
    write_release(scores, citation_support, sentence_nuggets, args.out)
    print(f"{len(scores)} runs x {len(topic_ids)} topics -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
