import argparse
import dataclasses
import json
import math
import statistics
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from autoargue.components import doc_relevance
from autoargue.formats.argue_eval import read_judgments
from autoargue.records.bank import NuggetBank
from autoargue.records.label import KEY_FIELDS, Label
from autoargue.records.report import Report

AND_RULES = ("per_answer", "all", "any")
SUPPORT_RULES = ("partial", "all_attested", "none")
IMPORTANCE_WEIGHTS = {"vital": 2.0, "okay": 1.0}

SUMMED_METRICS = (
    "sentences",
    "sentences_with_citations_or_requiring_citations",
    "correctly_cited_sentences",
    "first_instance_sentences_missing_citation",
    "nuggets",
    "nuggets_weighted",
    "correct_nuggets",
    "correct_nuggets_weighted",
    "citations",
    "relevant_citations",
    "supporting_citations",
)
RATIOS = {
    "citation_relevance": ("relevant_citations", "citations"),
    "citation_support": ("supporting_citations", "citations"),
    "sentence_support": ("correctly_cited_sentences", "sentences_with_citations_or_requiring_citations"),
    "nugget_coverage": ("correct_nuggets", "nuggets"),
    "nugget_coverage_weighted": ("correct_nuggets_weighted", "nuggets_weighted"),
}


@dataclass(frozen=True)
class ScoringRules:
    and_rule: str = "per_answer"
    support: str = "partial"
    drop_answers_without_references: bool = True
    penalize_missing_topics: bool = False

    def __post_init__(self):
        if self.and_rule not in AND_RULES:
            raise ValueError(f"and_rule must be one of {AND_RULES}, got {self.and_rule!r}")
        if self.support not in SUPPORT_RULES:
            raise ValueError(f"support must be one of {SUPPORT_RULES}, got {self.support!r}")


PRESETS = {
    "argue-eval-2026": ScoringRules(and_rule="all", support="none", drop_answers_without_references=True, penalize_missing_topics=False),
}


def f1(precision: float, recall: float) -> float:
    if precision == 0.0 or recall == 0.0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def label_value(labels_by_component: dict[str, dict[tuple, Label]], component: str, *key) -> bool:
    if key not in labels_by_component[component]:
        raise ValueError(f"no {component} label for " + ", ".join(f"{field}={value!r}" for field, value in zip(KEY_FIELDS[component], key)))
    return labels_by_component[component][key].value


def labels_fitting(report: Report, labels: list[Label], bank: NuggetBank) -> dict[str, dict[tuple, Label]]:
    # the report's labels by component and key; a label that does not fit the report, or contradicts another, raises
    run_id, topic_id = report.run_id, report.topic_id
    answer_ids = {answer.answer_id for _, answer in bank.answers()}
    labels_by_component = {component: {} for component in KEY_FIELDS}
    for label in labels:
        where = f"run {run_id} topic {topic_id}: {label.component} label"
        if label.topic_id != topic_id or label.run_id not in (run_id, None):
            raise ValueError(f"{where} belongs to run {label.run_id} topic {label.topic_id}")
        if label.sentence_index is not None:
            if label.sentence_index >= len(report.sentences):
                raise ValueError(f"{where} for sentence {label.sentence_index}, but the report has {len(report.sentences)} sentences")
            citations = report.sentences[label.sentence_index].citations
            if label.component == "attestation" and label.doc_id not in citations:
                raise ValueError(f"{where} for {label.doc_id}, which sentence {label.sentence_index} does not cite")
            if label.component in ("citation_need", "first_instance") and citations:
                raise ValueError(f"{where} on sentence {label.sentence_index}, which has citations")
        if label.component == "nugget_match" and label.answer_id not in answer_ids:
            raise ValueError(f"{where} for answer {label.answer_id}, which is not in the bank")
        known = labels_by_component[label.component].setdefault(label.key, label)
        if known.value != label.value:
            disagreement = f"{known.evaluator} says {known.value}, {label.evaluator} says {label.value}"
            raise ValueError(f"conflicting {label.component} labels for {label.key}: {disagreement}")
    return labels_by_component


def score_report(report: Report, labels: list[Label], bank: NuggetBank, rules: ScoringRules) -> dict[str, float]:
    run_id, topic_id = report.run_id, report.topic_id
    labels_by_component = labels_fitting(report, labels, bank)
    attested = [
        [label_value(labels_by_component, "attestation", run_id, topic_id, index, doc_id) for doc_id in sentence.citations]
        for index, sentence in enumerate(report.sentences)
    ]
    relevant = [label_value(labels_by_component, "doc_relevance", topic_id, doc_id) for sentence in report.sentences for doc_id in sentence.citations]
    cited_sentences = sum(1 for sentence in report.sentences if sentence.citations)
    first_instances_missing_citation = sum(
        1
        for index, sentence in enumerate(report.sentences)
        if not sentence.citations
        and label_value(labels_by_component, "citation_need", run_id, topic_id, index)
        and label_value(labels_by_component, "first_instance", run_id, topic_id, index)
    )

    # an uncited sentence (no flags) earns no nugget credit under any rule
    if rules.support == "none":
        sentence_credits = [float(bool(flags)) for flags in attested]
    elif rules.support == "all_attested":
        sentence_credits = [float(bool(flags) and all(flags)) for flags in attested]
    else:
        sentence_credits = [sum(flags) / len(flags) if flags else 0.0 for flags in attested]

    answer_credits = defaultdict(float)
    for label in labels_by_component["nugget_match"].values():
        if label.value:
            answer_credits[label.answer_id] = max(answer_credits[label.answer_id], sentence_credits[label.sentence_index])

    units = []
    for nugget in bank.nuggets:
        weight = IMPORTANCE_WEIGHTS[nugget.importance] if nugget.importance else 1.0
        credits = [
            answer_credits[answer.answer_id]
            for answer in nugget.answers
            if answer.references or not rules.drop_answers_without_references
        ]
        if not credits:
            continue
        if nugget.aggregator == "AND" and rules.and_rule == "per_answer":
            units += [(weight, credit) for credit in credits]
        elif nugget.aggregator == "AND" and rules.and_rule == "all":
            units.append((weight, min(credits)))
        else:
            units.append((weight, max(credits)))

    row = {
        "sentences": len(report.sentences),
        "character_count": sum(len(unicodedata.normalize("NFKC", sentence.text)) for sentence in report.sentences),
        "sentences_with_citations_or_requiring_citations": cited_sentences + first_instances_missing_citation,
        "correctly_cited_sentences": sum(1 for flags in attested if flags and all(flags)),
        "first_instance_sentences_missing_citation": first_instances_missing_citation,
        "nuggets": len(units),
        "nuggets_weighted": math.fsum(weight for weight, _ in units),
        "correct_nuggets": math.fsum(credit for _, credit in units),
        "correct_nuggets_weighted": math.fsum(weight * credit for weight, credit in units),
        "citations": sum(len(sentence.citations) for sentence in report.sentences),
        "relevant_citations": sum(relevant),
        "supporting_citations": sum(map(sum, attested)),
    }
    row |= {ratio: row[numerator] / max(row[denominator], 1) for ratio, (numerator, denominator) in RATIOS.items()}
    row["f1"] = f1(row["sentence_support"], row["nugget_coverage"])
    row["f1_weighted"] = f1(row["sentence_support"], row["nugget_coverage_weighted"])
    return row


def from_chosen_evaluator(label: Label, evaluators: dict[str, str]) -> bool:
    # a component without a chosen evaluator keeps every label
    return label.evaluator == evaluators.get(label.component, label.evaluator)


def choose_evaluators(reports: list[Report], labels: list[Label], evaluators: dict[str, str] | None = None) -> dict[str, str]:
    chosen = dict(evaluators or {})
    if not chosen.keys() <= KEY_FIELDS.keys():
        raise ValueError(f"unknown components {sorted(chosen.keys() - KEY_FIELDS.keys())}; one of {list(KEY_FIELDS)}")
    scored = {(report.run_id, report.topic_id) for report in reports} | {(None, report.topic_id) for report in reports}
    found = defaultdict(set)
    for label in labels:
        if (label.run_id, label.topic_id) in scored:
            found[label.component].add(label.evaluator)
    unlabeled = sorted(chosen.keys() - found.keys())
    if unlabeled:
        raise ValueError(f"evaluators were chosen for {unlabeled}, but the scored reports have no labels of those components")
    for component, names in found.items():
        if component in chosen and chosen[component] not in names:
            raise ValueError(f"no {component} labels from evaluator {chosen[component]!r} in the scored reports; found {sorted(names)}")
        if component not in chosen:
            if len(names) > 1:
                raise ValueError(f"{component} labels in the scored reports come from several evaluators {sorted(names)}; choose one")
            [chosen[component]] = names
    return chosen


def score(
    reports: list[Report],
    labels: list[Label],
    banks: dict[str, NuggetBank],
    rules: ScoringRules,
    evaluators: dict[str, str] | None = None,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, str]]:
    for bank in banks.values():
        importances = {nugget.importance for nugget in bank.nuggets}
        if importances != {None} and not importances <= IMPORTANCE_WEIGHTS.keys():
            raise ValueError(f"topic {bank.topic_id}: importance must be one of {list(IMPORTANCE_WEIGHTS)} on every nugget or on none, got {importances}")
    topics_without_bank = {report.topic_id for report in reports} - banks.keys()
    if topics_without_bank:
        raise ValueError(f"no nugget bank for topics {sorted(topics_without_bank)}")

    chosen = choose_evaluators(reports, labels, evaluators)
    labels_by_run_topic = defaultdict(list)
    for label in labels:
        if from_chosen_evaluator(label, chosen):
            labels_by_run_topic[label.run_id, label.topic_id].append(label)

    scores = {}
    for report in reports:
        run_scores = scores.setdefault(report.run_id, {})
        if report.topic_id in run_scores:
            raise ValueError(f"run {report.run_id} has more than one report for topic {report.topic_id}")
        report_labels = labels_by_run_topic[report.run_id, report.topic_id] + labels_by_run_topic[None, report.topic_id]
        run_scores[report.topic_id] = score_report(report, report_labels, banks[report.topic_id], rules)

    for run_id, run_scores in scores.items():
        if rules.penalize_missing_topics:
            for topic_id in banks.keys() - run_scores.keys():
                run_scores[topic_id] = score_report(Report(run_id, topic_id, ()), [], banks[topic_id], rules)
        topic_rows = [run_scores[topic_id] for topic_id in sorted(run_scores)]
        summary = {metric: math.fsum(row[metric] for row in topic_rows) for metric in SUMMED_METRICS}
        summary["character_count_median"] = statistics.median(row["character_count"] for row in topic_rows)
        summary["character_count_max"] = max(row["character_count"] for row in topic_rows)
        for ratio, (numerator, denominator) in RATIOS.items():
            summary[f"{ratio}_micro"] = summary[numerator] / max(summary[denominator], 1)
            summary[f"{ratio}_macro"] = float(np.mean([row[ratio] for row in topic_rows]))
        summary["f1_micro"] = f1(summary["sentence_support_micro"], summary["nugget_coverage_micro"])
        summary["f1_macro"] = float(np.mean([row["f1"] for row in topic_rows]))
        summary["f1_weighted_micro"] = f1(summary["sentence_support_micro"], summary["nugget_coverage_weighted_micro"])
        summary["f1_weighted_macro"] = float(np.mean([row["f1_weighted"] for row in topic_rows]))
        run_scores["all"] = summary
    return scores, chosen


def check_label_completeness(reports: list[Report], labels: list[Label], banks: dict[str, NuggetBank], evaluators: dict[str, str]):
    # doc_relevance and attestation if a sentence is cited, citation_need if one is uncited, nugget_match if a citation is a bank reference doc;
    # counted over the labels score() uses (the chosen evaluator's), so a run labelled only by another evaluator is not scored as if unmatched
    components_present = defaultdict(set)
    for label in labels:
        if from_chosen_evaluator(label, evaluators):
            components_present[label.run_id, label.topic_id].add(label.component)
    for report in reports:
        cited_docs = {doc_id for sentence in report.sentences for doc_id in sentence.citations}
        expected = {"doc_relevance", "attestation"} if cited_docs else set()
        expected |= {"citation_need"} if any(not sentence.citations for sentence in report.sentences) else set()
        expected |= {"nugget_match"} if cited_docs & doc_relevance.relevant_doc_ids(banks[report.topic_id]) else set()
        missing = expected - components_present[report.run_id, report.topic_id] - components_present[None, report.topic_id]
        if missing:
            raise ValueError(f"--labels have no {sorted(missing)} labels for run {report.run_id} topic {report.topic_id}")


def write_scores_tsv(scores: dict[str, dict[str, dict[str, float]]], path: Path):
    with open(path, "w", encoding="utf-8") as tsv:
        tsv.write("run_id\trequest_id\tmetric\tvalue\n")
        for run_id in sorted(scores):
            for topic_id in ["all", *sorted(scores[run_id].keys() - {"all"})]:
                for metric, value in scores[run_id][topic_id].items():
                    tsv.write(f"{run_id}\t{topic_id}\t{metric}\t{float(value)!r}\n")


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(prog="python -m autoargue.evaluation.legacy_score", description="Score judged reports against nugget banks.")
    parser.add_argument("judgments", nargs="*", type=Path, help="argue-eval judgments.jsonl files; all runs go into one output")
    parser.add_argument("--labels", nargs="+", type=Path, default=[], help="labels.jsonl files written by python -m autoargue.judging.judge")
    parser.add_argument("--runs", nargs="+", type=Path, default=[], help="report-generation run files whose reports --labels judge")
    parser.add_argument("--topics", nargs="+", help="score only these topic ids")
    parser.add_argument("--evaluator", action="append", default=[], metavar="COMPONENT=NAME", help="score COMPONENT with evaluator NAME; repeatable")
    parser.add_argument("--banks", type=Path, required=True, help="directory of nugget banks in the annotation tool's export format")
    parser.add_argument("--out", required=True, help="writes OUT.scores.tsv and OUT.rules.json")
    parser.add_argument("--legacy-dir", type=Path, help="also writes LEGACY_DIR/all-scores.tsv, the file human_argue_scores.py reads")
    parser.add_argument("--preset", choices=PRESETS, help="start from these rules instead of the defaults; the flags below override it")
    parser.add_argument("--and-rule", choices=AND_RULES)
    parser.add_argument("--support", choices=SUPPORT_RULES)
    parser.add_argument("--drop-answers-without-references", action=argparse.BooleanOptionalAction)
    parser.add_argument("--penalize-missing-topics", action=argparse.BooleanOptionalAction)
    args = parser.parse_args(argv)
    if not args.judgments and not args.runs:
        parser.error("give argue-eval judgments files, or --runs with --labels")
    if any("=" not in choice for choice in args.evaluator):
        parser.error("--evaluator takes COMPONENT=NAME")

    overrides = {field.name: getattr(args, field.name) for field in dataclasses.fields(ScoringRules) if getattr(args, field.name) is not None}
    rules = dataclasses.replace(PRESETS[args.preset] if args.preset else ScoringRules(), **overrides)
    banks = NuggetBank.load_export_dir(args.banks)
    reports, labels = [], []
    for path in args.judgments:
        file_reports, file_labels = read_judgments(path, banks)
        reports += file_reports
        labels += file_labels
    run_reports = Report.load_runs(args.runs)
    topics_without_bank = sorted({report.topic_id for report in run_reports} - banks.keys())
    if topics_without_bank:
        skipped = sum(report.topic_id not in banks for report in run_reports)
        print(f"skipping {skipped} run reports on topics without a nugget bank: {' '.join(topics_without_bank)}")
    run_reports = [report for report in run_reports if report.topic_id in banks]
    labels += [label for path in args.labels for label in Label.load_jsonl(path)]
    if args.topics:
        unavailable = sorted(set(args.topics) - {report.topic_id for report in reports + run_reports})
        if unavailable:
            raise ValueError(f"--topics {' '.join(unavailable)}: no reports with a nugget bank for these topics")
        reports = [report for report in reports if report.topic_id in args.topics]
        run_reports = [report for report in run_reports if report.topic_id in args.topics]
        banks = {topic_id: bank for topic_id, bank in banks.items() if topic_id in args.topics}
        print(f"--topics keeps {len(reports) + len(run_reports)} reports", flush=True)

    reports += run_reports
    if not reports:
        raise ValueError("no reports left to score")
    evaluators = choose_evaluators(reports, labels, dict(choice.split("=", 1) for choice in args.evaluator))
    check_label_completeness(run_reports, labels, banks, evaluators)

    scores, evaluators = score(reports, labels, banks, rules, evaluators)
    write_scores_tsv(scores, f"{args.out}.scores.tsv")
    Path(f"{args.out}.rules.json").write_text(json.dumps({**dataclasses.asdict(rules), "evaluators": evaluators}, indent=2) + "\n", encoding="utf-8")
    print(f"scored {len(reports)} reports from {len(scores)} runs under {rules}, evaluators {evaluators}")
    print(f"wrote {args.out}.scores.tsv and {args.out}.rules.json")
    if args.legacy_dir:
        args.legacy_dir.mkdir(parents=True, exist_ok=True)
        write_scores_tsv(scores, args.legacy_dir / "all-scores.tsv")
        print(f"wrote {args.legacy_dir / 'all-scores.tsv'}")


if __name__ == "__main__":
    main()
