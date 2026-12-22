import argparse
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from autoargue.components import attestation, nugget_match
from autoargue.evaluation.legacy_score import choose_evaluators
from autoargue.formats.argue_eval import read_judgments
from autoargue.records.bank import NuggetBank
from autoargue.records.documents import DocumentStore
from autoargue.records.label import Label
from autoargue.records.report import Report

CELLS = ((True, True), (True, False), (False, True), (False, False))  # (human value, judge value); the order cohen_kappa takes its counts in


def cohen_kappa(both_yes, human_only, model_only, both_no):
    both_yes, human_only, model_only, both_no = (np.asarray(count, dtype=float) for count in (both_yes, human_only, model_only, both_no))
    n = both_yes + human_only + model_only + both_no
    human_yes = (both_yes + human_only) / n
    model_yes = (both_yes + model_only) / n
    expected = human_yes * model_yes + (1 - human_yes) * (1 - model_yes)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = np.where(expected < 1, ((both_yes + both_no) / n - expected) / (1 - expected), np.nan)
    return float(kappa) if kappa.ndim == 0 else kappa


def calibration(probabilities_and_human_values: list[tuple[float, bool]], bins: int = 10) -> list[tuple[float, float, int, float, float]]:
    members = defaultdict(list)
    for probability, human_value in probabilities_and_human_values:
        members[min(int(probability * bins), bins - 1)].append((probability, human_value))
    return [
        (index / bins, (index + 1) / bins, len(rows), sum(p for p, _ in rows) / len(rows), sum(value for _, value in rows) / len(rows))
        for index, rows in sorted(members.items())
    ]


def bootstrap_kappa_difference(cells: np.ndarray, resamples: int, seed: int) -> np.ndarray:
    # cells: (2 judges, topics, 4) counts in CELLS order; both judges share every topic draw
    draws = np.random.default_rng(seed).integers(0, cells.shape[1], size=(resamples, cells.shape[1]))
    kappas = cohen_kappa(*np.moveaxis(cells[:, draws].sum(2), -1, 0))
    return kappas[0] - kappas[1]


def confusion(pairs: list[tuple[Label, Label]]) -> list[int]:
    cells = Counter((human.value, judged.value) for human, judged in pairs)
    return [cells[cell] for cell in CELLS]


def in_scope(label: Label, reports: dict[tuple[str, str], Report], topics: set[str]) -> bool:
    return (label.run_id, label.topic_id) in reports or (label.run_id is None and label.topic_id in topics)


def labels_from_files(paths: list[Path], side: str) -> list[Label]:
    labels = [label for path in paths for label in Label.load_jsonl(path)]
    values = defaultdict(set)
    for label in labels:
        values[label.evaluator, label.component, *label.key].add(label.value)
    conflicts = [key for key, found in values.items() if len(found) > 1]
    if conflicts:
        raise ValueError(f"{side} labels: {len(conflicts)} (evaluator, label key) pairs are both YES and NO across {[str(path) for path in paths]}, e.g. {conflicts[0]}")
    called = [label for label in labels if not attestation.decided_without_document(label)]
    if any(label.component == "attestation" for label in labels):
        print(f"{side} attestation: {len(labels) - len(called)} labels for cited documents missing from the document store (False without a call) left out", flush=True)
    return called


def labels_from_judgments(paths: list[Path], banks: dict[str, NuggetBank]) -> tuple[list[Report], list[Label]]:
    reports, labels = [], []
    for path in paths:
        file_reports, file_labels = read_judgments(path, banks)
        reports += file_reports
        labels += file_labels
    matched = {label.key for label in labels if label.component == "nugget_match"}
    match_evaluators = {label.evaluator for label in labels if label.component == "nugget_match"}
    if len(match_evaluators) != 1:
        raise ValueError(f"the judgments' nugget matches carry evaluators {sorted(match_evaluators)}; expected one")
    [match_evaluator] = match_evaluators
    eligible = [
        (report.run_id, report.topic_id, index, answer.answer_id)
        for report in reports
        for index, sentence in enumerate(report.sentences)
        for _, answer in nugget_match.eligible_answers(banks[report.topic_id], sentence.citations, "reference_filter")
    ]
    print(f"judgments nugget_match: the reference_filter eligible (sentence, answer) pairs, YES where the judgments match; "
          f"{len(matched - set(eligible))} matches on answer ids outside that set (duplicate answer text) left out", flush=True)
    return reports, [label for label in labels if label.component != "nugget_match"] + [
        Label.from_key("nugget_match", key, key in matched, match_evaluator) for key in eligible
    ]


@dataclass
class JudgeLabels:
    # one judge's labels, ready to pair with the human's: in scope, from the chosen evaluator per component,
    # nugget_match left out on topics whose human bank differs from the judged bank in content (answer ids are bank positions)
    labels: dict[tuple, Label]  # by (component, *label.key)
    evaluators: dict[str, str]
    content_changed: list[str]

    @classmethod
    def scoped(cls, labels: list[Label], banks: dict[str, NuggetBank], human_banks: dict[str, NuggetBank], reports: dict[tuple[str, str], Report],
               topics: set[str], evaluator_choices: dict[str, str]) -> "JudgeLabels":
        evaluators = choose_evaluators(list(reports.values()), labels, evaluator_choices)
        content_changed = sorted(
            topic_id for topic_id in topics
            if topic_id not in human_banks or topic_id not in banks
            or human_banks[topic_id].without_references() != banks[topic_id].without_references()
        )
        return cls(
            {
                (label.component, *label.key): label
                for label in labels
                if in_scope(label, reports, topics) and label.evaluator == evaluators.get(label.component)
                and not (label.component == "nugget_match" and label.topic_id in content_changed)
            },
            evaluators,
            content_changed,
        )


def summary_rows(component: str, pairs: list[tuple[Label, Label]], evaluator: str) -> list[tuple]:
    # prints the model's agreement with the human on one component and returns the TSV rows: summary, 2x2, human raw x model, calibration
    cells = confusion(pairs)
    both_yes, human_only, model_only, both_no = cells
    n = len(pairs)
    precision = both_yes / (both_yes + model_only) if both_yes + model_only else None
    recall = both_yes / (both_yes + human_only) if both_yes + human_only else None
    summary = {
        "n": n,
        "agreement": (both_yes + both_no) / n,
        "kappa": cohen_kappa(*cells),
        "human_yes_rate": (both_yes + human_only) / n,
        "model_yes_rate": (both_yes + model_only) / n,
        "precision": precision,
        "recall": recall,
        "f1": None if precision is None or recall is None else 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall),
    }
    print(f"\n{component} ({evaluator} vs human), " + ", ".join(f"{name} {value:.4g}" if isinstance(value, float) else f"{name} {value}"
                                                          for name, value in summary.items()), flush=True)
    rows = [(component, "summary", "", name, value) for name, value in summary.items()]
    print(f"  human YES / model YES {both_yes}, human YES / model NO {human_only}, human NO / model YES {model_only}, human NO / model NO {both_no}")
    rows += [(component, "2x2", f"human {'YES' if human_value else 'NO'}", f"model {'YES' if model_value else 'NO'}", count)
             for (human_value, model_value), count in zip(CELLS, cells)]
    if any(human.raw is not None for human, _ in pairs):
        by_raw = Counter((human.raw or "(none)", model_label.value) for human, model_label in pairs)
        for raw in sorted({raw for raw, _ in by_raw}):
            print(f"  human {raw}: model YES {by_raw[raw, True]}, model NO {by_raw[raw, False]}")
            rows += [(component, "human raw x model", raw, "model YES", by_raw[raw, True]), (component, "human raw x model", raw, "model NO", by_raw[raw, False])]
    with_probability = [(model_label.probability, human.value) for human, model_label in pairs if model_label.probability is not None]
    if with_probability:
        print(f"  calibration over {len(with_probability)} labels with P(YES):")
        for low, high, count, mean_probability, human_yes_rate in calibration(with_probability):
            print(f"    P(YES) {low:.1f}-{high:.1f}: n {count}, mean P(YES) {mean_probability:.3f}, human YES rate {human_yes_rate:.3f}")
            rows += [(component, "calibration", f"{low:.1f}-{high:.1f}", name, value)
                     for name, value in [("n", count), ("mean_probability", mean_probability), ("human_yes_rate", human_yes_rate)]]
    return rows


def print_examples(component: str, pairs: list[tuple[Label, Label]], count: int, seed: int, reports: dict[tuple[str, str], Report],
                   documents: DocumentStore | None, human_banks: dict[str, NuggetBank]):
    disagreements = [pair for pair in pairs if pair[0].value != pair[1].value]
    for human, model_label in random.Random(seed).sample(disagreements, min(count, len(disagreements))):
        sentence = reports[human.run_id, human.topic_id].sentences[human.sentence_index].text.replace("\n", " ")
        print(f"  --- {human.run_id} / {human.topic_id} / sentence {human.sentence_index}: human {human.value} ({human.raw}), "
              f"model {model_label.value} (P(YES) {model_label.probability}, raw {model_label.raw!r})\n      sentence: {sentence}")
        if component == "attestation":
            stored = documents.get([human.doc_id]).get(human.doc_id) if documents else None
            excerpt = attestation.document(*stored)[:400].replace("\n", " ") if stored and stored[1] is not None else "(no document store or text)"
            print(f"      document {human.doc_id}: {excerpt}")
        if component == "nugget_match":
            nugget, answer = human_banks[human.topic_id].answer(human.answer_id)
            print(f"      question: {nugget.question}\n      answer: {answer.text}")


def baseline_rows(component: str, triples: list[tuple[Label, Label, Label]], evaluator: str, baseline_evaluator: str, resamples: int, seed: int) -> list[tuple]:
    # prints kappa(model) - kappa(baseline) on the (human, model, baseline) triples with its topic bootstrap and returns the TSV rows
    triples_by_topic = defaultdict(list)
    for triple in triples:
        triples_by_topic[triple[0].topic_id].append(triple)
    topics_paired = sorted(triples_by_topic)
    cells = np.array([
        [confusion([(human, model_label) for human, model_label, _ in triples_by_topic[topic_id]]) for topic_id in topics_paired],
        [confusion([(human, baseline_label) for human, _, baseline_label in triples_by_topic[topic_id]]) for topic_id in topics_paired],
    ], dtype=float)
    point = cohen_kappa(*cells.sum(1).T)
    difference = bootstrap_kappa_difference(cells, resamples, seed)
    low, high = np.nanpercentile(difference, [2.5, 97.5])
    comparison = {
        "n": len(triples),
        "topics": len(topics_paired),
        "kappa_model": point[0],
        "kappa_baseline": point[1],
        "difference": point[0] - point[1],
        "bootstrap_mean_difference": float(np.nanmean(difference)),
        "ci_low": float(low),
        "ci_high": float(high),
        "share_above_0": float(np.mean(difference > 0)),
        "undefined_resamples": int(np.isnan(difference).sum()),
    }
    print(f"  {component} ({evaluator} vs baseline {baseline_evaluator}): n {len(triples)} over {len(topics_paired)} topics, "
          f"kappa {point[0]:.3f} vs {point[1]:.3f}, difference {point[0] - point[1]:+.3f}, bootstrap mean {comparison['bootstrap_mean_difference']:+.3f}, "
          f"95% CI [{low:+.3f}, {high:+.3f}], share > 0 {comparison['share_above_0']:.1%}, undefined resamples {comparison['undefined_resamples']}", flush=True)
    return [(component, "baseline comparison", "", name, value) for name, value in comparison.items()]


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(prog="python -m autoargue.evaluation.agreement", description="Agreement between human labels and model labels, per component.")
    parser.add_argument("--human", type=Path, required=True, help="labels.jsonl from python -m autoargue.formats.argue_dump")
    parser.add_argument("--human-banks", type=Path, required=True, help="the banks written with those labels (their answer ids)")
    parser.add_argument("--banks", type=Path, required=True, help="the banks the model labels were judged against")
    parser.add_argument("--labels", nargs="+", type=Path, help="model labels.jsonl files from python -m autoargue.judging.judge")
    parser.add_argument("--runs", nargs="+", type=Path, help="run files of the --labels reports; with --topics they set the scope")
    parser.add_argument("--judgments", nargs="+", type=Path, help="argue-eval judgments.jsonl files instead of --labels")
    parser.add_argument("--baseline-labels", nargs="+", type=Path, help="labels.jsonl files of a baseline judge, compared with the model on the same items")
    parser.add_argument("--baseline-judgments", nargs="+", type=Path, help="argue-eval judgments.jsonl files of a baseline judge instead of --baseline-labels")
    parser.add_argument("--baseline-banks", type=Path, help="the banks the baseline was judged against (default --banks)")
    parser.add_argument("--baseline-evaluator", action="append", default=[], metavar="COMPONENT=NAME", help="baseline evaluator per component; repeatable")
    parser.add_argument("--documents", type=Path, help="document store, to show document excerpts in the examples")
    parser.add_argument("--evaluator", action="append", default=[], metavar="COMPONENT=NAME", help="model evaluator per component; repeatable")
    parser.add_argument("--topics", nargs="+", help="compare only these topic ids")
    parser.add_argument("--examples", type=int, default=0, help="disagreements to print per component")
    parser.add_argument("--resamples", type=int, default=2000, help="topic bootstrap resamples for the baseline comparison")
    parser.add_argument("--seed", type=int, default=1, help="seed for the sampled examples and the bootstrap")
    parser.add_argument("--out", help="writes OUT.agreement.tsv")
    args = parser.parse_args(argv)
    if (args.labels is None) == (args.judgments is None) or (args.labels is not None) != (args.runs is not None):
        parser.error("give either --labels with --runs, or --judgments")
    if args.baseline_labels is not None and args.baseline_judgments is not None:
        parser.error("give either --baseline-labels or --baseline-judgments")
    if (args.baseline_banks or args.baseline_evaluator) and not (args.baseline_labels or args.baseline_judgments):
        parser.error("--baseline-banks and --baseline-evaluator need --baseline-labels or --baseline-judgments")
    if any("=" not in choice for choice in args.evaluator + args.baseline_evaluator):
        parser.error("--evaluator and --baseline-evaluator take COMPONENT=NAME")

    human_banks = NuggetBank.load_export_dir(args.human_banks)
    banks = NuggetBank.load_export_dir(args.banks)
    if args.judgments:
        judged_reports, model_labels = labels_from_judgments(args.judgments, banks)
    else:
        judged_reports = Report.load_runs(args.runs)
        model_labels = labels_from_files(args.labels, "model")
    unknown_topics = sorted(set(args.topics or ()) - {report.topic_id for report in judged_reports})
    if unknown_topics:
        parser.error(f"--topics {' '.join(unknown_topics)}: no reports on these topics")
    topics = set(args.topics) if args.topics else {report.topic_id for report in judged_reports}
    reports = {(report.run_id, report.topic_id): report for report in judged_reports if report.topic_id in topics}

    model = JudgeLabels.scoped(model_labels, banks, human_banks, reports, topics, dict(choice.split("=", 1) for choice in args.evaluator))
    eligibility_drift = sorted(topic_id for topic_id in topics if topic_id not in model.content_changed and human_banks[topic_id] != banks[topic_id])
    if model.content_changed:
        print(f"nugget_match left out on {len(model.content_changed)} topics whose human bank differs from --banks in questions, aggregators, answers or order "
              f"(answer ids do not carry over): {' '.join(model.content_changed)}", flush=True)
    if eligibility_drift:
        print(f"eligibility drift: on {len(eligibility_drift)} topics the banks agree in content but not in references, so doc relevance and "
              f"reference_filter eligibility differ between the human bank and --banks: {' '.join(eligibility_drift)}", flush=True)
    human_labels = [
        human for human in Label.load_jsonl(args.human)
        if in_scope(human, reports, topics) and not (human.component == "nugget_match" and human.topic_id in model.content_changed)
    ]
    pairs = defaultdict(list)
    for human in human_labels:
        model_label = model.labels.get((human.component, *human.key))
        if model_label is not None:
            pairs[human.component].append((human, model_label))

    human_in_scope = Counter(human.component for human in human_labels)
    model_in_scope = Counter(label.component for label in model.labels.values())
    rows = []
    print("\npairing: component, human in scope, model in scope, paired, human only, model only", flush=True)
    for component in sorted(human_in_scope.keys() | model_in_scope.keys()):
        paired = len(pairs.get(component, []))
        counts = [human_in_scope[component], model_in_scope[component], paired, human_in_scope[component] - paired, model_in_scope[component] - paired]
        print(f"  {component}: " + ", ".join(f"{count:,}" for count in counts), flush=True)
        rows += [(component, "pairing", "", name, count) for name, count in zip(["human_in_scope", "model_in_scope", "paired", "human_only", "model_only"], counts)]

    documents = DocumentStore(args.documents) if args.documents else None
    for component, component_pairs in pairs.items():
        rows += summary_rows(component, component_pairs, model.evaluators[component])
        print_examples(component, component_pairs, args.examples, args.seed, reports, documents, human_banks)

    if args.baseline_labels or args.baseline_judgments:
        baseline_banks = NuggetBank.load_export_dir(args.baseline_banks) if args.baseline_banks else banks
        if args.baseline_judgments:
            _, baseline_labels = labels_from_judgments(args.baseline_judgments, baseline_banks)
        else:
            baseline_labels = labels_from_files(args.baseline_labels, "baseline")
        baseline = JudgeLabels.scoped(baseline_labels, baseline_banks, human_banks, reports, topics, dict(choice.split("=", 1) for choice in args.baseline_evaluator))
        if baseline.content_changed:
            print(f"baseline nugget_match left out on {len(baseline.content_changed)} topics whose human bank differs from the baseline banks in content: "
                  f"{' '.join(baseline.content_changed)}", flush=True)
        print(f"\nbaseline comparison: kappa(model) - kappa(baseline) on the items labelled by the human, the model and the baseline; "
              f"topic bootstrap, {args.resamples} resamples, seed {args.seed}", flush=True)
        for component, component_pairs in pairs.items():
            triples = [
                (human, model_label, baseline.labels[(human.component, *human.key)])
                for human, model_label in component_pairs if (human.component, *human.key) in baseline.labels
            ]
            if triples:
                rows += baseline_rows(component, triples, model.evaluators[component], baseline.evaluators[component], args.resamples, args.seed)
    if args.out:
        with open(f"{args.out}.agreement.tsv", "w", encoding="utf-8") as tsv:
            tsv.write("component\ttable\trow\tcolumn\tvalue\n")
            tsv.writelines("\t".join(map(str, row)) + "\n" for row in rows)
        print(f"\nwrote {args.out}.agreement.tsv", flush=True)


if __name__ == "__main__":
    main()
