import argparse
import gzip
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from autoargue.records.bank import Answer, Nugget, NuggetBank
from autoargue.records.label import Label
from autoargue.records.report import Report, Sentence

COLUMNS = {
    "topics": ["id", "topic_id"],
    "task_assignments": ["topic_fk", "phase", "status"],
    "high_level_questions": ["id", "topic_fk", "order_index"],
    "nuggets": ["id", "topic_fk", "high_level_question_fk", "question", "aggregator_type", "order_index"],
    "nugget_answers": ["id", "nugget_fk", "answer_text"],
    "nugget_answer_snippets": ["nugget_answer_fk", "snippet_fk"],
    "snippets": ["id", "document_fk"],
    "documents": ["id", "doc_id"],
    "rag_runs": ["id", "topic_fk", "run_id"],
    "rag_sentences": ["id", "rag_run_fk", "sentence_index", "text"],
    "rag_citations": ["rag_sentence_fk", "doc_id"],
    "citation_groundings": ["rag_sentence_fk", "doc_id", "support_level"],
    "nugget_links": ["rag_sentence_fk", "annotator_fk", "link_type", "nugget_answer_fk", "nugget_fk", "high_level_question_fk"],
}
COPY_ESCAPES = {"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t", "v": "\v", "\\": "\\"}
SENTENCE_FLAGS = ("other_relevant_question", "no_citation_needed", "other_irrelevant_information")
STATEMENTS = ("nugget_answer", "other_relevant_answer", *SENTENCE_FLAGS)
# The raw text of a human nugget_match label says how the annotator resolved the answer's nugget on the sentence: "linked" (this answer is
# linked, the YES label), else, joined by "+": "sibling" (another answer of the nugget is linked), "other_answer" (the sentence answers the
# question with an answer not in the bank), "nugget_na" (the nugget is not applicable), "hlq_na" (its high-level question is not applicable)
RESOLUTIONS = {"other_relevant_answer": "other_answer", "nugget_not_applicable": "nugget_na", "hlq_not_applicable": "hlq_na"}


@dataclass
class ArgueDump:
    tables: dict[str, list[dict[str, str | None]]]

    @classmethod
    def read(cls, path: Path) -> "ArgueDump":
        tables = {table: [] for table in COLUMNS}
        table = None
        with gzip.open(path, "rt", encoding="utf-8") as lines:
            for line in lines:
                if table is None:
                    name = line.split(" ", 2)[1].removeprefix("public.") if line.startswith("COPY public.") else None
                    if name in COLUMNS:
                        columns = [column.strip().strip('"') for column in line[line.index("(") + 1:line.index(")")].split(",")]
                        wanted = [(column, columns.index(column)) for column in COLUMNS[name]]
                        table = name
                    continue
                if line == "\\.\n":
                    table = None
                    continue
                values = line.rstrip("\n").split("\t")
                tables[table].append({
                    column: None if values[index] == r"\N" else re.sub(r"\\(.)", lambda match: COPY_ESCAPES.get(match.group(1), match.group(1)), values[index])
                    for column, index in wanted
                })
        missing = [table for table, rows in tables.items() if not rows]
        if missing:
            raise ValueError(f"{path}: no rows for tables {missing}")
        return cls(tables)

    def topic_ids(self) -> dict[str, str]:
        return {row["id"]: row["topic_id"] for row in self.tables["topics"] if not row["topic_id"].startswith("toy-")}

    def approved_topic_fks(self) -> set[str]:
        # a topic's nugget bank is approved once its Phase 2 assignment is done
        return {row["topic_fk"] for row in self.tables["task_assignments"] if row["phase"] == "2" and row["status"] == "done"} & self.topic_ids().keys()

    def approved_boards(self) -> dict[str, list[tuple[str, dict, list[tuple[str, dict]]]]]:
        # per topic, the approved board in bank order: (question id n<i>, nugget row, [(answer id n<i>a<j>, answer row), ...])
        topic_ids = self.topic_ids()
        approved = self.approved_topic_fks()
        question_rank = {row["id"]: (int(row["order_index"]), int(row["id"])) for row in self.tables["high_level_questions"]}
        answers = defaultdict(list)
        for row in self.tables["nugget_answers"]:
            answers[row["nugget_fk"]].append(row)
        boards = defaultdict(list)
        nuggets = [row for row in self.tables["nuggets"] if row["topic_fk"] in approved and row["high_level_question_fk"] is not None]
        for row in sorted(nuggets, key=lambda row: (question_rank[row["high_level_question_fk"]], int(row["order_index"]), int(row["id"]))):
            board = boards[topic_ids[row["topic_fk"]]]
            question_id = f"n{len(board)}"
            board.append((question_id, row, [
                (f"{question_id}a{j}", answer) for j, answer in enumerate(sorted(answers[row["id"]], key=lambda answer: int(answer["id"])))
            ]))
        return dict(boards)

    def banks(self) -> dict[str, NuggetBank]:
        doc_ids = {row["id"]: row["doc_id"] for row in self.tables["documents"]}
        snippet_docs = {row["id"]: doc_ids[row["document_fk"]] for row in self.tables["snippets"]}
        references = defaultdict(set)
        for row in self.tables["nugget_answer_snippets"]:
            references[row["nugget_answer_fk"]].add(snippet_docs[row["snippet_fk"]])
        return {
            topic_id: NuggetBank(topic_id, tuple(
                Nugget(question_id, nugget["question"], nugget["aggregator_type"], None, tuple(
                    Answer(answer_id, answer["answer_text"], tuple(sorted(references[answer["id"]]))) for answer_id, answer in answers
                ))
                for question_id, nugget, answers in board
            ))
            for topic_id, board in self.approved_boards().items()
        }

    def completeness(self) -> dict[str, dict[str, int | bool]]:
        topic_ids = self.topic_ids()
        approved = {topic_ids[topic_fk] for topic_fk in self.approved_topic_fks()}
        # every topic with a Phase 2, 3 or 4 assignment gets a row
        counts = defaultdict(Counter)
        for row in self.tables["task_assignments"]:
            if row["topic_fk"] in topic_ids and row["phase"] in ("2", "3", "4"):
                counts[topic_ids[row["topic_fk"]]][f"p{row['phase']}_assignments"] += 1
                counts[topic_ids[row["topic_fk"]]][f"p{row['phase']}_done"] += row["status"] == "done"
        return {
            topic_id: {
                "p2_approved": topic_id in approved,
                "p3_done": count["p3_done"],
                "p3_assignments": count["p3_assignments"],
                "p4_done": count["p4_done"],
                "p4_assignments": count["p4_assignments"],
                "complete": topic_id in approved and count["p3_assignments"] > 0 and count["p4_assignments"] > 0
                and count["p3_done"] == count["p3_assignments"] and count["p4_done"] == count["p4_assignments"],
            }
            for topic_id, count in sorted(counts.items())
        }

    def labels(self, reports: dict[tuple[str, str], Report]) -> tuple[list[Label], Counter, dict[str, Counter]]:
        # human labels, Phase 4 link counts, and per-topic gaps (cited pairs without a Phase 3 level, sentences not done in Phase 4)
        sentences = self.aligned_sentences(reports)
        phase3, levels = self.attestation_labels(sentences)
        phase4, counts, gaps = self.phase4_labels(sentences, levels)
        return phase3 + phase4, counts, gaps

    def aligned_sentences(self, reports: dict[tuple[str, str], Report]) -> dict[str, tuple[str, str, int, Sentence]]:
        # the dump's sentences by row id as (run id, topic id, sentence index, the run file's sentence); a dump that differs from the run files raises
        topic_ids = self.topic_ids()
        runs = {row["id"]: (row["run_id"], topic_ids[row["topic_fk"]]) for row in self.tables["rag_runs"] if row["topic_fk"] in topic_ids}
        citations = defaultdict(set)
        for row in self.tables["rag_citations"]:
            citations[row["rag_sentence_fk"]].add(row["doc_id"])
        sentences = {}
        sentence_counts = Counter()
        for row in self.tables["rag_sentences"]:
            if row["rag_run_fk"] not in runs:
                continue
            run_id, topic_id = runs[row["rag_run_fk"]]
            index = int(row["sentence_index"])
            where = f"run {run_id} topic {topic_id} sentence {index}"
            if (run_id, topic_id) not in reports:
                raise ValueError(f"{where}: the report is not in the given run files")
            report = reports[run_id, topic_id]
            if index >= len(report.sentences) or report.sentences[index].text != row["text"]:
                raise ValueError(f"{where}: the dump's text differs from the run file's")
            if set(report.sentences[index].citations) != citations[row["id"]]:
                raise ValueError(f"{where}: the dump's citations differ from the run file's")
            sentences[row["id"]] = (run_id, topic_id, index, report.sentences[index])
            sentence_counts[run_id, topic_id] += 1
        for (run_id, topic_id), count in sentence_counts.items():
            if count != len(reports[run_id, topic_id].sentences):
                raise ValueError(f"run {run_id} topic {topic_id}: the dump has {count} sentences, the run file {len(reports[run_id, topic_id].sentences)}")
        return sentences

    def attestation_labels(self, sentences: dict[str, tuple[str, str, int, Sentence]]) -> tuple[list[Label], dict[tuple[str, str], str]]:
        # Phase 3: one label per (sentence, doc) with a support level, fully_supported = True; also returns the levels by (sentence row id, doc id)
        labels = []
        levels = {}
        for row in self.tables["citation_groundings"]:
            if row["rag_sentence_fk"] not in sentences:
                continue
            key = (row["rag_sentence_fk"], row["doc_id"])
            if levels.setdefault(key, row["support_level"]) != row["support_level"]:
                raise ValueError(f"two different Phase 3 levels for sentence {sentences[key[0]][:3]} doc {key[1]}: {levels[key]} and {row['support_level']}")
        for (sentence_fk, doc_id), level in levels.items():
            run_id, topic_id, index, _ = sentences[sentence_fk]
            labels.append(Label(component="attestation", run_id=run_id, topic_id=topic_id, sentence_index=index, doc_id=doc_id,
                                value=level == "fully_supported", raw=level, evaluator="human:phase3"))
        return labels, levels

    def phase4_labels(self, sentences: dict[str, tuple[str, str, int, Sentence]], levels: dict[tuple[str, str], str]) -> tuple[list[Label], Counter, dict[str, Counter]]:
        # Phase 4, on sentences whose links are done: nugget_match against every answer of the bank, cited or not, and citation_need on uncited ones
        boards = self.approved_boards()
        answer_ids, nugget_of_answer, nuggets_of_question, bank_nuggets, topic_answers = {}, {}, defaultdict(set), defaultdict(set), defaultdict(list)
        for topic_id, board in boards.items():
            for _, nugget, answers in board:
                bank_nuggets[topic_id].add(nugget["id"])
                nuggets_of_question[nugget["high_level_question_fk"]].add(nugget["id"])
                for answer_id, answer in answers:
                    answer_ids[answer["id"]] = answer_id
                    nugget_of_answer[answer["id"]] = nugget["id"]
                    topic_answers[topic_id].append((answer_id, nugget["id"]))
        labels = []
        links = defaultdict(list)
        for row in self.tables["nugget_links"]:
            if row["rag_sentence_fk"] in sentences:
                links[row["rag_sentence_fk"]].append(row)
        counts = Counter()
        gaps = defaultdict(Counter)
        for sentence_fk, (run_id, topic_id, index, sentence) in sentences.items():
            where = f"run {run_id} topic {topic_id} sentence {index}"
            gaps[topic_id]["cited pairs without a Phase 3 level"] += sum((sentence_fk, doc_id) not in levels for doc_id in sentence.citations)
            sentence_links = links[sentence_fk]
            if topic_id not in boards:
                if sentence_links:
                    counts[f"links skipped on topic {topic_id}, whose bank is not approved"] += len(sentence_links)
                gaps[topic_id]["sentences not done"] += 1
                continue
            if len({link["annotator_fk"] for link in sentence_links}) > 1:
                raise ValueError(f"{where}: Phase 4 links from more than one annotator")
            link_types = Counter(link["link_type"] for link in sentence_links)
            counts.update(link_types)
            resolutions = defaultdict(set)  # nugget row id -> how the annotator resolved it on this sentence (RESOLUTIONS)
            for link in sentence_links:
                if link["link_type"] == "nugget_answer":
                    if link["nugget_answer_fk"] not in nugget_of_answer:
                        raise ValueError(f"{where}: a nugget_answer link targets answer row {link['nugget_answer_fk']}, which is not on the topic's approved board")
                    resolutions[nugget_of_answer[link["nugget_answer_fk"]]].add("linked")
                elif link["link_type"] in RESOLUTIONS:
                    nuggets = nuggets_of_question[link["high_level_question_fk"]] if link["link_type"] == "hlq_not_applicable" else {link["nugget_fk"]}
                    for nugget_fk in nuggets:
                        resolutions[nugget_fk].add(RESOLUTIONS[link["link_type"]])
            done = any(link_types[statement] for statement in STATEMENTS) and resolutions.keys() >= bank_nuggets[topic_id]
            counts["sentences done" if done else "sentences not done"] += 1
            gaps[topic_id]["sentences not done"] += not done
            if not done:
                counts["nugget_answer links on sentences that are not done (no label)"] += link_types["nugget_answer"]
                continue
            position = {"run_id": run_id, "topic_id": topic_id, "sentence_index": index}
            linked = {answer_ids[link["nugget_answer_fk"]] for link in sentence_links if link["link_type"] == "nugget_answer"}
            labels += [
                Label(component="nugget_match", **position, answer_id=answer_id, value=answer_id in linked, evaluator="human:phase4",
                      raw="linked" if answer_id in linked else "+".join(sorted("sibling" if way == "linked" else way for way in resolutions[nugget_fk])))
                for answer_id, nugget_fk in topic_answers[topic_id]
            ]
            if not sentence.citations:
                flagged = link_types["no_citation_needed"] > 0
                raw = "no_citation_needed" if flagged else "+".join(sorted(statement for statement in STATEMENTS if link_types[statement]))
                labels.append(Label(component="citation_need", **position, value=not flagged, raw=raw, evaluator="human:phase4"))
        return labels, counts, gaps


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(prog="python -m autoargue.formats.argue_dump", description="Human labels and approved nugget banks from an ARGUE dump.")
    parser.add_argument("dump", type=Path, help="plain pg_dump of the ARGUE annotation database (.sql.gz)")
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="report-generation run files; the dump's sentences are checked against them")
    parser.add_argument("--out", required=True, help="writes OUT.labels.jsonl, OUT.banks/<topic>.json and OUT.completeness.tsv")
    args = parser.parse_args(argv)

    dump = ArgueDump.read(args.dump)
    reports = {(report.run_id, report.topic_id): report for report in Report.load_runs(args.runs)}
    banks = dump.banks()
    labels, counts, gaps = dump.labels(reports)
    Path(f"{args.out}.banks").mkdir(parents=True, exist_ok=True)
    for topic_id, bank in banks.items():
        bank.save_export(Path(f"{args.out}.banks") / f"{topic_id}.json")
    Label.save_jsonl(labels, f"{args.out}.labels.jsonl")
    completeness = dump.completeness()
    columns = ["p2_approved", "p3_done", "p3_assignments", "p4_done", "p4_assignments", "complete"]
    gap_columns = {"cited_pairs_without_phase3_level": "cited pairs without a Phase 3 level", "sentences_not_done": "sentences not done"}
    with open(f"{args.out}.completeness.tsv", "w", encoding="utf-8") as tsv:
        tsv.write("\t".join(["topic_id", *columns, *gap_columns]) + "\n")
        tsv.writelines(
            "\t".join([topic_id, *(str(row[column]) for column in columns), *(str(gaps[topic_id][gap]) for gap in gap_columns.values())]) + "\n"
            for topic_id, row in completeness.items()
        )

    print(f"{len(banks)} approved banks written to {args.out}.banks/", flush=True)
    for (component, value), count in sorted(Counter((label.component, label.value) for label in labels).items()):
        print(f"{component} {'YES' if value else 'NO'}: {count} labels", flush=True)
    print("attestation levels:", dict(sorted(Counter(label.raw for label in labels if label.component == "attestation").items())), flush=True)
    for name, count in sorted(counts.items()):
        print(f"Phase 4 {name}: {count}", flush=True)
    complete = [topic_id for topic_id, row in completeness.items() if row["complete"]]
    print(f"{len(complete)} complete topics (bank approved, every Phase 3 and Phase 4 assignment done): {' '.join(complete)}", flush=True)
    for topic_id, row in completeness.items():
        print(f"  {topic_id}: P2 approved {row['p2_approved']}, P3 {row['p3_done']}/{row['p3_assignments']} done, "
              f"P4 {row['p4_done']}/{row['p4_assignments']} done{', complete' if row['complete'] else ''}; "
              f"{gaps[topic_id]['cited pairs without a Phase 3 level']} cited pairs without a Phase 3 level, "
              f"{gaps[topic_id]['sentences not done']} sentences not done in Phase 4", flush=True)
    print(f"wrote {len(labels)} labels to {args.out}.labels.jsonl", flush=True)


if __name__ == "__main__":
    main()
