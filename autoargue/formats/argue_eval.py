import json
from collections import defaultdict
from functools import partial
from pathlib import Path

from autoargue.records.bank import NuggetBank
from autoargue.records.label import Label
from autoargue.records.report import Report


def read_judgments(path: Path, banks: dict[str, NuggetBank]) -> tuple[list[Report], list[Label]]:
    reports, labels = [], []
    for line in open(path, encoding="utf-8"):
        judged = json.loads(line)
        report = Report.from_run_record(judged["report"])
        run_id, topic_id = report.run_id, report.topic_id
        where = f"{path}: run {run_id} topic {topic_id}"
        judged_sentences = judged["sentence_judgments"]
        if [(sentence.text, set(sentence.citations)) for sentence in report.sentences] != [
            (sentence["text"], {citation["doc_id"] for citation in sentence["citations"]}) for sentence in judged_sentences
        ]:
            raise ValueError(f"{where}: sentence_judgments differ from the report's responses")
        if topic_id not in banks:
            raise ValueError(f"{where}: no nugget bank for the topic")
        reports.append(report)

        answer_ids = defaultdict(list)
        for nugget, answer in banks[topic_id].answers():
            answer_ids[nugget.question, answer.text].append(answer.answer_id)

        doc_relevance = {}
        for sentence_index, judged_sentence in enumerate(judged_sentences):
            sentence_label = partial(Label, run_id=run_id, topic_id=topic_id, sentence_index=sentence_index)
            matched_answers = {}
            for judgment in judged_sentence["judgments"]:
                response, evaluator = judgment["response"], judgment["evaluator"]
                match judgment["judgment_type_id"]:
                    case "CITED_DOCUMENT_RELEVANCE":
                        if doc_relevance.setdefault(response["doc_id"], (response["is_relevant"], evaluator))[0] != response["is_relevant"]:
                            raise ValueError(f"{where}: conflicting relevance for {response['doc_id']}")
                    case "SENTENCE_ATTESTED":
                        doc_id = judgment["provenance"]["doc_id"]
                        labels.append(sentence_label(component="attestation", doc_id=doc_id, value=response["is_attested"], evaluator=evaluator))
                    case "SENTENCE_ANSWERS_QUESTION":
                        for matched in response["matched_nuggets"]:
                            for answer in matched["matched_answer"]:
                                if (matched["question_text"], answer) not in answer_ids:
                                    raise ValueError(f"{where}: matched answer {answer!r} to {matched['question_text']!r} is not in the bank")
                                for answer_id in answer_ids[matched["question_text"], answer]:
                                    matched_answers.setdefault(answer_id, evaluator)
                    case "REQUIRES_CITATION":
                        labels.append(sentence_label(component="citation_need", value=response["requires_citation"], evaluator=evaluator))
                    case "FIRST_INSTANCE":
                        labels.append(sentence_label(component="first_instance", value=response["is_first_instance"], evaluator=evaluator))
                    case unknown:
                        raise ValueError(f"{where}: unknown judgment type {unknown}")
            labels += [
                sentence_label(component="nugget_match", answer_id=answer_id, value=True, evaluator=evaluator)
                for answer_id, evaluator in matched_answers.items()
            ]
        labels += [
            Label(component="doc_relevance", topic_id=topic_id, doc_id=doc_id, value=value, evaluator=evaluator)
            for doc_id, (value, evaluator) in doc_relevance.items()
        ]
    return reports, labels


def legacy_judgment(judgment_type: str, response: dict, evaluator: str, doc_id: str | None = None, sentence: str | None = None) -> dict:
    return {
        "judgment_type_id": judgment_type,
        "response": {"judgment_type_id": judgment_type, **response},
        "evaluator": evaluator,
        "provenance": {"doc_id": doc_id, "sentence": sentence, "run_id": None, "sent_id": None},
    }


def write_judgments(path: Path, reports: list[Report], labels: list[Label], banks: dict[str, NuggetBank]):
    labels_at = {}
    for label in labels:
        key = (label.component, *label.key)
        if labels_at.setdefault(key, label) != label:
            raise ValueError(f"two different labels for {key}: {labels_at[key]} and {label}")
    nugget_matches = defaultdict(list)
    for label in labels_at.values():
        if label.component == "nugget_match":
            nugget_matches[label.run_id, label.topic_id, label.sentence_index].append(label)

    with open(path, "w", encoding="utf-8") as jsonl:
        for report in reports:
            run_id, topic_id = report.run_id, report.topic_id
            answers = {answer.answer_id: (nugget.question, answer) for nugget, answer in banks[topic_id].answers()}
            sentence_judgments = []
            for index, sentence in enumerate(report.sentences):
                judgments = []
                relevant_docs = []
                for doc_id in sentence.citations:
                    relevance = labels_at.get(("doc_relevance", topic_id, doc_id))
                    if relevance is not None:
                        response = {"doc_id": doc_id, "is_relevant": relevance.value}
                        judgments.append(legacy_judgment("CITED_DOCUMENT_RELEVANCE", response, relevance.evaluator, doc_id=doc_id))
                        relevant_docs += [doc_id] if relevance.value else []

                matches = nugget_matches[run_id, topic_id, index]
                if matches:
                    evaluators = {label.evaluator for label in matches}
                    if len(evaluators) > 1:
                        raise ValueError(f"run {run_id} topic {topic_id} sentence {index}: nugget_match labels from several evaluators {sorted(evaluators)}")
                    [evaluator] = evaluators
                    matched = [answers[label.answer_id] for label in matches if label.value]
                    placements = {doc_id: {(question, answer.text) for question, answer in matched if doc_id in answer.references} for doc_id in relevant_docs}
                    # under all_answers a match can lack a relevant citation among its references; those go on one judgment without a doc
                    unattributable = {(question, answer.text) for question, answer in matched} - set().union(*placements.values())
                    if unattributable:
                        placements[None] = unattributable
                    for doc_id, pairs in placements.items():
                        texts_by_question = defaultdict(list)
                        for question, text in sorted(pairs):
                            texts_by_question[question].append(text)
                        matched_nuggets = [
                            {"question_text": question, "matched_answer": texts, "importance": None} for question, texts in texts_by_question.items()
                        ]
                        judgments.append(legacy_judgment("SENTENCE_ANSWERS_QUESTION", {"matched_nuggets": matched_nuggets}, evaluator, doc_id=doc_id))

                for doc_id in sentence.citations:
                    attested = labels_at.get(("attestation", run_id, topic_id, index, doc_id))
                    if attested is not None:
                        judgments.append(legacy_judgment("SENTENCE_ATTESTED", {"is_attested": attested.value}, attested.evaluator, doc_id=doc_id))
                needs_citation = labels_at.get(("citation_need", run_id, topic_id, index))
                if needs_citation is not None:
                    response = {"requires_citation": needs_citation.value}
                    judgments.append(legacy_judgment("REQUIRES_CITATION", response, needs_citation.evaluator, sentence=sentence.text))
                first = labels_at.get(("first_instance", run_id, topic_id, index))
                if first is not None:
                    response = {"is_first_instance": first.value, "num_previous_sentences": index}
                    judgments.append(legacy_judgment("FIRST_INSTANCE", response, first.evaluator, sentence=sentence.text))
                citations = [{"doc_id": doc_id} for doc_id in sentence.citations]
                sentence_judgments.append({"segment_type": "sentence", "text": sentence.text, "citations": citations, "judgments": judgments})

            record = {
                "report": {
                    "metadata": {"topic_id": topic_id, "run_id": run_id, "collection_ids": [], "team_id": "unknown"},
                    "responses": [{"text": sentence.text, "citations": dict.fromkeys(sentence.citations)} for sentence in report.sentences],
                    "references": [],
                },
                "sentence_judgments": sentence_judgments,
                "citation_judgments": [],
            }
            jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
