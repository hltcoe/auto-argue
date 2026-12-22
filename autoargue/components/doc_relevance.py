from autoargue.records.bank import NuggetBank
from autoargue.records.label import Label
from autoargue.records.report import Report

EVALUATOR = "bank-references"


def relevant_doc_ids(bank: NuggetBank) -> set[str]:
    return {doc_id for _, answer in bank.answers() for doc_id in answer.references}


def labels(reports: list[Report], banks: dict[str, NuggetBank]) -> list[Label]:
    # one label per (topic, cited doc), in citation order: relevant iff an answer of the topic's bank references the doc; no backend
    relevant = {topic_id: relevant_doc_ids(banks[topic_id]) for topic_id in {report.topic_id for report in reports}}
    cited = dict.fromkeys((report.topic_id, doc_id) for report in reports for sentence in report.sentences for doc_id in sentence.citations)
    return [Label.from_key("doc_relevance", (topic_id, doc_id), doc_id in relevant[topic_id], EVALUATOR) for topic_id, doc_id in cited]
