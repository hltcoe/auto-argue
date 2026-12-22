from collections.abc import Iterator
from dataclasses import dataclass

from autoargue.components.prompt import PromptedItem
from autoargue.records.bank import Answer, Nugget, NuggetBank
from autoargue.records.report import Report, Request

ELIGIBILITIES = ("reference_filter", "all_answers")


@dataclass(frozen=True)
class Item(PromptedItem):
    COMPONENT = "nugget_match"
    TEMPLATE_FIELDS = {
        "sentence": "sentence",
        "nugget_question": "question",
        "nugget_answer": "answer",
        "title": "title",
        "background": "background",
        "problem_statement": "problem_statement",
    }

    sentence: str
    question: str
    answer: str
    title: str | None = None
    background: str | None = None
    problem_statement: str | None = None
    # in no prompt; for classifiers: the topic picks a per-topic model, and the input format of one that reads context names the report
    # sentences one and two before this one ("" at the start of the report)
    topic_id: str | None = None
    previous_1: str = ""
    previous_2: str = ""


def eligible_answers(bank: NuggetBank, citations: tuple[str, ...], eligibility: str) -> list[tuple[Nugget, Answer]]:
    if eligibility not in ELIGIBILITIES:
        raise ValueError(f"eligibility must be one of {ELIGIBILITIES}, got {eligibility!r}")
    return [(nugget, answer) for nugget, answer in bank.answers() if eligibility == "all_answers" or set(answer.references) & set(citations)]


def previous_sentences(report: Report, index: int) -> dict[str, str]:
    return {f"previous_{back}": report.sentences[index - back].text if index >= back else "" for back in (1, 2)}


def units(report: Report, bank: NuggetBank, eligibility: str, request: Request | None) -> Iterator[tuple[tuple, Item]]:
    # one unit per (sentence, eligible answer); an uncited sentence has eligible answers only under all_answers. The request fields reach the cache key only through a prompt that names them
    fields = {} if request is None else request.fields()
    for index, sentence in enumerate(report.sentences):
        for nugget, answer in eligible_answers(bank, sentence.citations, eligibility):
            yield (report.run_id, report.topic_id, index, answer.answer_id), Item(
                sentence.text, nugget.question, answer.text, topic_id=report.topic_id, **previous_sentences(report, index), **fields)
