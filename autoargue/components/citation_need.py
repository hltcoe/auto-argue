from collections.abc import Iterator
from dataclasses import dataclass

from autoargue.components.prompt import PromptedItem
from autoargue.records.report import Report, Request


@dataclass(frozen=True)
class Item(PromptedItem):
    COMPONENT = "citation_need"
    TEMPLATE_FIELDS = {"sentence": "sentence", "title": "title", "background": "background", "problem_statement": "problem_statement"}

    sentence: str
    title: str | None = None
    background: str | None = None
    problem_statement: str | None = None


def units(report: Report, request: Request | None) -> Iterator[tuple[tuple, Item]]:
    # one unit per uncited sentence; the request fields reach the cache key only through a prompt that names them
    fields = {} if request is None else request.fields()
    for index, sentence in enumerate(report.sentences):
        if not sentence.citations:
            yield (report.run_id, report.topic_id, index), Item(sentence.text, **fields)
