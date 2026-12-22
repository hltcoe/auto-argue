from collections.abc import Iterator
from dataclasses import dataclass

from autoargue.components.prompt import PromptedItem
from autoargue.records.report import Report


@dataclass(frozen=True)
class Item(PromptedItem):
    COMPONENT = "first_instance"
    TEMPLATE_FIELDS = {"sentence": "sentence", "previous_sentences": "previous_sentences"}

    sentence: str
    previous_sentences: tuple[str, ...]

    def template_values(self) -> dict[str, str | None]:
        return super().template_values() | {"previous_sentences": "\n".join(self.previous_sentences)}


def units(report: Report, needs_citation: dict[tuple, bool]) -> Iterator[tuple[tuple, Item | bool]]:
    # needs_citation: the citation_need label value per sentence key; every uncited sentence must have one (KeyError otherwise).
    # One unit per uncited sentence that needs a citation; the report's first sentence is a first instance without a backend call
    for index, sentence in enumerate(report.sentences):
        key = (report.run_id, report.topic_id, index)
        if not sentence.citations and needs_citation[key]:
            yield key, (True if index == 0 else Item(sentence.text, tuple(previous.text for previous in report.sentences[:index])))
