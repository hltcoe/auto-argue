from collections.abc import Iterator
from dataclasses import dataclass

from autoargue.components.prompt import PromptedItem
from autoargue.records.documents import DocumentStore
from autoargue.records.label import Label
from autoargue.records.report import Report


@dataclass(frozen=True)
class Item(PromptedItem):
    COMPONENT = "attestation"
    TEMPLATE_FIELDS = {"sentence": "sentence", "document": "document"}

    sentence: str
    document: str


def document(title: str, text: str) -> str:
    return f"Title: {title}\n\nContent: {text}"


def document_texts(documents: DocumentStore, doc_ids: list[str]) -> dict[str, str]:
    # formatted text per doc id; a doc that is in no collection (text NULL in the store) or has empty text is left out, so units() decides it without a call
    stored = documents.get(doc_ids)
    never_looked_up = [doc_id for doc_id in doc_ids if doc_id not in stored]
    if never_looked_up:
        raise ValueError(f"{len(never_looked_up)} cited doc ids were never looked up for the document store, e.g. {never_looked_up[:5]}; "
                         f"top it up: python -m autoargue.records.documents COLLECTION... --runs RUN... --out STORE")
    return {doc_id: document(title, text) for doc_id, (title, text) in stored.items() if text is not None and text.strip()}


def units(report: Report, document_texts: dict[str, str]) -> Iterator[tuple[tuple, Item | bool]]:
    # one unit per (sentence, cited doc); a doc without text attests nothing: False without a backend call
    for index, sentence in enumerate(report.sentences):
        for doc_id in sentence.citations:
            yield (report.run_id, report.topic_id, index, doc_id), (Item(sentence.text, document_texts[doc_id]) if doc_id in document_texts else False)


def decided_without_document(label: Label) -> bool:
    # the False label units() gives a cited doc without text carries no raw answer; every backend answer carries raw (Backend.judge)
    return label.component == "attestation" and not label.value and label.raw is None
