import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

KEY_FIELDS = {
    "doc_relevance": ("topic_id", "doc_id"),
    "attestation": ("run_id", "topic_id", "sentence_index", "doc_id"),
    "citation_need": ("run_id", "topic_id", "sentence_index"),
    "first_instance": ("run_id", "topic_id", "sentence_index"),
    "nugget_match": ("run_id", "topic_id", "sentence_index", "answer_id"),
}


@dataclass(frozen=True, kw_only=True)
class Label:
    component: str
    run_id: str | None = None
    topic_id: str
    sentence_index: int | None = None
    doc_id: str | None = None
    answer_id: str | None = None
    value: bool
    probability: float | None = None
    raw: str | None = None
    evaluator: str

    def __post_init__(self):
        if self.component not in KEY_FIELDS:
            raise ValueError(f"unknown component {self.component!r}; one of {list(KEY_FIELDS)}")
        present = tuple(field for field in ("run_id", "topic_id", "sentence_index", "doc_id", "answer_id") if getattr(self, field) is not None)
        if present != KEY_FIELDS[self.component]:
            raise ValueError(f"{self.component!r} label must be keyed by exactly {KEY_FIELDS[self.component]}, got {present}")
        if self.sentence_index is not None and self.sentence_index < 0:
            raise ValueError(f"{self.component!r} label has a negative sentence_index {self.sentence_index}")
        if not isinstance(self.value, bool):
            raise ValueError(f"{self.component!r} label value must be a bool, got {self.value!r}")

    @property
    def key(self) -> tuple:
        return tuple(getattr(self, field) for field in KEY_FIELDS[self.component])

    @classmethod
    def from_key(cls, component: str, key: tuple, value: bool, evaluator: str, probability: float | None = None, raw: str | None = None) -> "Label":
        if len(key) != len(KEY_FIELDS[component]):
            raise ValueError(f"{component!r} label must be keyed by exactly {KEY_FIELDS[component]}, got {key}")
        return cls(component=component, **dict(zip(KEY_FIELDS[component], key)), value=value, probability=probability, raw=raw, evaluator=evaluator)

    @classmethod
    def load_jsonl(cls, path: Path) -> list["Label"]:
        with open(path, encoding="utf-8") as lines:
            return [cls(**json.loads(line)) for line in lines]

    @classmethod
    def save_jsonl(cls, labels: list["Label"], path: Path):
        with open(path, "w", encoding="utf-8") as jsonl:
            for label in labels:
                jsonl.write(json.dumps(dataclasses.asdict(label), ensure_ascii=False) + "\n")
