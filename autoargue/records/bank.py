import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Answer:
    answer_id: str
    text: str
    references: tuple[str, ...]


@dataclass(frozen=True)
class Nugget:
    question_id: str
    question: str
    aggregator: str
    importance: str | None
    answers: tuple[Answer, ...]


@dataclass(frozen=True)
class NuggetBank:
    topic_id: str
    nuggets: tuple[Nugget, ...]

    def __post_init__(self):
        for nugget in self.nuggets:
            if nugget.aggregator not in ("AND", "OR"):
                raise ValueError(f"topic {self.topic_id} nugget {nugget.question_id}: aggregator must be AND or OR, got {nugget.aggregator!r}")
            if not nugget.answers:
                raise ValueError(f"topic {self.topic_id} nugget {nugget.question_id} has no answers")

    @classmethod
    def load_export(cls, path: Path) -> "NuggetBank":
        export = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            topic_id=export["metadata"]["topic_id"],
            nuggets=tuple(
                Nugget(
                    question_id=f"n{i}",
                    question=nugget["question"],
                    aggregator=nugget["aggregator_type"],
                    importance=nugget.get("importance"),
                    answers=tuple(
                        Answer(answer_id=f"n{i}a{j}", text=answer["answer"], references=tuple(answer["references"]))
                        for j, answer in enumerate(nugget["answers"])
                    ),
                )
                for i, nugget in enumerate(export["nugget_bank"])
            ),
        )

    def answers(self) -> Iterator[tuple[Nugget, Answer]]:
        return ((nugget, answer) for nugget in self.nuggets for answer in nugget.answers)

    def answer(self, answer_id: str) -> tuple[Nugget, Answer]:
        found = next(((nugget, answer) for nugget, answer in self.answers() if answer.answer_id == answer_id), None)
        if found is None:
            raise KeyError(f"topic {self.topic_id} has no answer {answer_id!r}")
        return found

    def without_references(self) -> "NuggetBank":
        return NuggetBank(self.topic_id, tuple(
            Nugget(nugget.question_id, nugget.question, nugget.aggregator, nugget.importance, tuple(Answer(answer.answer_id, answer.text, ()) for answer in nugget.answers))
            for nugget in self.nuggets
        ))

    def save_export(self, path: Path):
        export = {
            "metadata": {"topic_id": self.topic_id},
            "nugget_bank": [
                {
                    "question": nugget.question,
                    "aggregator_type": nugget.aggregator,
                    **({"importance": nugget.importance} if nugget.importance is not None else {}),
                    "answers": [{"answer": answer.text, "references": list(answer.references)} for answer in nugget.answers],
                }
                for nugget in self.nuggets
            ],
        }
        Path(path).write_text(json.dumps(export, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_export_dir(cls, directory: Path) -> dict[str, "NuggetBank"]:
        banks = {}
        for path in sorted(Path(directory).glob("*.json")):
            bank = cls.load_export(path)
            if bank.topic_id in banks:
                raise ValueError(f"{path}: topic {bank.topic_id} is already loaded from another file")
            banks[bank.topic_id] = bank
        if not banks:
            raise ValueError(f"no *.json nugget banks in {directory}")
        return banks
