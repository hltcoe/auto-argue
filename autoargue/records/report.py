import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sentence:
    text: str
    citations: tuple[str, ...]

    def __post_init__(self):
        if len(set(self.citations)) != len(self.citations):
            raise ValueError(f"sentence cites a document twice: {self.citations}")


@dataclass(frozen=True)
class Report:
    run_id: str
    topic_id: str
    sentences: tuple[Sentence, ...]

    @classmethod
    def from_run_record(cls, record: dict) -> "Report":
        return cls(
            run_id=record["metadata"]["run_id"],
            topic_id=record["metadata"]["topic_id"],
            sentences=tuple(Sentence(response["text"], tuple(response["citations"])) for response in record["responses"]),
        )

    @classmethod
    def load_run(cls, path: Path) -> list["Report"]:
        with open(path, encoding="utf-8") as lines:
            return [cls.from_run_record(json.loads(line)) for line in lines]

    @classmethod
    def load_runs(cls, paths: list[Path]) -> list["Report"]:
        return [report for path in paths for report in cls.load_run(path)]


@dataclass(frozen=True)
class Request:
    topic_id: str
    title: str
    background: str
    problem_statement: str

    FIELDS = ("title", "background", "problem_statement")

    def fields(self) -> dict[str, str]:
        return {field: getattr(self, field) for field in self.FIELDS}

    @classmethod
    def load_jsonl(cls, path: Path) -> dict[str, "Request"]:
        requests = {}
        with open(path, encoding="utf-8") as lines:
            for line in lines:
                record = json.loads(line)
                if record["topic_id"] in requests:
                    raise ValueError(f"{path}: topic {record['topic_id']} appears twice")
                requests[record["topic_id"]] = cls(record["topic_id"], **{field: record[field] for field in cls.FIELDS})
        return requests
