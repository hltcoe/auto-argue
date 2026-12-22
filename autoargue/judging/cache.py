import hashlib
import json
import sqlite3
from pathlib import Path


class LabelCache:
    def __init__(self, path: Path):
        # several judging processes may share one cache, so wait for a write lock instead of failing
        self.connection = sqlite3.connect(path, timeout=300)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS labels ("
            "component TEXT, evaluator TEXT, content_key TEXT, value INTEGER, probability REAL, raw TEXT, "
            "PRIMARY KEY (component, evaluator, content_key))"
        )
        self.connection.execute("CREATE TABLE IF NOT EXISTS prompts (component TEXT, evaluator TEXT, prompt_sha256 TEXT, PRIMARY KEY (component, evaluator))")

    @staticmethod
    def content_key(component: str, content: dict) -> str:
        return hashlib.sha256(json.dumps([component, content], ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def get(self, component: str, evaluator: str, keys: list[str]) -> dict[str, tuple[bool, float | None, str]]:
        found = {}
        for start in range(0, len(keys), 500):
            chunk = keys[start:start + 500]
            rows = self.connection.execute(
                f"SELECT content_key, value, probability, raw FROM labels "
                f"WHERE component = ? AND evaluator = ? AND content_key IN ({', '.join('?' * len(chunk))})",
                [component, evaluator, *chunk],
            )
            found |= {key: (bool(value), probability, raw) for key, value, probability, raw in rows}
        return found

    def put(self, component: str, evaluator: str, answers: dict[str, tuple[bool, float | None, str]]):
        with self.connection:
            self.connection.executemany(
                "INSERT OR IGNORE INTO labels VALUES (?, ?, ?, ?, ?, ?)",
                [(component, evaluator, key, value, probability, raw) for key, (value, probability, raw) in answers.items()],
            )

    def register_prompt(self, component: str, evaluator: str, prompt_sha256: str):
        with self.connection:
            self.connection.execute("INSERT OR IGNORE INTO prompts VALUES (?, ?, ?)", (component, evaluator, prompt_sha256))
        [(stored,)] = self.connection.execute("SELECT prompt_sha256 FROM prompts WHERE component = ? AND evaluator = ?", (component, evaluator)).fetchall()
        if stored != prompt_sha256:
            raise ValueError(f"prompt files for {component} under evaluator {evaluator!r} changed since this cache was written "
                             f"(prompt sha256 {stored[:12]} in the cache, {prompt_sha256[:12]} now); use a new version name")

    def count(self, evaluator_like: str) -> int:
        # labels whose evaluator matches an SQL LIKE pattern, e.g. "%prompt=v2%"
        [(count,)] = self.connection.execute("SELECT COUNT(*) FROM labels WHERE evaluator LIKE ?", (evaluator_like,)).fetchall()
        return count

    def close(self):
        self.connection.close()
