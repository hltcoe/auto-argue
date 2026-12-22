import hashlib
import string
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path
from typing import ClassVar

PROMPTS = Path(__file__).parent / "prompts"
DEFAULT_VERSION = "v2"


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str

    @staticmethod
    def versions() -> list[str]:
        return sorted(path.name for path in PROMPTS.iterdir() if path.is_dir())

    @staticmethod
    def directory(version: str) -> Path:
        return PROMPTS / version

    @classmethod
    @cache
    def load(cls, component: str, version: str) -> "Prompt":
        directory = cls.directory(version)
        return cls(
            system=(directory / f"{component}.system.txt").read_text(encoding="utf-8").removesuffix("\n"),
            user=(directory / f"{component}.user.txt").read_text(encoding="utf-8").removesuffix("\n"),
        )

    @cached_property
    def sha256(self) -> str:
        return hashlib.sha256((self.system + "\x00" + self.user).encode()).hexdigest()

    @cached_property
    def fields(self) -> frozenset[str]:
        return frozenset(name for template in (self.system, self.user) for _, name, _, _ in string.Formatter().parse(template) if name is not None)

    def render(self, values: dict[str, str | None]) -> tuple[str, str]:
        lacking = sorted(name for name in self.fields if values.get(name) is None)
        if lacking:
            raise ValueError(f"the prompt names {lacking}, which the item does not have; it has {sorted(name for name, value in values.items() if value is not None)}")
        used = {name: values[name] for name in self.fields}
        return self.system.format(**used), self.user.format(**used)

    @staticmethod
    def parse(text: str) -> bool:
        answer = text.strip().upper()
        if answer not in ("YES", "NO"):
            raise ValueError(f"expected YES or NO, got {text!r}")
        return answer == "YES"


class PromptedItem:
    # base of each component's Item: TEMPLATE_FIELDS maps a template placeholder to the item field that fills it
    COMPONENT: ClassVar[str]
    TEMPLATE_FIELDS: ClassVar[dict[str, str]]

    def template_values(self) -> dict[str, str | None]:
        return {name: getattr(self, field) for name, field in self.TEMPLATE_FIELDS.items()}

    def prompt(self, version: str) -> tuple[str, str]:
        return Prompt.load(self.COMPONENT, version).render(self.template_values())

    def content(self, version: str) -> dict:
        # the fields the version's prompt names: what the answer depends on, so the cache key
        return {field: getattr(self, field) for name, field in self.TEMPLATE_FIELDS.items() if name in Prompt.load(self.COMPONENT, version).fields}
