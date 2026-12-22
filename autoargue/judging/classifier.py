import dataclasses
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from autoargue.judging.backend import Backend, Judgment, evaluator_name


def file_hashes(directory: Path) -> dict[str, str]:
    hashes = {}
    for path in sorted(Path(directory).iterdir()):
        if path.is_file():
            with open(path, "rb") as file:
                hashes[path.name] = hashlib.file_digest(file, "sha256").hexdigest()
    return hashes


@dataclass(frozen=True)
class TopicAdapter:
    adapter: str  # LoRA adapter directory, relative to the bundle directory
    adapter_sha256: dict[str, str]
    threshold: float


@dataclass(frozen=True)
class ClassifierManifest:
    # classifier.json of a bundle directory: how the model reads an item, where its weights are, what trained it.
    # Without `topics`, the model at `weights` judges every topic at `threshold`. With `topics`, each topic is
    # judged by its own LoRA adapter on that model at its own threshold, and other topics are refused.
    FILE: ClassVar[str] = "classifier.json"

    name: str
    component: str
    family: str  # a key of classifier_model.FAMILIES
    query: str  # format strings over the fields of the component's Item
    document: str
    max_length: int
    threshold: float | None
    dtype: str
    weights: str  # weights directory, relative to the bundle directory or absolute
    weights_sha256: dict[str, str]
    trained_on: tuple[tuple[str, str], ...]  # a record: the (run_id, topic_id) pairs whose human labels it was fitted on
    topics: dict[str, TopicAdapter] = field(default_factory=dict)

    def __post_init__(self):
        if self.dtype not in ("bfloat16", "float32"):
            raise ValueError(f"classifier dtype {self.dtype!r}; bfloat16 or float32")
        if (self.threshold is None) != bool(self.topics):
            raise ValueError(f"classifier {self.name}: one threshold for the model, or per-topic adapters with their own")

    @classmethod
    def load(cls, directory: Path) -> "ClassifierManifest":
        record = json.loads((Path(directory) / cls.FILE).read_text(encoding="utf-8"))
        record["trained_on"] = tuple(tuple(pair) for pair in record["trained_on"])
        record["topics"] = {topic: TopicAdapter(**entry) for topic, entry in record.get("topics", {}).items()}
        return cls(**record)

    @classmethod
    def claim(cls, directory: Path, arguments: dict):
        # for a training run about to write the bundle `directory`: it must not hold a finished bundle, and an unfinished training there
        # must have had the same arguments (the run resumes it)
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / cls.FILE).exists():
            raise FileExistsError(f"{directory} already holds a trained classifier; choose another directory")
        arguments = json.loads(json.dumps(arguments, default=str))
        recorded = directory / "arguments.json"
        if recorded.exists() and json.loads(recorded.read_text()) != arguments:
            raise RuntimeError(f"{directory} holds a training run with other arguments (see {recorded}); choose another directory")
        recorded.write_text(json.dumps(arguments, indent=1) + "\n")

    def record(self) -> dict:
        # the content of classifier.json; an all-topic bundle has no `topics` key (and so the hash it had before adapters existed)
        return {name: value for name, value in dataclasses.asdict(self).items() if name != "topics" or value}

    def save(self, directory: Path):
        # written whole or not at all: a classifier.json marks a finished bundle
        partial = Path(directory) / f"{self.FILE}.partial"
        partial.write_text(json.dumps(self.record(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        os.replace(partial, Path(directory) / self.FILE)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.record(), ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def pair(self, item) -> tuple[str, str]:
        return self.query.format_map(vars(item)), self.document.format_map(vars(item))

    def adapter_topic(self, item) -> str | None:
        # the topic whose adapter judges the item; None when the model itself does
        if not self.topics:
            return None
        if item.topic_id not in self.topics:
            raise KeyError(f"classifier {self.name} has no adapter for topic {item.topic_id}; it has {sorted(self.topics)}")
        return item.topic_id

    def checked_weights(self, bundle_dir: Path, topic: str | None = None) -> Path:
        # the model's weights directory, or a topic's adapter directory, once its files match the recorded hashes
        directory, expected = (self.weights, self.weights_sha256) if topic is None else (self.topics[topic].adapter, self.topics[topic].adapter_sha256)
        directory = Path(bundle_dir) / directory
        found = file_hashes(directory)
        if found != expected:
            changed = sorted(name for name in found.keys() | expected.keys() if found.get(name) != expected.get(name))
            raise ValueError(f"classifier {self.name}: files in {directory} differ from {self.FILE}: {changed}")
        return directory


class ClassifierBackend(Backend):
    # A trained classifier judges one component: YES iff P(YES) >= the threshold of the model or adapter that answered.
    # load_model(weights_dir) returns a classifier_model.PairClassifier; the default loads the bundle's family on the GPU.
    def __init__(self, bundle: Path, load_model=None):
        self.directory = self.bundle_directory(Path(bundle))
        self.manifest = ClassifierManifest.load(self.directory)
        self.load_model = load_model or self.load_on_gpu()
        self.model = None
        self.adapter_dirs = {}

    @staticmethod
    def bundle_directory(bundle: Path) -> Path:
        # a local bundle directory, or a Hugging Face repository "org/name[/subfolder]", downloaded into the Hugging Face cache
        if bundle.exists():
            return bundle
        if bundle.is_absolute() or len(bundle.parts) < 2:
            raise FileNotFoundError(f"classifier {bundle}: neither a bundle directory nor a Hugging Face repository org/name[/subfolder]")
        from huggingface_hub import snapshot_download  # imported only for a remote bundle: autoargue's core is numpy-only

        organization, name, *subfolder = bundle.parts
        return Path(snapshot_download(f"{organization}/{name}")).joinpath(*subfolder)

    def load_on_gpu(self):
        import torch  # torch, transformers and peft are imported only for a real model: autoargue's core is numpy-only

        from autoargue.judging.classifier_model import FAMILIES

        if not torch.cuda.is_available() or (self.manifest.dtype == "bfloat16" and not torch.cuda.is_bf16_supported()):
            raise RuntimeError(f"classifier {self.manifest.name} runs in {self.manifest.dtype} on a CUDA device; none is available")
        return lambda weights_dir: FAMILIES[self.manifest.family].load(weights_dir, self.manifest.max_length).to("cuda")

    def check_component(self, component: str):
        if component != self.manifest.component:
            raise ValueError(f"classifier {self.manifest.name} judges {self.manifest.component}, not {component}")

    def evaluator(self, component: str) -> str:
        self.check_component(component)
        return evaluator_name("classifier", self.manifest.name, threshold=self.manifest.threshold, max_length=self.manifest.max_length, dtype=self.manifest.dtype)

    def content(self, component: str, item) -> dict:
        # the model's exact input, plus the topic when the topic picks the adapter; other item fields do not split the cache
        query, document = self.manifest.pair(item)
        topic = self.manifest.adapter_topic(item)
        return {"query": query, "document": document} | ({} if topic is None else {"topic": topic})

    def prompt_hash(self, component: str) -> str:
        # the manifest holds the weight hashes and thresholds, so the cache refuses a retrained bundle under an old name
        return self.manifest.sha256

    def judge(self, component: str, items: list) -> list[Judgment]:
        self.check_component(component)
        indices_by_topic = {}
        for index, item in enumerate(items):
            indices_by_topic.setdefault(self.manifest.adapter_topic(item), []).append(index)
        if self.model is None:
            self.model = self.load_model(self.manifest.checked_weights(self.directory))
        judgments = [None] * len(items)
        for topic, indices in indices_by_topic.items():
            threshold = self.manifest.threshold
            if topic is not None:
                if topic not in self.adapter_dirs:
                    self.adapter_dirs[topic] = self.manifest.checked_weights(self.directory, topic)
                self.model.use_adapter(topic, self.adapter_dirs[topic])
                threshold = self.manifest.topics[topic].threshold
            probabilities = self.model.probabilities([self.manifest.pair(items[index]) for index in indices], self.manifest.dtype)
            for index, probability in zip(indices, probabilities):
                judgments[index] = Judgment(bool(probability >= threshold), float(probability), f"p={probability:.6f}")
        return judgments
