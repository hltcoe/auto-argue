import copy
import dataclasses
import json
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from transformers import HfArgumentParser, TrainingArguments, set_seed

from autoargue.judging.classifier import ClassifierManifest, TopicAdapter, file_hashes
from autoargue.judging.classifier_model import FAMILIES
from autoargue.tuning.classifier_trainer import PairClassifierTrainer
from autoargue.tuning.threshold import binary_metrics, max_f1_threshold
from autoargue.tuning.training_rows import RowArguments, TrainingRow


@dataclass
class AdapterArguments:
    name: str = field(metadata={"help": "the classifier's name in its evaluator string; one name per set of weights"})
    base: str = field(metadata={"help": "all-topic bundle trained on every label; the final adapters go on it"})
    threshold_from: Literal["cross_validation", "training"] = field(default="cross_validation", metadata={
        "help": "a topic's threshold maximizes F1 on its cross-validation predictions, or on the final adapter's predictions of its own training runs"})
    cv_bases: list[str] = field(default_factory=list, metadata={
        "help": "cross_validation: one all-topic bundle per fold; a fold holds out the labelled runs its bundle was not trained on"})
    part: str = field(default="all", metadata={"help": "all, final, or cvN (the Nth --cv_bases): one share of the adapters, for parallel jobs"})
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    max_chars_per_batch: int = field(default=65536, metadata={"help": "caps rows x longest row of a batch, in characters"})


@dataclass(frozen=True)
class AdapterShare:
    # the adapters of every topic on one all-topic bundle. "final": trained on every label of the topic; these judge, and predict the runs
    # they were trained on. "cvN": per topic, trained without the runs in held_out_runs and then predicting them; these never judge
    name: str
    base_dir: Path
    base: ClassifierManifest
    held_out_runs: dict[str, set[str]]

    def adapter_dir(self, output_dir: Path, topic: str) -> Path:
        return output_dir / self.name / topic

    def predictions_path(self, output_dir: Path, topic: str) -> Path:
        return output_dir / self.name / f"{topic}.predictions.json"

    def predictions(self, output_dir: Path, topic: str) -> tuple[np.ndarray, np.ndarray]:
        # human labels and P(YES) of the rows the topic's adapter predicted
        predictions = json.loads(self.predictions_path(output_dir, topic).read_text())
        return np.array([value for _, value, _ in predictions]), np.array([probability for _, _, probability in predictions])

    def train(self, rows_by_topic: dict[str, list[TrainingRow]], adapter: AdapterArguments, others_per_positive: float, training: TrainingArguments):
        # resumes at the first topic without a saved adapter; training holds one adapter's recipe, and its seed seeds every topic's
        output_dir = Path(training.output_dir)
        todo = [topic for topic in rows_by_topic if not self.adapter_dir(output_dir, topic).exists()]
        print(f"[{self.name}] {len(rows_by_topic) - len(todo)} of {len(rows_by_topic)} adapters done already", flush=True)
        if not todo:
            return
        dtype = "bfloat16" if training.bf16 else "float32"
        base_model = FAMILIES[self.base.family].load(self.base.checked_weights(self.base_dir), self.base.max_length).to(training.device)
        for number, topic in enumerate(todo, 1):
            started = time.time()
            rng = random.Random(f"{training.seed}-{self.name}-{topic}")
            held_out = [row for row in rows_by_topic[topic] if row.run_id in self.held_out_runs[topic]]
            train_rows = TrainingRow.sample([row for row in rows_by_topic[topic] if row.run_id not in self.held_out_runs[topic]], others_per_positive, rng)
            if not any(row.value for row in train_rows):
                raise ValueError(f"{self.name} topic {topic}: no linked pair among the training rows")
            topic_training = copy.copy(training)
            topic_training.output_dir = str(output_dir / "trainer" / self.name / topic)
            topic_training.seed = rng.randrange(2**31)
            topic_training.save_strategy = "no"  # an adapter trains in about a minute; the topic is the unit of resumption
            set_seed(topic_training.seed)  # the LoRA initialization
            adapted = base_model.with_lora(adapter.lora_rank, adapter.lora_alpha, adapter.lora_dropout)
            pairs = [row.pair(self.base.query, self.base.document) for row in train_rows]
            loss = PairClassifierTrainer(adapted, pairs, [row.value for row in train_rows], topic_training, adapter.max_chars_per_batch).fit()
            predicted = held_out or rows_by_topic[topic]
            probabilities = adapted.probabilities([row.pair(self.base.query, self.base.document) for row in predicted], dtype)
            self.adapter_dir(output_dir, topic).parent.mkdir(parents=True, exist_ok=True)
            self.predictions_path(output_dir, topic).write_text(json.dumps([[row.run_id, row.value, float(p)] for row, p in zip(predicted, probabilities)]) + "\n")
            # the adapter directory marks the topic done, so it appears only once it is complete
            partial = self.adapter_dir(output_dir, topic).with_name(f"{topic}.partial")
            if partial.exists():
                partial.rename(partial.with_name(f"{partial.name}.deprecated-{time.strftime('%Y%m%dT%H%M%S')}"))  # a save cut off by a kill
            adapted.save(partial)
            partial.rename(self.adapter_dir(output_dir, topic))
            print(f"[{self.name} {number}/{len(todo)}] {topic}: {len(train_rows):,} training rows ({sum(row.value for row in train_rows):,} linked), "
                  f"mean training loss {loss:.4f}, {len(predicted):,} {'held-out' if held_out else 'training-run'} rows predicted, {time.time() - started:.0f} s", flush=True)


def cross_validation_folds(rows_by_topic: dict[str, list[TrainingRow]], fold_bases: list[ClassifierManifest]) -> list[dict[str, set[str]]]:
    # per fold, per topic, the labelled runs the fold's base bundle was not trained on: the fold's held-out runs. Together the folds must hold
    # out every labelled run of every topic exactly once
    folds = [{topic: {row.run_id for row in rows} - {run_id for run_id, topic_id in base.trained_on if topic_id == topic} for topic, rows in rows_by_topic.items()}
             for base in fold_bases]
    for topic, rows in rows_by_topic.items():
        held_out = Counter(run_id for fold in folds for run_id in fold[topic])
        twice, never = sorted(run_id for run_id, count in held_out.items() if count > 1), sorted({row.run_id for row in rows} - held_out.keys())
        if twice or never:
            raise ValueError(f"topic {topic}: the cross-validation bases must together hold out each labelled run once; held out twice: {twice}, never: {never}")
    return folds


def train_topic_adapters(rows: list[TrainingRow], adapter: AdapterArguments, others_per_positive: float, training: TrainingArguments):
    # One LoRA adapter per topic on the all-topic bundle adapter.base, and per topic a threshold that maximizes F1 on the predictions
    # adapter.threshold_from names: the topic's cross-validation predictions (one AdapterShare per cv base), or the final adapter's
    # predictions of its training runs. Trains the share adapter.part; once every share is done, writes the bundle training.output_dir:
    # classifier.json over the final adapters and the base bundle's weights
    if (adapter.threshold_from == "cross_validation") != bool(adapter.cv_bases):
        raise ValueError("give --cv_bases with --threshold_from cross_validation, and only then")
    base_dir, cv_base_dirs = Path(adapter.base), [Path(path) for path in adapter.cv_bases]
    base = ClassifierManifest.load(base_dir)
    fold_bases = [ClassifierManifest.load(path) for path in cv_base_dirs]
    reads = ("nugget_match", base.family, base.query, base.document, base.max_length, "bfloat16" if training.bf16 else "float32")
    for path, manifest in zip([base_dir, *cv_base_dirs], [base, *fold_bases]):
        if manifest.topics or (manifest.component, manifest.family, manifest.query, manifest.document, manifest.max_length, manifest.dtype) != reads:
            raise ValueError(f"{path}: the base and cross-validation bundles must be all-topic models that read {reads}")
    rows_by_topic = {}
    for row in rows:
        rows_by_topic.setdefault(row.topic_id, []).append(row)
    final = AdapterShare("final", base_dir, base, {topic: set() for topic in rows_by_topic})
    folds = cross_validation_folds(rows_by_topic, fold_bases) if fold_bases else []
    cv_shares = [AdapterShare(f"cv{number}", path, fold_base, held_out_runs)
                 for number, (path, fold_base, held_out_runs) in enumerate(zip(cv_base_dirs, fold_bases, folds), 1)]
    shares = [final, *cv_shares]
    if adapter.part not in ("all", *(share.name for share in shares)):
        raise ValueError(f"--part {adapter.part}: one of all {' '.join(share.name for share in shares)}")
    for share in shares:
        if adapter.part in ("all", share.name):
            share.train(rows_by_topic, adapter, others_per_positive, training)

    output_dir = Path(training.output_dir)
    unfinished = [share.name for share in shares if not all(share.adapter_dir(output_dir, topic).exists() for topic in rows_by_topic)]
    if unfinished:
        print(f"shares still to finish: {' '.join(unfinished)}; the last one writes {ClassifierManifest.FILE}", flush=True)
        return
    report, adapters = {}, {}
    for topic in sorted(rows_by_topic):
        predictions = {"training": final.predictions(output_dir, topic)}
        if cv_shares:
            predictions["cross_validation"] = tuple(np.concatenate(arrays) for arrays in zip(*(share.predictions(output_dir, topic) for share in cv_shares)))
        threshold = max_f1_threshold(*predictions[adapter.threshold_from])
        report[topic] = {"threshold": threshold} | {name: binary_metrics(labels, probabilities >= threshold) for name, (labels, probabilities) in predictions.items()}
        adapters[topic] = TopicAdapter(f"{final.name}/{topic}", file_hashes(final.adapter_dir(output_dir, topic)), threshold)
    (output_dir / "training.json").write_text(json.dumps({"threshold_from": adapter.threshold_from, "topics": report}, indent=1) + "\n")
    manifest = dataclasses.replace(base, name=adapter.name, threshold=None, weights=str((base_dir / base.weights).resolve()), topics=adapters,
                                   trained_on=tuple(sorted(set(base.trained_on) | {(row.run_id, row.topic_id) for row in rows})))
    manifest.save(output_dir)
    thresholds = [topic_adapter.threshold for topic_adapter in adapters.values()]
    print(f"wrote {output_dir / ClassifierManifest.FILE}: {len(adapters)} topic adapters; thresholds {min(thresholds):.4f} to {max(thresholds):.4f}", flush=True)


def main(argv: list[str] | None = None):
    parser = HfArgumentParser([RowArguments, AdapterArguments, TrainingArguments], prog="python -m autoargue.tuning.train_topic_adapters",
                              description="Train one nugget_match LoRA adapter per topic on an all-topic classifier bundle, with per-topic thresholds from cross-validation.")
    data, adapter, training = parser.parse_args_into_dataclasses(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device; training refuses to run on CPU")
    recorded = {"data": vars(data), "adapter": vars(adapter) | {"part": None}, "training": training.to_dict() | {"logging_dir": None}}
    ClassifierManifest.claim(Path(training.output_dir), recorded)
    train_topic_adapters(TrainingRow.load(data), adapter, data.other_negatives_per_positive, training)


if __name__ == "__main__":
    main()
