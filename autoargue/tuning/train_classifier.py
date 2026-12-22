import json
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from transformers import HfArgumentParser, TrainingArguments

from autoargue.judging.classifier import ClassifierManifest, file_hashes
from autoargue.judging.classifier_model import MonoT5
from autoargue.tuning.classifier_trainer import PairClassifierTrainer
from autoargue.tuning.threshold import binary_metrics, max_f1_threshold
from autoargue.tuning.training_rows import DOCUMENT, DOCUMENT_WITH_CONTEXT, QUERY, RowArguments, TrainingRow


@dataclass
class ClassifierArguments:
    name: str = field(metadata={"help": "the classifier's name in its evaluator string; one name per set of weights"})
    model: str = field(default="castorini/monot5-base-msmarco-10k", metadata={"help": "the monoT5 to fine-tune"})
    document: str = field(default=DOCUMENT, metadata={"help": f"the document side of the input, a format over the item's fields; with context: {DOCUMENT_WITH_CONTEXT!r}"})
    max_length: int = field(default=512, metadata={"help": "tokens per input"})
    max_chars_per_batch: int = field(default=65536, metadata={"help": "caps rows x longest row of a batch, in characters"})
    train_runs: list[str] | None = field(default=None, metadata={"help": "default: every labelled run not in --dev_runs"})
    dev_runs: list[str] | None = field(default=None, metadata={"help": "fit the threshold for max F1 on these runs (all their pairs)"})
    threshold: float | None = field(default=None, metadata={"help": "the threshold when there are no --dev_runs"})


def train(rows: list[TrainingRow], classifier: ClassifierArguments, others_per_positive: float, training: TrainingArguments):
    # One monoT5 for every topic, fine-tuned in full; writes the bundle training.output_dir (classifier.json, best/). The threshold maximizes
    # F1 on the dev runs, or is given when there are none
    if bool(classifier.dev_runs) == (classifier.threshold is not None):
        raise ValueError("give dev runs (the threshold is fitted there) or a threshold, not both")
    labelled_runs = {row.run_id for row in rows}
    dev_runs = set(classifier.dev_runs or ())
    train_runs = set(classifier.train_runs or labelled_runs - dev_runs)
    for option, runs in (("--train_runs", train_runs), ("--dev_runs", dev_runs)):
        if runs - labelled_runs:
            raise ValueError(f"{option}: no human labels for runs {sorted(runs - labelled_runs)}")
    if train_runs & dev_runs:
        raise ValueError(f"runs both in training and dev: {sorted(train_runs & dev_runs)}")
    train_rows = TrainingRow.sample([row for row in rows if row.run_id in train_runs], others_per_positive, random.Random(training.seed))
    dev_rows = [row for row in rows if row.run_id in dev_runs]
    composition = dict(Counter(row.kind for row in train_rows).most_common())
    print(f"training rows on {len(train_runs)} runs: {len(train_rows):,} {composition}; dev rows on {len(dev_runs)} runs: {len(dev_rows):,}", flush=True)

    output_dir = Path(training.output_dir)
    dtype = "bfloat16" if training.bf16 else "float32"
    model = MonoT5.load(classifier.model, classifier.max_length).to(training.device)
    PairClassifierTrainer(model, [row.pair(QUERY, classifier.document) for row in train_rows], [row.value for row in train_rows], training, classifier.max_chars_per_batch).fit()
    model.save(output_dir / "best")

    report = {"steps": training.max_steps, "train_runs": sorted(train_runs), "dev_runs": sorted(dev_runs), "train_rows": len(train_rows), "train_composition": composition}
    threshold = classifier.threshold
    if dev_rows:
        print(f"predicting {len(dev_rows):,} dev rows", flush=True)
        probabilities = model.probabilities([row.pair(QUERY, classifier.document) for row in dev_rows], dtype)
        dev_labels = np.array([row.value for row in dev_rows])
        threshold = max_f1_threshold(dev_labels, probabilities)
        report["dev"] = binary_metrics(dev_labels, probabilities >= threshold) | {"threshold": threshold}
        print(f"dev threshold {threshold:.4f} (max F1): " + ", ".join(f"{metric} {value:.4f}" for metric, value in report["dev"].items()), flush=True)
    (output_dir / "training.json").write_text(json.dumps(report, indent=1) + "\n")
    manifest = ClassifierManifest(
        name=classifier.name, component="nugget_match", family="monot5", query=QUERY, document=classifier.document, max_length=classifier.max_length,
        threshold=threshold, dtype=dtype, weights="best", weights_sha256=file_hashes(output_dir / "best"),
        trained_on=tuple(sorted({(row.run_id, row.topic_id) for row in rows if row.run_id in train_runs | dev_runs})),
    )
    manifest.save(output_dir)
    print(f"wrote {output_dir / ClassifierManifest.FILE}: threshold {threshold:.4f}, trained on {len(manifest.trained_on)} (run, topic) pairs", flush=True)


def main(argv: list[str] | None = None):
    parser = HfArgumentParser([RowArguments, ClassifierArguments, TrainingArguments], prog="python -m autoargue.tuning.train_classifier",
                              description="Fine-tune one monoT5 nugget_match classifier for every topic on human labels.")
    data, classifier, training = parser.parse_args_into_dataclasses(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device; training refuses to run on CPU")
    ClassifierManifest.claim(Path(training.output_dir), {"data": vars(data), "classifier": vars(classifier), "training": training.to_dict() | {"logging_dir": None}})
    train(TrainingRow.load(data), classifier, data.other_negatives_per_positive, training)


if __name__ == "__main__":
    main()
