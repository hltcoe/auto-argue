from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import PrinterCallback, Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from autoargue.judging.classifier_model import LengthBatchSampler, PairClassifier, PairDataset


class PrintProgress(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        values = ", ".join(f"{name} {value:.4g}" for name, value in (logs or {}).items())
        print(f"step {state.global_step:,}/{state.max_steps:,}: {values}", flush=True)


class PairClassifierTrainer(Trainer):
    # Trainer for a PairClassifier's trainable parameters on labelled pairs: cross-entropy over the NO and YES logits, in length-grouped
    # batches of at most per_device_train_batch_size pairs and max_chars_per_batch characters (pairs x longest pair)
    def __init__(self, classifier: PairClassifier, pairs: list[tuple[str, str]], labels: list[bool], args: TrainingArguments, max_chars_per_batch: int = 65536):
        dataset = PairDataset(classifier, pairs, labels)
        super().__init__(model=classifier.model, args=args, train_dataset=dataset)
        self.classifier = classifier
        self.sampler = LengthBatchSampler(dataset.lengths(), args.per_device_train_batch_size, max_chars_per_batch, args.seed)
        if args.disable_tqdm:
            self.remove_callback(PrinterCallback)  # prints the logs without the step
            self.add_callback(PrintProgress())

    def get_train_dataloader(self) -> DataLoader:
        loader = DataLoader(self.train_dataset, batch_sampler=self.sampler, collate_fn=self.train_dataset.collate)
        return self.accelerator.prepare(loader)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        logits = self.classifier.logits(inputs, model)
        loss = torch.nn.functional.cross_entropy(logits.float(), labels)
        return (loss, logits) if return_outputs else loss

    def fit(self) -> float:
        # trains, resuming from the last checkpoint in output_dir if there is one; returns the mean training loss
        checkpoint = get_last_checkpoint(self.args.output_dir) if Path(self.args.output_dir).exists() else None
        if checkpoint:
            print(f"resuming from {checkpoint}", flush=True)
        return self.train(resume_from_checkpoint=checkpoint).training_loss
