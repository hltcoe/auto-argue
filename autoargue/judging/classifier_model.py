import copy
import random
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class LengthBatchSampler:
    # Batches of pair indices, grouped by length. A batch holds at most max_rows pairs and at most max_chars
    # characters, counted as pairs x longest pair. Without a seed: one length-sorted pass (prediction). With a
    # seed: sorted within shuffled chunks, batches shuffled, a new order per epoch (training).
    def __init__(self, lengths: list[int], max_rows: int, max_chars: int, seed: int | None = None):
        self.lengths = lengths
        self.max_rows = max_rows
        self.max_chars = max_chars
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int):
        # called by the training data loader, so a resumed run sees the batches of the run it resumes
        self.epoch = epoch

    def __iter__(self):
        return iter(self.batches())

    def __len__(self) -> int:
        return len(self.batches())

    def batches(self) -> list[list[int]]:
        order = list(range(len(self.lengths)))
        if self.seed is None:
            return self.pack(sorted(order, key=self.lengths.__getitem__))
        rng = random.Random(f"{self.seed}-epoch{self.epoch}")
        rng.shuffle(order)
        chunk_size = 100 * self.max_rows
        batches = []
        for start in range(0, len(order), chunk_size):
            batches += self.pack(sorted(order[start:start + chunk_size], key=self.lengths.__getitem__))
        rng.shuffle(batches)
        return batches

    def pack(self, indices: list[int]) -> list[list[int]]:
        batches, batch, longest = [], [], 0
        for index in indices:
            too_long = (len(batch) + 1) * max(longest, self.lengths[index]) > self.max_chars
            if batch and (len(batch) == self.max_rows or too_long):
                batches.append(batch)
                batch, longest = [], 0
            batch.append(index)
            longest = max(longest, self.lengths[index])
        if batch:
            batches.append(batch)
        return batches


class PairDataset(Dataset):
    # (query, document) pairs, with YES/NO labels when they are training data; collate() encodes for the classifier
    def __init__(self, classifier: "PairClassifier", pairs: list[tuple[str, str]], labels: list[bool] | None = None):
        self.classifier = classifier
        self.pairs = pairs
        self.labels = labels

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> int:
        return index

    def lengths(self) -> list[int]:
        return [len(query) + len(document) for query, document in self.pairs]

    def collate(self, indices: list[int]) -> dict:
        batch = dict(self.classifier.encode([self.pairs[index] for index in indices]))
        if self.labels is not None:
            batch["labels"] = torch.tensor([int(self.labels[index]) for index in indices])
        return batch


class PairClassifier:
    # A model that reads a (query, document) pair and gives P(YES). A backbone subclass defines load(), encode()
    # and logits(), which returns one NO and one YES logit per pair; everything else is shared.
    LORA_TASK: TaskType

    def __init__(self, model, tokenizer, max_length: int):
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length

    @property
    def device(self) -> torch.device:
        return self.model.device

    def to(self, device) -> "PairClassifier":
        self.model.to(device)
        return self

    def probabilities(self, pairs: list[tuple[str, str]], dtype: str, max_rows=256, max_chars=65536) -> np.ndarray:
        dataset = PairDataset(self, pairs)
        # float64: a float32 softmax returns exactly 1.0 once the YES-NO logit margin passes about 17, which ties the pairs a
        # threshold near 1 has to separate
        probabilities = np.empty(len(pairs), dtype=np.float64)
        autocast = torch.autocast(self.device.type, dtype=getattr(torch, dtype), enabled=dtype != "float32")
        self.model.eval()
        with torch.inference_mode(), autocast:
            for batch in LengthBatchSampler(dataset.lengths(), max_rows, max_chars):
                logits = self.logits(dataset.collate(batch), self.model)
                probabilities[batch] = torch.softmax(logits.double(), dim=-1)[:, 1].cpu().numpy()
        return probabilities

    def with_lora(self, rank: int, alpha: int, dropout: float) -> "PairClassifier":
        # a copy with a fresh trainable LoRA adapter on every linear layer; this classifier is left unchanged
        config = LoraConfig(
            task_type=self.LORA_TASK, r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules="all-linear"
        )
        adapted = copy.copy(self)
        adapted.model = get_peft_model(copy.deepcopy(self.model), config)
        return adapted

    def use_adapter(self, name: str, path: Path):
        # answer with the LoRA adapter at path; adapters stay loaded, keyed by name
        device = self.device
        if not isinstance(self.model, PeftModel):
            self.model = PeftModel.from_pretrained(self.model, path, adapter_name=name)
        elif name not in self.model.peft_config:
            self.model.load_adapter(path, adapter_name=name)
        self.model.set_adapter(name)
        self.model.to(device)

    def save(self, path: Path):
        # an adapted classifier writes its adapter only
        self.model.save_pretrained(path)
        if not isinstance(self.model, PeftModel):
            self.tokenizer.save_pretrained(path)


class MonoT5(PairClassifier):
    # Input "Query: {query} Document: {document} Relevant:</s>"; when too long, the end of the query-document
    # part is cut and " Relevant:</s>" kept. The answer is the first decoded token, "true" or "false".
    LORA_TASK = TaskType.SEQ_2_SEQ_LM

    @classmethod
    def load(cls, path: str | Path, max_length: int) -> "MonoT5":
        return cls(AutoModelForSeq2SeqLM.from_pretrained(path), AutoTokenizer.from_pretrained(path), max_length)

    def __init__(self, model, tokenizer, max_length: int):
        super().__init__(model, tokenizer, max_length)
        vocabulary = tokenizer.get_vocab()
        self.no_yes_tokens = [vocabulary["▁false"], vocabulary["▁true"]]
        self.ending = tokenizer(" Relevant:", add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]

    def encode(self, pairs: list[tuple[str, str]]):
        texts = [f"Query: {query} Document: {document}" for query, document in pairs]
        room = self.max_length - len(self.ending)
        input_ids = [ids[:room] + self.ending for ids in self.tokenizer(texts, add_special_tokens=False)["input_ids"]]
        return self.tokenizer.pad({"input_ids": input_ids}, padding=True, return_tensors="pt").to(self.device)

    def logits(self, inputs, model):
        # "false" and "true" logits at the first decoded position; model: this classifier's, as a trainer may wrap it
        input_ids = inputs["input_ids"]
        start_token = self.model.config.decoder_start_token_id
        start = torch.full((len(input_ids), 1), start_token, device=input_ids.device)
        output = model(input_ids=input_ids, attention_mask=inputs["attention_mask"], decoder_input_ids=start)
        return output.logits[:, -1, self.no_yes_tokens]


FAMILIES = {"monot5": MonoT5}
