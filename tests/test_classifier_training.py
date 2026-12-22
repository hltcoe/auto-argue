import dataclasses
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs the classifier environment (torch, transformers, peft)")
pytest.importorskip("transformers", reason="needs the classifier environment (torch, transformers, peft)")
pytest.importorskip("peft", reason="needs the classifier environment (torch, transformers, peft)")
from transformers import AutoTokenizer, HfArgumentParser, T5Config, T5ForConditionalGeneration, TrainingArguments  # noqa: E402

from autoargue.components import nugget_match  # noqa: E402
from autoargue.judging.classifier import ClassifierBackend, ClassifierManifest  # noqa: E402
from autoargue.judging.classifier_model import LengthBatchSampler, MonoT5  # noqa: E402
from autoargue.tuning.classifier_trainer import PairClassifierTrainer  # noqa: E402
from autoargue.tuning.train_classifier import ClassifierArguments, train  # noqa: E402
from autoargue.tuning.train_topic_adapters import AdapterArguments, cross_validation_folds, train_topic_adapters  # noqa: E402
from autoargue.tuning.training_rows import DOCUMENT, DOCUMENT_WITH_CONTEXT, QUERY, RowArguments, TrainingRow  # noqa: E402

PAIRS = [(f"is it {word}?", f"it is {word} " * length) for length, word in enumerate(["red", "blue", "green", "black", "white", "grey", "pink", "gold", "tan", "teal"], 1)]
LABELS = [index % 2 == 0 for index in range(len(PAIRS))]


def training_arguments(output_dir, **settings) -> TrainingArguments:
    return TrainingArguments(output_dir=str(output_dir), learning_rate=1e-2, warmup_steps=1, per_device_train_batch_size=4, seed=1,
                             report_to="none", disable_tqdm=True, use_cpu=True, **settings)


@pytest.fixture
def tiny_monot5():
    try:
        tokenizer = AutoTokenizer.from_pretrained("castorini/monot5-base-msmarco-10k")
    except OSError:
        pytest.skip("the monoT5 tokenizer is not in the Hugging Face cache")
    torch.manual_seed(0)
    config = T5Config(vocab_size=len(tokenizer), d_model=32, d_kv=8, d_ff=64, num_layers=1, num_heads=2, decoder_start_token_id=0)
    return MonoT5(T5ForConditionalGeneration(config), tokenizer, max_length=24)


def test_batches_respect_rows_and_characters_and_cover_every_index_in_a_new_order_per_epoch():
    assert LengthBatchSampler([10, 50, 20, 40], 2, 80).batches() == [[0, 2], [3], [1]]
    sampler = LengthBatchSampler(list(range(1, 300)), 8, 1000, seed=1)
    first = sampler.batches()
    assert sorted(index for batch in first for index in batch) == list(range(299))
    assert all(len(batch) <= 8 and len(batch) * max(index + 1 for index in batch) <= 1000 for batch in first)
    assert sampler.batches() == first
    sampler.set_epoch(1)
    assert sampler.batches() != first


def test_inputs_keep_the_relevant_ending_when_cut(tiny_monot5):
    encoded = tiny_monot5.encode([("q", "word " * 100), ("q", "short")])
    assert encoded["input_ids"].shape == (2, 24)
    ending = torch.tensor(tiny_monot5.ending)
    assert (encoded["input_ids"][0, -len(ending):] == ending).all()
    assert (encoded["input_ids"][1][encoded["attention_mask"][1].bool()][-len(ending):] == ending).all()


def test_a_lora_adapter_trains_over_several_epochs_leaves_the_base_alone_and_reloads(tiny_monot5, tmp_path):
    before = tiny_monot5.probabilities(PAIRS, "float32")
    adapted = tiny_monot5.with_lora(rank=4, alpha=8, dropout=0.0)
    trainer = PairClassifierTrainer(adapted, PAIRS, LABELS, training_arguments(tmp_path / "trainer", max_steps=12, save_strategy="no"))
    assert np.isfinite(trainer.fit())
    assert trainer.sampler.epoch >= 2  # 10 pairs in batches of 4: the sampler was told each new epoch
    trained = adapted.probabilities(PAIRS, "float32")
    assert not np.allclose(trained, before)
    np.testing.assert_allclose(tiny_monot5.probabilities(PAIRS, "float32"), before)

    adapted.save(tmp_path / "adapter")
    assert not (tmp_path / "adapter" / "spiece.model").exists()  # the adapter only
    tiny_monot5.use_adapter("T1", tmp_path / "adapter")
    np.testing.assert_allclose(tiny_monot5.probabilities(PAIRS, "float32"), trained, atol=1e-6)


def test_full_training_resumes_from_its_last_checkpoint(tiny_monot5, tmp_path, capsys):
    PairClassifierTrainer(tiny_monot5, PAIRS, LABELS, training_arguments(tmp_path / "checkpoints", max_steps=4, save_steps=2)).fit()
    PairClassifierTrainer(tiny_monot5, PAIRS, LABELS, training_arguments(tmp_path / "checkpoints", max_steps=6, save_steps=2)).fit()
    assert "resuming from" in capsys.readouterr().out and (tmp_path / "checkpoints" / "checkpoint-6").exists()
    tiny_monot5.save(tmp_path / "best")
    reloaded = MonoT5.load(tmp_path / "best", max_length=24)
    np.testing.assert_allclose(reloaded.probabilities(PAIRS, "float32"), tiny_monot5.probabilities(PAIRS, "float32"), atol=1e-6)


def test_the_command_lines_parse_into_row_model_and_training_arguments(tmp_path):
    common = ["--human", "h", "--runs", "a", "b", "--name", "n", "--output_dir", str(tmp_path), "--max_steps", "500", "--weight_decay", "0.01", "--seed", "7"]
    data, classifier, training = HfArgumentParser([RowArguments, ClassifierArguments, TrainingArguments]).parse_args_into_dataclasses(common + ["--dev_runs", "a"])
    assert (data.runs, data.topics, data.other_negatives_per_positive) == (["a", "b"], None, 4.0)
    assert (classifier.dev_runs, classifier.threshold, classifier.max_length) == (["a"], None, 512)
    assert (training.max_steps, training.weight_decay, training.seed) == (500, 0.01, 7)
    arguments = common + ["--base", "B", "--cv_bases", "F1", "F2", "--part", "cv2", "--topics", "T1"]
    data, adapter, training = HfArgumentParser([RowArguments, AdapterArguments, TrainingArguments]).parse_args_into_dataclasses(arguments)
    assert (data.topics, adapter.cv_bases, adapter.part, adapter.lora_rank, adapter.threshold_from) == (["T1"], ["F1", "F2"], "cv2", 16, "cross_validation")
    _, adapter, _ = HfArgumentParser([RowArguments, AdapterArguments, TrainingArguments]).parse_args_into_dataclasses(common + ["--base", "B", "--threshold_from", "training"])
    assert (adapter.cv_bases, adapter.threshold_from) == ([], "training")


def test_cross_validation_folds_hold_out_the_runs_their_base_never_saw_and_must_cover_each_run_once():
    def base(trained_runs):
        return ClassifierManifest(name="toy", component="nugget_match", family="monot5", query=QUERY, document=DOCUMENT, max_length=512, threshold=0.5,
                                  dtype="bfloat16", weights="best", weights_sha256={}, trained_on=tuple((run_id, "T1") for run_id in trained_runs))

    rows = {"T1": [TrainingRow(run_id, "T1", 0, "n0a0", nugget_match.Item("s", "q", "a"), False, "other negative") for run_id in "abc"]}
    assert cross_validation_folds(rows, [base("bc"), base("ac"), base("ab")]) == [{"T1": {"a"}}, {"T1": {"b"}}, {"T1": {"c"}}]
    with pytest.raises(ValueError, match=r"held out twice: \['a'\], never: \['b', 'c'\]"):
        cross_validation_folds(rows, [base("bc"), base("bc"), base("abc")])


def test_an_all_topic_model_and_topic_adapters_train_into_bundles_that_judge(tiny_monot5, tmp_path):
    # two topics x three runs; each cross-validation base was trained without one run
    tiny_monot5.save(tmp_path / "tiny")
    rows = [TrainingRow(run_id, topic_id, index, "n0a0", nugget_match.Item(f"it is {word} in {run_id}", "which colour?", word if value else "none", topic_id=topic_id, previous_1="one before", previous_2="two before"), value, kind)
            for topic_id in ("T1", "T2") for run_id in "abc"
            for index, (word, value, kind) in enumerate((("red", True, "positive"), ("blue", False, "sibling negative"), ("green", True, "positive"), ("grey", False, "other negative")))]

    def all_topic_bundle(name, train_runs):
        arguments = ClassifierArguments(name=name, model=str(tmp_path / "tiny"), document=DOCUMENT_WITH_CONTEXT, max_length=24, train_runs=train_runs, threshold=0.5)
        train(rows, arguments, 4.0, training_arguments(tmp_path / name, max_steps=2, save_steps=2))
        return str(tmp_path / name)

    base = all_topic_bundle("base", None)
    assert rows[0].pair(QUERY, DOCUMENT_WITH_CONTEXT) == ("which colour? (Reference answers) red", "it is red in a (Preceding sentences) two before one before")
    assert ClassifierManifest.load(base).trained_on == tuple((run_id, topic_id) for run_id in "abc" for topic_id in ("T1", "T2"))
    cv_bases = [all_topic_bundle(f"fold{number}", sorted(set("abc") - {held_out})) for number, held_out in enumerate("abc", 1)]

    adapter = AdapterArguments(name="topics", base=base, cv_bases=cv_bases, lora_rank=4, lora_alpha=8, lora_dropout=0.0)
    train_topic_adapters(rows, dataclasses.replace(adapter, part="cv1"), 4.0, training_arguments(tmp_path / "topics", max_steps=2))
    assert not (tmp_path / "topics" / ClassifierManifest.FILE).exists()  # the other shares are still to train
    train_topic_adapters(rows, adapter, 4.0, training_arguments(tmp_path / "topics", max_steps=2))
    manifest = ClassifierManifest.load(tmp_path / "topics")
    assert sorted(manifest.topics) == ["T1", "T2"] and manifest.threshold is None and manifest.weights == str(tmp_path / "base" / "best")
    assert len(json.loads((tmp_path / "topics" / "cv1" / "T1.predictions.json").read_text())) == 4  # run a's rows of T1
    assert len(json.loads((tmp_path / "topics" / "final" / "T1.predictions.json").read_text())) == 12  # every row of T1
    report = json.loads((tmp_path / "topics" / "training.json").read_text())
    assert report["threshold_from"] == "cross_validation" and report["topics"]["T1"]["cross_validation"]["n"] == report["topics"]["T1"]["training"]["n"] == 12

    backend = ClassifierBackend(tmp_path / "topics", load_model=lambda weights_dir: MonoT5.load(weights_dir, manifest.max_length))
    items = [row.item for row in rows]
    judgments = backend.judge("nugget_match", items)
    assert [judgment.value for judgment in judgments] == [judgment.probability >= manifest.topics[item.topic_id].threshold for judgment, item in zip(judgments, items)]

    in_sample = dataclasses.replace(adapter, name="in-sample", cv_bases=[], threshold_from="training")
    train_topic_adapters(rows, in_sample, 4.0, training_arguments(tmp_path / "in-sample", max_steps=-1, num_train_epochs=1))
    report = json.loads((tmp_path / "in-sample" / "training.json").read_text())["topics"]["T1"]
    assert list(report) == ["threshold", "training"] and ClassifierManifest.load(tmp_path / "in-sample").topics["T1"].threshold == report["threshold"]
    with pytest.raises(ValueError, match="give --cv_bases with --threshold_from cross_validation"):
        train_topic_adapters(rows, dataclasses.replace(adapter, threshold_from="training"), 4.0, training_arguments(tmp_path / "refused", max_steps=2))
