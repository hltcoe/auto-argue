# autoargue

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![TREC RAGTIME 2026](https://img.shields.io/badge/TREC-RAGTIME%202026-orange.svg)](https://trec-ragtime.github.io/)
[![Models on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-nugget--matching%20judges-yellow.svg)](https://huggingface.co/trec-ragtime/2026-nugget-matching-judges)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![ARGUE](https://img.shields.io/badge/arXiv-2405.00982-b31b1b.svg)](https://arxiv.org/abs/2405.00982)
[![Auto-ARGUE](https://img.shields.io/badge/arXiv-2509.26184-b31b1b.svg)](https://arxiv.org/abs/2509.26184)

LLM-judge evaluation of RAG-generated reports in the ARGUE framework, and the automatic evaluation codebase for TREC RAGTIME report-generation runs; a rewrite of [argue-eval](https://github.com/hltcoe/auto-argue) (Auto-ARGUE).
Each report sentence is judged for citation support, nugget matching, need for a citation and first instance; the judgments are scored as sentence support and nugget coverage (and F1 under the earlier rule settings).

Every judgment component (`autoargue/components/attestation.py`, `nugget_match.py`, `citation_need.py`, `first_instance.py`, `doc_relevance.py`) can be used on its own. Judgments go through an on-disk cache, so an interrupted run resumes and repeated items cost nothing.

## Install

```
pip install -e .        # Python >= 3.11, numpy
pip install openai      # for --backend http (any OpenAI-compatible server: vLLM, LiteLLM, OpenAI)
pip install vllm        # for --backend vllm (in-process, GPU)
pip install -e .[classifier]  # for --backend classifier and the classifier trainer (torch, transformers < 5; GPU)
```

## Run

Inputs: report-generation run files (one JSON report per line), nugget banks in the ARGUE annotation tool's export format (one `<topic>.json` per topic), the report requests (`topic_id`, `title`, `background`, `problem_statement`), and the document collection.

1. Store the documents the runs cite (once per set of runs):
   ```
   python -m autoargue.records.documents zho-docs.jsonl.gz eng-docs.jsonl.gz rus-docs.jsonl.gz spa-docs.jsonl.gz --runs RUN... --out docs.sqlite
   ```
2. Judge:
   ```
   python -m autoargue.judging.judge RUN... --banks BANKS/ --documents docs.sqlite --requests requests.jsonl \
     --eligibility all_answers --backend http --model MODEL --base-url http://HOST:PORT/v1 \
     --extra-body '{"chat_template_kwargs":{"enable_thinking":false}}' --cache cache.sqlite --out run
   ```
   writes `run.labels.jsonl`; `--legacy-dir DIR` also writes argue-eval's `<run_id>.judgments.jsonl`. `--eligibility all_answers` checks every nugget answer for every sentence, cited or not, and is what `score` needs; `reference_filter` checks only answers whose reference documents the sentence cites (none for an uncited sentence), which only `legacy_score` accepts.
3. Score under the final RAGTIME 2026 rules (the human and automatic score releases):
   ```
   python -m autoargue.evaluation.score --labels run.labels.jsonl --runs RUN... --banks BANKS/ --topics topics.txt --out DIR
   python -m autoargue.evaluation.score --citation-support FILE --sentence-nuggets FILE --banks BANKS/ --topics topics.txt --out DIR
   ```
   The second form is the release's `score_repgen.py`: the two judgment files in, the same rules and files out. The first turns attestation and nugget_match labels into those two files; it needs `--eligibility all_answers` labels, since every sentence is checked against every answer. Both write, per run, `<run>.scores.tsv`, `<run>.citation_support.jsonl` and `<run>.sentence_nuggets.jsonl` into the new directory `DIR`. `--topics` lists the scored topics; a topic a run has no report for scores 0.

   The earlier rule settings (ARGUE, argue-eval) are in `python -m autoargue.evaluation.legacy_score --labels run.labels.jsonl --runs RUN... --banks BANKS/ --out run`, which writes `run.scores.tsv` and `run.rules.json`. Defaults: an AND nugget counts one unit per answer, and a matched sentence earns its share of attested citations. `--preset argue-eval-2026` reproduces argue-eval's rules (and the 2026 AutoARGUE release exactly); argue-eval `judgments.jsonl` files can be scored directly as positional arguments.
4. Compare a judge with human annotations from an ARGUE annotation-tool dump:
   ```
   python -m autoargue.formats.argue_dump DUMP.sql.gz --runs RUN... --out human
   python -m autoargue.evaluation.agreement --human human.labels.jsonl --human-banks human.banks --banks human.banks \
     --labels run.labels.jsonl --runs RUN... --documents docs.sqlite
   ```
   prints agreement and Cohen's kappa per component; `--baseline-labels` adds a topic-paired bootstrap of the difference between two judges.

## Reproducing the RAGTIME 2026 scores

The RAGTIME 2026 report-generation score release holds, per run, `<run>.scores.tsv` and the judgments behind it, `<run>.citation_support.jsonl` (one row per sentence and cited document) and `<run>.sentence_nuggets.jsonl` (one row per sentence, with the bank answers it states), next to the nugget banks and `topics.txt`, the scored topics. The human and the automatic release share this format and these rules. To recompute a run's scores from its judgments:

```
python -m autoargue.evaluation.score --citation-support <run>.citation_support.jsonl --sentence-nuggets <run>.sentence_nuggets.jsonl \
  --banks NUGGETS/ --topics topics.txt --out DIR
```

`DIR/<run>.scores.tsv` is byte-identical to the released file for every run of both releases. Rows with `topic_id` = `all` are the mean over the scored topics (counts are summed).

The rules:
- A sentence's score is the share of its cited documents that fully support it; an uncited sentence scores 0. `sentence_support` is the mean over all sentences of the report.
- Nugget units: an OR nugget is one unit, mentioned when a sentence states any of its answers; each answer of an AND nugget is its own unit.
- `nugget_mentioned` is the share of the topic's units that some sentence mentions.
- `nugget_coverage`, the primary metric, is the mean over the topic's units of the mean score of the sentences that mention the unit (0 if none does).
- A topic a run has no report for scores 0.

To produce the labels again instead of reading the released judgments, judge nugget matching with the released classifiers and citation support with an LLM judge, then score both label files:

```
pip install -e .[classifier]

# nugget matching: each topic's adapter at its own threshold (GPU, bfloat16)
python -m autoargue.judging.judge RUN... --banks NUGGETS/ --topics $(cat topics.txt) --components nugget_match --eligibility all_answers \
  --backend classifier --classifier trec-ragtime/2026-nugget-matching-judges --cache cache.sqlite --out nuggets

# citation support: any OpenAI-compatible endpoint
python -m autoargue.judging.judge RUN... --banks NUGGETS/ --topics $(cat topics.txt) --components attestation --eligibility all_answers \
  --documents docs.sqlite --backend http --model MODEL --base-url http://HOST:PORT/v1 --cache cache.sqlite --out support

python -m autoargue.evaluation.score --labels nuggets.labels.jsonl support.labels.jsonl --runs RUN... --banks NUGGETS/ --topics topics.txt --out DIR
```

The first use downloads the repository (about 2 GB) into the Hugging Face cache. It judges only the topics it has an adapter for, hence `--topics`; `--classifier trec-ragtime/2026-nugget-matching-judges/all-topics` is the all-topic model, for other topics or other nugget banks. Judging nugget matching again reproduces the released nugget labels up to rare flips of pairs whose probability sits at a topic's threshold (1 of 32,588 pairs on the run we checked), which may be caused by GPU and numerical differences. The citation-support labels, and so `sentence_support` and `nugget_coverage`, depend on the LLM judge. The preliminary release (2026-11-02) used argue-eval's rules: `python -m autoargue.evaluation.legacy_score <run>.judgments.jsonl... --banks NUGGETS/ --out PREFIX --preset argue-eval-2026` reproduces it exactly.

## Prompts

`autoargue/components/prompts/<version>/<component>.{system,user}.txt`. The default `v2` was tuned on human annotations of RAGTIME 2026. `--prompt-version v1` selects argue-eval's original prompts.

## Trained classifiers

nugget_match can be judged by a fine-tuned monoT5 instead of an LLM: one model for every topic, or one LoRA adapter per topic on top of it. The classifiers used for RAGTIME 2026, one all-topic model and one adapter per topic with their thresholds, are released at [trec-ragtime/2026-nugget-matching-judges](https://huggingface.co/trec-ragtime/2026-nugget-matching-judges). That repository is a classifier bundle: pass its name as `--classifier` (see "Reproducing the RAGTIME 2026 scores"); nothing needs training. A classifier is a bundle directory: `classifier.json` (input format, thresholds, weight hashes, the (run, topic) labels it was trained on) and its weights.

1. Train on the human labels of an ARGUE dump (step 4 above gives `human`), one GPU. The training options are transformers' `TrainingArguments`; the recipe is 16,000 steps, learning rate 2e-4, warmup 500, batch 32, weight decay 0.01, bf16.
   ```
   python -m autoargue.tuning.train_classifier --human human --runs RUN... --name NAME --output_dir BUNDLE (--dev_runs RUN_ID... | --threshold T) \
     --max_steps 16000 --learning_rate 2e-4 --warmup_steps 500 --per_device_train_batch_size 32 --weight_decay 0.01 --bf16
   ```
   `--dev_runs` fits the threshold for maximum F1 on those runs.
   Per-topic adapters on such a bundle, each trained on all labels of its topic, with each topic's threshold fitted on cross-validation (one all-topic bundle per fold, `--cv_bases`; a fold holds out the runs its bundle was not trained on):
   ```
   python -m autoargue.tuning.train_topic_adapters --human human --runs RUN... --base BUNDLE --cv_bases FOLD_BUNDLE... --name NAME --output_dir TOPIC_BUNDLE \
     --max_steps 500 --learning_rate 5e-4 --warmup_steps 50 --per_device_train_batch_size 32 --weight_decay 0.01 --bf16
   ```
   `--part final|cv1|...` trains one share (the final adapters and 5 cross-validation folds). A topic-adapter bundle judges only the topics it has adapters for.
2. Judge with it:
   ```
   python -m autoargue.judging.judge RUN... --banks BANKS/ --components nugget_match --eligibility all_answers \
     --backend classifier --classifier BUNDLE --cache cache.sqlite --out run
   ```
   `--classifier` takes a bundle directory or a Hugging Face repository `org/name[/subfolder]` that holds one; a repository is downloaded into the Hugging Face cache on first use.

   Score with the other components' LLM labels: `--labels run.labels.jsonl llm.labels.jsonl --evaluator nugget_match=<classifier evaluator>`.

## Citation

If you use this evaluation framework in your research, please cite the following two papers:

```bibtex
@misc{walden2025autoarguellmbasedreportgeneration,
      title={Auto-ARGUE: LLM-Based Report Generation Evaluation}, 
      author={William Walden and Marc Mason and Orion Weller and Laura Dietz and John Conroy and Neil Molino and Hannah Recknor and Bryan Li and Gabrielle Kaili-May Liu and Yu Hou and Dawn Lawrie and James Mayfield and Eugene Yang},
      year={2025},
      eprint={2509.26184},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2509.26184}, 
}

@inproceedings{Mayfield2024OnTE,
  title={On the Evaluation of Machine-Generated Reports},
  author={James Mayfield and Eugene Yang and Dawn J Lawrie and Sean MacAvaney and Paul McNamee and Douglas W. Oard and Luca Soldaini and Ian Soboroff and Orion Weller and Efsun Kayi and Kate Sanders and Marc Mason and Noah Hibbler},
  booktitle={Annual International ACM SIGIR Conference on Research and Development in Information Retrieval},
  year={2024},
  url={https://api.semanticscholar.org/CorpusID:269502216}
}
```
