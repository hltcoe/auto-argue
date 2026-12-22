# autoargue: notes for coding agents

`README.md` is the human-facing how-to and has every command in full. This file tells an agent how to work in the repository.

## What this is
The automatic evaluation codebase for TREC RAGTIME report-generation runs: an LLM (or a trained classifier) judges each report sentence, and the judgments are scored as sentence support and nugget coverage in the ARGUE framework.

## Evaluating RAGTIME runs
Inputs: run files (jsonl, one report per topic), a directory of nugget banks in the ARGUE annotation tool's export format (`<topic>.json`), the report requests (jsonl with `topic_id`, `title`, `background`, `problem_statement`), the document collection (`*-docs.jsonl.gz`), and a file listing the topics to score.

1. `python -m autoargue.records.documents DOCS.jsonl.gz... --runs RUN... --out docs.sqlite` stores the documents the runs cite.
2. `python -m autoargue.judging.judge RUN... --banks BANKS/ --documents docs.sqlite --requests requests.jsonl --eligibility all_answers --backend http --model MODEL --base-url URL --cache cache.sqlite --out PREFIX` writes `PREFIX.labels.jsonl`.
3. `python -m autoargue.evaluation.score --labels PREFIX.labels.jsonl --runs RUN... --banks BANKS/ --topics topics.txt --out DIR` writes per-run score and judgment files into the new directory `DIR`.

Things to know before running:
- `score` needs `--eligibility all_answers` labels; `legacy_score` (the earlier rule settings, `--preset argue-eval-2026`) also takes `reference_filter` labels.
- `http` and `vllm` backends require `--cache`. A run that fails part-way writes `PREFIX.failures.jsonl` and raises; run the same command again and only the missing items are sent.
- `--backend stub-yes` or `stub-no` runs the whole pipeline without a model; use it to check inputs.
- Reports on topics without a bank are skipped by the CLIs, which print the skipped topic ids.
- The model, endpoint, prompt version and eligibility are the caller's choices; the repository fixes none of them. Each label carries an evaluator string naming the model, prompt version and decoding settings that produced it.

## Reproducing the RAGTIME 2026 scores
From the released judgment files, `python -m autoargue.evaluation.score --citation-support <run>.citation_support.jsonl --sentence-nuggets <run>.sentence_nuggets.jsonl --banks NUGGETS/ --topics topics.txt --out DIR` writes a `<run>.scores.tsv` byte-identical to the released one. `README.md` states the scoring rules. Do not expect re-judged labels to reproduce released scores: labels depend on the judge.

The nugget-matching classifiers used for RAGTIME 2026 are at https://huggingface.co/trec-ragtime/2026-nugget-matching-judges and are a classifier bundle that `--classifier` takes by name: `--backend classifier --classifier trec-ragtime/2026-nugget-matching-judges` (one adapter per topic; pass `--topics`, since other topics are refused) or `--classifier trec-ragtime/2026-nugget-matching-judges/all-topics` (one model for any topic). The first use downloads about 2 GB into the Hugging Face cache; a local bundle directory works too. Do not retrain for RAGTIME 2026 topics. The classifier backend needs a CUDA GPU.

## Layout
- `autoargue/records/`: bank, report, label, document store.
- `autoargue/components/`: one module per judgment (attestation, nugget_match, citation_need, first_instance, doc_relevance); prompts in `prompts/<version>/<component>.{system,user}.txt`.
- `autoargue/judging/`: `judge`, backends (HTTP, vLLM in-process, classifier), label cache.
- `autoargue/evaluation/`: `score` (final RAGTIME 2026 rules), `legacy_score`, `agreement` (judge versus human labels).
- `autoargue/formats/`: argue-eval's `judgments.jsonl`, ARGUE annotation-tool dumps.
- `autoargue/tuning/`: training of nugget_match classifiers and per-topic adapters.

## Working on the code
- Tests: `PYTHONPATH=. pytest tests/ -q` (needs pytest, numpy, openai). Tests that need released data or a GPU skip unless their `AUTOARGUE_*` environment variable is set.
- The core depends on numpy only. `openai`, `vllm` and the `classifier` extra are imported only by the backend that needs them.
- `prompts/v1/` is argue-eval's text byte for byte, including trailing spaces; do not let an editor strip whitespace there. A prompt version's files must not change once a cache has labels from it; add a new version directory instead.
- What a component judges lives in its `components/` module; `judge`, `score` and `agreement` do not branch on component names. Rules live in library functions, and `main()` only parses arguments.
