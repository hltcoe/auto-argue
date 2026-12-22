import argparse
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from autoargue.components import attestation, citation_need, doc_relevance, first_instance, nugget_match
from autoargue.components.prompt import DEFAULT_VERSION, Prompt
from autoargue.formats.argue_eval import write_judgments
from autoargue.judging.backend import Backend, HttpBackend, Judgment, StubBackend, VllmBackend
from autoargue.judging.cache import LabelCache
from autoargue.judging.classifier import ClassifierBackend
from autoargue.records.bank import NuggetBank
from autoargue.records.documents import DocumentStore
from autoargue.records.label import KEY_FIELDS, Label
from autoargue.records.report import Report, Request


class JudgingFailed(RuntimeError):
    # some items got no answer; failures are the records written to the failures file, one per failed item
    def __init__(self, message: str, failures: list[dict]):
        super().__init__(message)
        self.failures = failures


def judge_items(
    component: str,
    items: list,
    backend: Backend,
    cache: LabelCache | None = None,
    chunk_size: int = 1000,
    call_limit: int | None = None,
    failures_path: Path | None = None,
) -> list[Judgment]:
    # one Judgment per item, in order. With a cache, items of equal content share one key, one call and one row; successes are cached chunk
    # by chunk, so a re-run after a failure sends only the failed items. call_limit: refuse before calling the backend more often
    evaluator = backend.evaluator(component)
    if cache is not None and backend.prompt_hash(component) is not None:
        cache.register_prompt(component, evaluator, backend.prompt_hash(component))
    # without a cache every item is its own key, so identical content is judged once per item
    keys = [LabelCache.content_key(component, backend.content(component, item)) for item in items] if cache is not None else list(range(len(items)))
    distinct = dict(zip(keys, items))
    answers = {key: Judgment(*cached) for key, cached in cache.get(component, evaluator, list(distinct)).items()} if cache is not None else {}
    cache_hits = len(answers)
    missing = [key for key in distinct if key not in answers]
    if call_limit is not None and len(missing) > call_limit:
        raise RuntimeError(f"{component}: {len(missing):,} backend calls needed, over the call limit of {call_limit:,}; nothing was sent")
    failures = []
    calls = 0
    stopped = ""
    for start in range(0, len(missing), chunk_size):
        chunk = missing[start:start + chunk_size]
        judgments = backend.judge(component, [distinct[key] for key in chunk])
        calls += len(chunk)
        if len(judgments) != len(chunk):
            raise ValueError(f"{evaluator} returned {len(judgments)} answers for {len(chunk)} {component} items")
        succeeded = {key: judgment for key, judgment in zip(chunk, judgments) if judgment.error is None}
        failures += [
            {"component": component, "content_key": LabelCache.content_key(component, backend.content(component, distinct[key])), "error": judgment.error, "raw": judgment.raw}
            for key, judgment in zip(chunk, judgments)
            if judgment.error is not None
        ]
        if cache is not None:
            cache.put(component, evaluator, {key: judgment[:3] for key, judgment in succeeded.items()})
        answers |= succeeded
        if len(missing) > chunk_size:
            print(f"{component}: {start + len(chunk):,} of {len(missing):,} judged, {len(failures)} failed", flush=True)
        if not succeeded:
            stopped = f"; every item of a {len(chunk)}-item chunk failed, so judging stopped there"
            break
    without_probability = sum(1 for key in keys if key in answers and answers[key].probability is None)
    print(f"{component}: {len(items)} items, {len(distinct)} to judge, {cache_hits} cache hits, {calls} backend calls, "
          f"{len(failures)} failed, {without_probability} without probability", flush=True)
    if failures:
        if failures_path is not None:
            with open(failures_path, "w", encoding="utf-8") as jsonl:
                jsonl.writelines(json.dumps(failure, ensure_ascii=False) + "\n" for failure in failures)
        written = f"written to {failures_path}" if failures_path is not None else "not written to a file (no failures_path); the records are on JudgingFailed.failures"
        rerun = "successes are cached, so a re-run sends only the failures" if cache is not None else "no cache, so a re-run sends every item again"
        raise JudgingFailed(f"{len(failures)} {component} items failed (first: {failures[0]['error']}){stopped}; {written}; {rerun}", failures)
    return [answers[key] for key in keys]


def judge(
    reports: list[Report],
    banks: dict[str, NuggetBank],
    backend: Backend,
    eligibility: str,
    cache: LabelCache | None = None,
    components: tuple[str, ...] = tuple(KEY_FIELDS),
    chunk_size: int = 1000,
    documents: DocumentStore | None = None,
    failures_path: Path | None = None,
    requests: dict[str, Request] | None = None,
    only: set[tuple] | None = None,
    call_limit: int | None = None,
) -> list[Label]:
    # only: judge just these Label.key tuples (labels that need no call, e.g. a missing cited document, still come back);
    # call_limit: refuse before calling the backend more often
    if not set(components) <= KEY_FIELDS.keys():
        raise ValueError(f"unknown components {sorted(set(components) - KEY_FIELDS.keys())}; one of {list(KEY_FIELDS)}")
    if only is not None and len(set(components)) > 1:
        raise ValueError(f"only needs exactly one component, got {[component for component in KEY_FIELDS if component in components]}: label keys differ "
                         f"in shape per component, and only on citation_need would leave first_instance without the labels it needs")
    if "first_instance" in components and "citation_need" not in components:
        raise ValueError("first_instance needs citation_need labels; add citation_need (with a cache it costs no backend calls)")
    topics_without_bank = {report.topic_id for report in reports} - banks.keys()
    if topics_without_bank:
        raise ValueError(f"no nugget bank for topics {sorted(topics_without_bank)}")
    duplicates = sorted(key for key, count in Counter((report.run_id, report.topic_id) for report in reports).items() if count > 1)
    if duplicates:
        raise ValueError(f"more than one report for (run, topic) {duplicates}")
    if requests is not None and {report.topic_id for report in reports} - requests.keys():
        raise ValueError(f"topics missing from the requests: {sorted({report.topic_id for report in reports} - requests.keys())}")
    if "attestation" in components:
        if documents is None:
            raise ValueError("attestation needs a document store")
        cited_docs = sorted({doc_id for report in reports for sentence in report.sentences for doc_id in sentence.citations})
        document_texts = attestation.document_texts(documents, cited_docs)

    labels = []
    # in KEY_FIELDS order, so citation_need labels exist when first_instance needs them
    for component in KEY_FIELDS:
        if component not in components:
            continue
        if component == "doc_relevance":
            relevance = doc_relevance.labels(reports, banks)
            labels += relevance
            print(f"{component}: {len(relevance)} (topic, doc) pairs looked up in the banks", flush=True)
            continue
        if component == "attestation":
            print(f"{component}: {len(cited_docs) - len(document_texts)} of {len(cited_docs)} cited documents are missing from the collection or empty; "
                  f"their labels are False without a backend call", flush=True)
            units = [unit for report in reports for unit in attestation.units(report, document_texts)]
        elif component == "citation_need":
            units = [unit for report in reports for unit in citation_need.units(report, None if requests is None else requests[report.topic_id])]
        elif component == "first_instance":
            needs_citation = {label.key: label.value for label in labels if label.component == "citation_need"}
            units = [unit for report in reports for unit in first_instance.units(report, needs_citation)]
        else:
            units = [unit for report in reports
                     for unit in nugget_match.units(report, banks[report.topic_id], eligibility, None if requests is None else requests[report.topic_id])]

        evaluator = backend.evaluator(component)
        decided = [(key, verdict) for key, verdict in units if isinstance(verdict, bool)]
        pending = [(key, item) for key, item in units if not isinstance(item, bool) and (only is None or key in only)]
        judgments = judge_items(component, [item for _, item in pending], backend, cache, chunk_size, call_limit, failures_path)
        component_labels = [Label.from_key(component, key, verdict, evaluator) for key, verdict in decided]
        component_labels += [Label.from_key(component, key, judgment.value, evaluator, judgment.probability, judgment.raw)
                             for (key, _), judgment in zip(pending, judgments)]
        labels += component_labels
        print(f"{component}: {len(component_labels)} labels", flush=True)
    return labels


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(prog="python -m autoargue.judging.judge", description="Judge run reports against nugget banks.")
    parser.add_argument("runs", nargs="+", type=Path, help="report-generation run files (jsonl, one report per topic)")
    parser.add_argument("--banks", type=Path, required=True, help="directory of nugget banks in the annotation tool's export format")
    parser.add_argument("--documents", type=Path, help="document store from python -m autoargue.records.documents; required for attestation")
    parser.add_argument("--backend", choices=["stub-yes", "stub-no", "http", "vllm", "classifier"], required=True)
    parser.add_argument("--eligibility", choices=nugget_match.ELIGIBILITIES, required=True, help="which answers nugget_match judges per sentence: those whose references the sentence cites (none if it cites nothing), or all")
    parser.add_argument("--cache", type=Path, help="SQLite label cache; without it every item goes to the backend")
    parser.add_argument("--out", required=True, help="writes OUT.labels.jsonl, and OUT.failures.jsonl when items fail")
    parser.add_argument("--legacy-dir", type=Path, help="also writes LEGACY_DIR/<run_id>.judgments.jsonl in argue-eval's format, one file per run")
    parser.add_argument("--components", nargs="+", choices=list(KEY_FIELDS), default=list(KEY_FIELDS))
    parser.add_argument("--topics", nargs="+", help="judge only these topic ids")
    parser.add_argument("--model", help="http, vllm: model name or path")
    parser.add_argument("--prompt-version", nargs="+", metavar="VERSION|COMPONENT=VERSION",
                        help=f"http, vllm: one version for every component, or COMPONENT=VERSION pairs (others {DEFAULT_VERSION}); available: {' '.join(Prompt.versions())}")
    parser.add_argument("--requests", type=Path, help="report requests (jsonl: topic_id, title, background, problem_statement); required when a prompt names them")
    parser.add_argument("--max-tokens", type=int, help="http, vllm (default 10)")
    parser.add_argument("--top-logprobs", type=int, help="http, vllm: first-token candidates for P(YES); 0 turns logprobs off (default 5)")
    parser.add_argument("--base-url", help="http: OpenAI-compatible endpoint, e.g. http://host:4000/v1")
    parser.add_argument("--api-key-env", help="http: name of the environment variable holding the API key (default: a placeholder key)")
    parser.add_argument("--concurrency", type=int, help="http: requests in flight (default 16)")
    parser.add_argument("--extra-body", type=json.loads, help="http: JSON merged into each request, e.g. vLLM structured_outputs or chat_template_kwargs")
    parser.add_argument("--engine-args", type=json.loads, help="vllm: JSON keyword arguments for vllm.LLM")
    parser.add_argument("--chat-template-kwargs", type=json.loads, help='vllm: JSON for LLM.chat, e.g. {"enable_thinking": false}')
    parser.add_argument("--classifier", type=Path, help="classifier: bundle directory (classifier.json) from python -m autoargue.tuning.train_classifier or train_topic_adapters, "
                                                           "or a Hugging Face repository org/name[/subfolder] holding one")
    args = parser.parse_args(argv)

    backend_options = {
        "stub-yes": set(),
        "stub-no": set(),
        "http": {"model", "prompt_version", "max_tokens", "top_logprobs", "base_url", "api_key_env", "concurrency", "extra_body"},
        "vllm": {"model", "prompt_version", "max_tokens", "top_logprobs", "engine_args", "chat_template_kwargs"},
        "classifier": {"classifier"},
    }
    given = {option for option in set().union(*backend_options.values()) if getattr(args, option) is not None}
    if given - backend_options[args.backend]:
        not_taken = ", ".join("--" + option.replace("_", "-") for option in sorted(given - backend_options[args.backend]))
        parser.error(f"--backend {args.backend} does not take {not_taken}")
    if args.backend in ("http", "vllm") and args.model is None:
        parser.error(f"--backend {args.backend} needs --model")
    if args.backend == "http" and args.base_url is None:
        parser.error("--backend http needs --base-url")
    if args.backend == "classifier" and args.classifier is None:
        parser.error("--backend classifier needs --classifier")
    if "attestation" in args.components and (args.documents is None or not args.documents.exists()):
        parser.error("attestation needs --documents pointing to an existing document store")
    if args.backend in ("http", "vllm", "classifier") and args.cache is None:
        parser.error(f"--backend {args.backend} needs --cache, so a failure never loses the calls that succeeded")
    if args.api_key_env is not None and args.api_key_env not in os.environ:
        parser.error(f"--api-key-env {args.api_key_env}: the environment variable is not set")
    prompted = [component for component in args.components if component != "doc_relevance"]
    if args.prompt_version is None:
        prompt_versions = {}
    elif len(args.prompt_version) == 1 and "=" not in args.prompt_version[0]:
        prompt_versions = dict.fromkeys(prompted, args.prompt_version[0])
    elif all("=" in choice for choice in args.prompt_version):
        prompt_versions = dict(choice.split("=", 1) for choice in args.prompt_version)
    else:
        parser.error("--prompt-version takes one VERSION, or COMPONENT=VERSION pairs")
    for component, version in prompt_versions.items():
        if component not in prompted:
            parser.error(f"--prompt-version {component}={version}: {component} is not a judged component of this run")
    if args.backend in ("http", "vllm"):
        for component in prompted:
            version = prompt_versions.get(component, DEFAULT_VERSION)
            try:
                fields = Prompt.load(component, version).fields
            except (OSError, ValueError) as error:
                parser.error(f"prompt {version}/{component}: {error}")
            if component in ("nugget_match", "citation_need") and fields.intersection(Request.FIELDS) and args.requests is None:
                parser.error(f"the {component} prompt {version} names {sorted(fields.intersection(Request.FIELDS))}; give --requests")

    banks = NuggetBank.load_export_dir(args.banks)
    reports = Report.load_runs(args.runs)
    topics_without_bank = sorted({report.topic_id for report in reports} - banks.keys())
    if topics_without_bank:
        skipped = sum(report.topic_id not in banks for report in reports)
        print(f"skipping {skipped} reports on topics without a nugget bank: {' '.join(topics_without_bank)}", flush=True)
    reports = [report for report in reports if report.topic_id in banks]
    if args.topics:
        unavailable = sorted(set(args.topics) - {report.topic_id for report in reports})
        if unavailable:
            raise ValueError(f"--topics {' '.join(unavailable)}: no reports with a nugget bank for these topics")
        reports = [report for report in reports if report.topic_id in args.topics]
        print(f"--topics keeps {len(reports)} reports", flush=True)
    if not reports:
        raise ValueError("no reports left to judge")

    options = {option: getattr(args, option) for option in given - {"prompt_version"}} | ({"prompt_versions": prompt_versions} if prompt_versions else {})
    if args.backend == "http":
        api_key = os.environ[options.pop("api_key_env")] if "api_key_env" in options else "EMPTY"
        backend = HttpBackend(api_key=api_key, **options)
    elif args.backend == "vllm":
        backend = VllmBackend(**options)
    elif args.backend == "classifier":
        backend = ClassifierBackend(args.classifier)
    else:
        backend = StubBackend(args.backend == "stub-yes")
    print(f"judging {len(reports)} reports", flush=True)
    for component in prompted:
        print(f"  {component} evaluator: {backend.evaluator(component)!r}, prompt sha256 {backend.prompt_hash(component)}", flush=True)

    cache = LabelCache(args.cache) if args.cache else None
    documents = DocumentStore(args.documents) if args.documents else None
    failures_path = Path(f"{args.out}.failures.jsonl")
    if failures_path.exists():
        # the failures of an earlier run must not pass for this run's; the file is renamed, never overwritten or deleted
        superseded = Path(f"{failures_path}.deprecated-superseded-{datetime.now(timezone.utc):%Y%m%dT%H%M%S.%fZ}")
        if superseded.exists():
            raise FileExistsError(f"{superseded} exists; not renaming {failures_path} onto it")
        failures_path.rename(superseded)
        print(f"renamed the failures file of an earlier run to {superseded}", flush=True)
    requests = Request.load_jsonl(args.requests) if args.requests else None
    labels = judge(reports, banks, backend, args.eligibility, cache, tuple(args.components), documents=documents, failures_path=failures_path, requests=requests)
    for store in (cache, documents):
        if store is not None:
            store.close()
    Label.save_jsonl(labels, f"{args.out}.labels.jsonl")
    print(f"wrote {len(labels)} labels to {args.out}.labels.jsonl", flush=True)
    if args.legacy_dir:
        args.legacy_dir.mkdir(parents=True, exist_ok=True)
        for run_id in sorted({report.run_id for report in reports}):
            run_reports = [report for report in reports if report.run_id == run_id]
            run_labels = [label for label in labels if label.run_id in (run_id, None)]
            write_judgments(args.legacy_dir / f"{run_id}.judgments.jsonl", run_reports, run_labels, banks)
        print(f"wrote one judgments.jsonl per run to {args.legacy_dir}", flush=True)


if __name__ == "__main__":
    main()
