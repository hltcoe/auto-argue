import asyncio
import dataclasses
import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import NamedTuple

from autoargue.components.prompt import DEFAULT_VERSION, Prompt

ENGINE_ARGS_WITHOUT_EFFECT_ON_OUTPUTS = frozenset({
    "gpu_memory_utilization",
    "max_num_seqs",
    "max_num_batched_tokens",
    "swap_space",
    "enforce_eager",
    "disable_log_stats",
    "download_dir",
    "trust_remote_code",
    "distributed_executor_backend",
    "enable_prefix_caching",
})


def evaluator_name(backend: str, model: str, **settings) -> str:
    # settings that are None or empty are left out, so a new output-affecting option leaves the existing evaluator strings (and cache rows) as they are
    described = []
    for name, value in sorted(settings.items()):
        if value in (None, {}, []):
            continue
        if not isinstance(value, (str, int, float)):
            value = json.dumps(value, sort_keys=True, separators=(",", ":"))
        described.append(f"{name}={value}")
    return " ".join([f"{backend}:{model}", *described])


class Judgment(NamedTuple):
    # a backend's answer for one item: error is None on success, else the item failed and value is None
    value: bool | None
    probability: float | None
    raw: str | None
    error: str | None = None

    @classmethod
    def from_completion(cls, text: str, first_token_candidates: list[tuple[str, float]], finish: str) -> "Judgment":
        # finish describes how the completion ended and is appended to a parse error; P(YES) = mass(YES) / (mass(YES) + mass(NO)) on the first token
        try:
            value = Prompt.parse(text)
        except ValueError as error:
            return cls(None, None, text, f"{error}; {finish}")
        mass = {"YES": 0.0, "NO": 0.0}
        for token, logprob in first_token_candidates:
            if token.strip().upper() in mass:
                mass[token.strip().upper()] += math.exp(logprob)
        total = mass["YES"] + mass["NO"]
        return cls(value, mass["YES"] / total if total > 0 else None, text)


class Backend(ABC):
    @abstractmethod
    def evaluator(self, component: str) -> str:
        ...

    @abstractmethod
    def judge(self, component: str, items: list) -> list[Judgment]:
        # one Judgment per item, in order; a successful one always carries raw, because a label with raw None marks one decided without a backend call
        ...

    def content(self, component: str, item) -> dict:
        # what of the item the answer depends on; the cache key is built from it
        return dataclasses.asdict(item)

    def prompt_hash(self, component: str) -> str | None:
        return None


@dataclass(frozen=True)
class StubBackend(Backend):
    answer: bool

    def evaluator(self, component: str) -> str:
        return "stub-yes" if self.answer else "stub-no"

    def judge(self, component: str, items: list) -> list[Judgment]:
        return [Judgment(self.answer, None, "YES" if self.answer else "NO") for _ in items]


class PromptedBackend(Backend):
    # an LLM judge that renders each component's prompt files; subclasses provide evaluator() and the transport in judge()
    def __init__(self, model: str, prompt_versions: dict[str, str] | None, max_tokens: int, top_logprobs: int):
        self.model = model
        self.prompt_versions = prompt_versions or {}
        self.max_tokens = max_tokens
        self.top_logprobs = top_logprobs

    def version(self, component: str) -> str:
        return self.prompt_versions.get(component, DEFAULT_VERSION)

    def content(self, component: str, item) -> dict:
        return item.content(self.version(component))

    def prompt_hash(self, component: str) -> str:
        return Prompt.load(component, self.version(component)).sha256


class HttpBackend(PromptedBackend):
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "EMPTY",
        prompt_versions: dict[str, str] | None = None,
        max_tokens: int = 10,
        top_logprobs: int = 5,
        extra_body: dict | None = None,
        concurrency: int = 16,
        max_retries: int = 5,
        retry_delay: float = 1.0,
        timeout: float = 120.0,
    ):
        import openai  # fail at construction, not at the first chunk, when the package is missing

        super().__init__(model, prompt_versions, max_tokens, top_logprobs)
        self.base_url = base_url
        self.api_key = api_key
        self.extra_body = extra_body or {}
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout = timeout

    def evaluator(self, component: str) -> str:
        return evaluator_name(
            "http", self.model, prompt=self.version(component), temperature=0, max_tokens=self.max_tokens,
            top_logprobs=self.top_logprobs, extra_body=self.extra_body,
        )

    def judge(self, component: str, items: list) -> list[Judgment]:
        return asyncio.run(self.judge_all(component, items))

    async def judge_all(self, component: str, items: list) -> list[Judgment]:
        import openai

        semaphore = asyncio.Semaphore(self.concurrency)
        logprob_options = {"logprobs": True, "top_logprobs": self.top_logprobs} if self.top_logprobs else {}
        answered = 0
        async with openai.AsyncOpenAI(base_url=self.base_url, api_key=self.api_key, max_retries=0, timeout=self.timeout) as client:

            async def judge_one(item):
                nonlocal answered
                system, user = item.prompt(self.version(component))
                messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
                for attempt in range(self.max_retries + 1):
                    try:
                        async with semaphore:
                            response = await client.chat.completions.create(
                                model=self.model, messages=messages, temperature=0, max_tokens=self.max_tokens, extra_body=self.extra_body, **logprob_options
                            )
                        break
                    except openai.APIError as error:
                        retryable = isinstance(error, openai.APIConnectionError) or (
                            isinstance(error, openai.APIStatusError) and (error.status_code == 429 or error.status_code >= 500)
                        )
                        if not retryable or attempt == self.max_retries:
                            return Judgment(None, None, None, f"{type(error).__name__}: {error}")
                        await asyncio.sleep(self.retry_delay * 2**attempt)
                answered += 1
                if answered % 100 == 0:
                    print(f"{component}: {answered} of {len(items)} answered in this chunk", flush=True)
                # a proxy may answer HTTP 200 with an error body instead of a completion: that item fails, the rest of the chunk keeps its answers
                choices = getattr(response, "choices", None)
                if not choices or getattr(choices[0], "message", None) is None:
                    return Judgment(None, None, None, f"malformed response: {'a choice without a message' if choices else 'no choices'} in {response!r:.500}")
                choice = choices[0]
                candidates = choice.logprobs.content[0].top_logprobs if choice.logprobs and choice.logprobs.content else []
                reasoning = "with" if getattr(choice.message, "reasoning_content", None) else "without"
                return Judgment.from_completion(
                    choice.message.content or "", [(candidate.token, candidate.logprob) for candidate in candidates],
                    f"finish_reason={choice.finish_reason}, {reasoning} reasoning_content",
                )

            return await asyncio.gather(*(judge_one(item) for item in items))


class VllmBackend(PromptedBackend):
    def __init__(
        self,
        model: str,
        prompt_versions: dict[str, str] | None = None,
        max_tokens: int = 10,
        top_logprobs: int = 5,
        engine_args: dict | None = None,
        chat_template_kwargs: dict | None = None,
    ):
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        super().__init__(model, prompt_versions, max_tokens, top_logprobs)
        engine_args = engine_args or {}
        self.engine_args_with_effect = {name: value for name, value in engine_args.items() if name not in ENGINE_ARGS_WITHOUT_EFFECT_ON_OUTPUTS}
        self.chat_template_kwargs = chat_template_kwargs or {}
        self.sampling = SamplingParams(
            temperature=0, max_tokens=max_tokens, logprobs=top_logprobs or None, structured_outputs=StructuredOutputsParams(choice=["YES", "NO"])
        )
        self.llm = LLM(model=model, **engine_args)

    def evaluator(self, component: str) -> str:
        return evaluator_name(
            "vllm",
            self.model,
            prompt=self.version(component),
            temperature=0,
            max_tokens=self.max_tokens,
            top_logprobs=self.top_logprobs,
            structured_outputs=["YES", "NO"],
            engine_args=self.engine_args_with_effect,
            chat_template_kwargs=self.chat_template_kwargs,
        )

    def judge(self, component: str, items: list) -> list[Judgment]:
        prompts = [item.prompt(self.version(component)) for item in items]
        conversations = [[{"role": "system", "content": system}, {"role": "user", "content": user}] for system, user in prompts]
        tokenizer = self.llm.get_tokenizer()
        max_model_len = self.llm.model_config.max_model_len
        prompt_lengths = []
        for conversation in conversations:
            text = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True, **self.chat_template_kwargs)
            prompt_lengths.append(len(tokenizer.encode(text, add_special_tokens=False)))
        fitting = [conversation for conversation, length in zip(conversations, prompt_lengths) if length < max_model_len]
        outputs = iter(self.llm.chat(fitting, self.sampling, use_tqdm=False, chat_template_kwargs=self.chat_template_kwargs or None) if fitting else [])
        results = []
        for length in prompt_lengths:
            if length >= max_model_len:
                results.append(Judgment(None, None, None, f"prompt of {length} tokens leaves no room for an answer within max_model_len {max_model_len}"))
                continue
            completion = next(outputs).outputs[0]
            candidates = completion.logprobs[0].values() if completion.logprobs else []
            results.append(Judgment.from_completion(
                completion.text, [(candidate.decoded_token, candidate.logprob) for candidate in candidates], f"finish_reason={completion.finish_reason}"
            ))
        return results
