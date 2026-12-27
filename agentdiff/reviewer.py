import logging
import time
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, NoReturn, TypeVar, cast

from anthropic import (
    APIConnectionError,
    APIStatusError,
    AsyncAnthropic,
    NotFoundError,
    RateLimitError,
)
from anthropic.types import Usage
from pydantic import BaseModel, Field, ValidationError

from .config import Settings
from .metrics import (
    COST,
    FINDINGS,
    LLM_ERRORS,
    REVIEW_LATENCY,
    REVIEWS_IN_FLIGHT,
    TOKENS,
)
from .models import Category, Severity
from .observability import review_log_context

logger = logging.getLogger(__name__)

ResponseT = TypeVar("ResponseT", bound=BaseModel)

PROMPT_VERSION = "v1"
MAX_TOKENS = 16000

CACHE_WRITE_FACTOR = 1.25

# US dollars per million tokens: input, output, cache read. DeepSeek is the off-peak
# price of 2026-12-27; it doubles on weekdays at 01-04 and 06-10 UTC.
MODEL_PRICING: dict[str, tuple[float, float, float]] = {
    "claude-opus-5": (5.00, 25.00, 0.50),
    "claude-sonnet-5": (2.00, 10.00, 0.20),
    "claude-haiku-4-5": (1.00, 5.00, 0.10),
    "deepseek-flash": (0.15, 0.60, 0.003),
    "deepseek-v4-pro": (0.66, 1.98, 0.022),
}

SYSTEM_PROMPT = f"""You are an expert software engineer performing a rigorous code review of a git diff.
PROMPT_VERSION: {PROMPT_VERSION}

Analyze the provided unified git diff for concrete, actionable defects only.
Return a JSON object containing a "findings" array. Each finding must contain:
- "file_path": the path of the affected file
- "start_line" and "end_line": the line range in the new file (omit when not applicable)
- "severity": one of "blocker", "major", "minor", "nit"
- "category": one of "correctness", "security", "performance", "maintainability", "test-gap"
- "title": a one-sentence title
- "rationale": an explanation naming the concrete failure scenario this defect causes
- "confidence": a float between 0.0 and 1.0
- "suggested_patch": only when the fix is mechanical, a minimal unified diff with correct
  hunk headers that applies cleanly to the head SHA; omit it otherwise

Report only findings you are reasonably confident about. An empty "findings" array is a
valid response. Do not restate the diff and do not emit any prose outside the JSON object."""


class ReviewFinding(BaseModel):
    file_path: str
    start_line: int | None = None
    end_line: int | None = None
    severity: Severity
    category: Category
    title: str
    rationale: str
    confidence: float = Field(ge=0.0, le=1.0)
    suggested_patch: str | None = None


class ReviewResult(BaseModel):
    findings: list[ReviewFinding]


class LLMError(Exception):
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def _record_and_raise(exc: Exception, model_id: str) -> NoReturn:
    if isinstance(exc, NotFoundError):
        LLM_ERRORS.labels(error_type="not_found").inc()
        raise LLMError(f"model '{model_id}' was not found by the API", 502) from exc
    if isinstance(exc, RateLimitError):
        LLM_ERRORS.labels(error_type="rate_limit").inc()
        raise LLMError(f"Anthropic API rate limit exceeded: {exc}", 429) from exc
    if isinstance(exc, APIStatusError):
        LLM_ERRORS.labels(error_type="api_error").inc()
        raise LLMError(
            f"Anthropic API error {exc.status_code}: {exc.message}", 502
        ) from exc
    if isinstance(exc, APIConnectionError):
        LLM_ERRORS.labels(error_type="connection_error").inc()
        raise LLMError(f"could not connect to the Anthropic API: {exc}", 502) from exc
    if isinstance(exc, ValidationError):
        LLM_ERRORS.labels(error_type="malformed_output").inc()
        raise LLMError("model returned malformed structured output", 502) from exc
    raise exc


@dataclass(frozen=True)
class ReviewOutcome:
    result: ReviewResult
    model_id: str
    estimated_input_tokens: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cost_usd: Decimal
    latency_ms: int


def compute_cost_usd(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> Decimal:
    prices = MODEL_PRICING.get(model_id, (0.0, 0.0, 0.0))
    per_input, per_output, per_cache_read = (Decimal(str(p)) for p in prices)
    total = (
        input_tokens * per_input
        + output_tokens * per_output
        + cache_read_tokens * per_cache_read
        + cache_write_tokens * per_input * Decimal(str(CACHE_WRITE_FACTOR))
    )
    return (total / Decimal(1_000_000)).quantize(Decimal("0.000001"))


def usage_cost_usd(model_id: str, usage: Any) -> Decimal:
    return compute_cost_usd(
        model_id,
        usage.input_tokens,
        usage.output_tokens,
        usage.cache_read_input_tokens or 0,
        getattr(usage, "cache_creation_input_tokens", None) or 0,
    )


class Reviewer:
    def __init__(self, settings: Settings, client: AsyncAnthropic | None = None):
        self.settings = settings
        self._client = client

    @property
    def client(self) -> AsyncAnthropic:
        return self._get_client()

    def _get_client(self) -> AsyncAnthropic:
        if self._client is not None:
            return self._client
        self._client = AsyncAnthropic(
            api_key=self.settings.anthropic_api_key,
            base_url=self.settings.anthropic_base_url,
        )
        return self._client

    def _build_system_text(self, repo_context: str | None) -> str:
        text = SYSTEM_PROMPT
        if repo_context:
            text += (
                "\n\nRepository conventions provided by the caller. Take them into account "
                f"when judging findings and writing patches:\n{repo_context}"
            )
        return text

    def _system_blocks(self, text: str) -> list[dict[str, object]]:
        return [
            {
                "type": "text",
                "text": text,
                "cache_control": {"type": "ephemeral"},
            }
        ]

    async def _estimate_tokens(
        self,
        client: AsyncAnthropic,
        model_id: str,
        system_blocks: list[dict[str, object]],
        messages: list[dict[str, str]],
    ) -> int:
        count = await client.messages.count_tokens(
            model=model_id,
            system=cast(Any, system_blocks),
            messages=cast(Any, messages),
            thinking=cast(Any, {"type": "adaptive"}),
        )
        return count.input_tokens

    async def structured_call(
        self,
        response_model: type[ResponseT],
        system_text: str,
        user_content: str,
        max_tokens: int,
        effort: str | None = None,
    ) -> tuple[ResponseT, Usage]:
        model_id = self.settings.model_id
        client = self.client
        system_blocks = self._system_blocks(system_text)
        messages: list[dict[str, str]] = [{"role": "user", "content": user_content}]
        thinking = {"type": "adaptive"}
        effort = effort or self.settings.effort
        try:
            if self.settings.anthropic_base_url:
                # Other providers ignore output_format, but they do follow a forced tool call.
                response = await client.messages.create(
                    model=model_id,
                    max_tokens=max_tokens,
                    output_config=cast(Any, {"effort": effort}),
                    system=cast(Any, system_blocks),
                    messages=cast(Any, messages),
                    tools=cast(
                        Any,
                        [
                            {
                                "name": "report",
                                "description": "Return the result.",
                                "input_schema": response_model.model_json_schema(),
                            }
                        ],
                    ),
                    tool_choice={"type": "tool", "name": "report"},
                )
                reports = [b.input for b in response.content if b.type == "tool_use"]
                if not reports:
                    raise LLMError("model returned no structured output")
                result = response_model.model_validate(reports[0])
                usage = response.usage
            elif hasattr(client.messages, "parse"):
                parsed = await client.messages.parse(
                    model=model_id,
                    max_tokens=max_tokens,
                    thinking=cast(Any, thinking),
                    output_config=cast(Any, {"effort": effort}),
                    output_format=response_model,
                    system=cast(Any, system_blocks),
                    messages=cast(Any, messages),
                )
                if parsed.parsed_output is None:
                    raise LLMError("model returned no structured output")
                result = parsed.parsed_output
                usage = parsed.usage
            else:
                response = await client.messages.create(
                    model=model_id,
                    max_tokens=max_tokens,
                    thinking=cast(Any, thinking),
                    output_config=cast(
                        Any,
                        {
                            "format": {
                                "type": "json_schema",
                                "schema": response_model.model_json_schema(),
                            },
                            "effort": effort,
                        },
                    ),
                    system=cast(Any, system_blocks),
                    messages=cast(Any, messages),
                )
                text = "".join(
                    block.text for block in response.content if block.type == "text"
                )
                if not text.strip():
                    raise LLMError("model returned an empty response")
                result = response_model.model_validate_json(text)
                usage = response.usage
        except (NotFoundError, RateLimitError, APIStatusError, APIConnectionError, ValidationError) as exc:
            _record_and_raise(exc, model_id)

        TOKENS.labels(model=model_id, kind="input").inc(usage.input_tokens)
        TOKENS.labels(model=model_id, kind="output").inc(usage.output_tokens)
        TOKENS.labels(model=model_id, kind="cache_read").inc(
            usage.cache_read_input_tokens or 0
        )
        COST.labels(model=model_id).inc(float(usage_cost_usd(model_id, usage)))
        return result, usage

    async def review(
        self,
        diff: str,
        repo_context: str | None = None,
        run_id: object | None = None,
    ) -> ReviewOutcome:
        started = time.monotonic()
        model_id = self.settings.model_id
        REVIEWS_IN_FLIGHT.inc()
        with review_log_context(
            run_id=run_id, model=model_id, prompt_version=PROMPT_VERSION
        ):
            try:
                system_text = self._build_system_text(repo_context)
                client = self.client
                system_blocks = self._system_blocks(system_text)
                messages: list[dict[str, str]] = [{"role": "user", "content": diff}]

                try:
                    estimated_input_tokens = await self._estimate_tokens(
                        client, model_id, system_blocks, messages
                    )
                except (
                    NotFoundError,
                    RateLimitError,
                    APIStatusError,
                    APIConnectionError,
                ) as exc:
                    _record_and_raise(exc, model_id)

                result, usage = await self.structured_call(
                    ReviewResult, system_text, diff, MAX_TOKENS
                )

                latency_ms = int((time.monotonic() - started) * 1000)
                input_tokens = usage.input_tokens
                output_tokens = usage.output_tokens
                cache_read_tokens = usage.cache_read_input_tokens or 0
                cost_usd = usage_cost_usd(model_id, usage)

                REVIEW_LATENCY.labels(
                    model=model_id, prompt_version=PROMPT_VERSION
                ).observe(time.monotonic() - started)
                for finding in result.findings:
                    FINDINGS.labels(
                        severity=finding.severity.value,
                        category=finding.category.value,
                    ).inc()

                logger.info(
                    "review complete model=%s findings=%d tokens_in=%d tokens_out=%d cache_read=%d cost_usd=%s latency_ms=%d",
                    model_id,
                    len(result.findings),
                    input_tokens,
                    output_tokens,
                    cache_read_tokens,
                    cost_usd,
                    latency_ms,
                )
            finally:
                REVIEWS_IN_FLIGHT.dec()

        return ReviewOutcome(
            result=result,
            model_id=model_id,
            estimated_input_tokens=estimated_input_tokens,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
        )
