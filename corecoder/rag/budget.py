"""Token accounting, provider retries and resource limits for research calls."""

from __future__ import annotations

import copy
import json
import math
import time
from email.utils import parsedate_to_datetime

import tiktoken
from openai import APIConnectionError, APIError, APITimeoutError, RateLimitError

from ..llm import LLM

_ENCODING = None


class RunStopped(RuntimeError):
    """A configured resource limit was reached."""


def _tokens(value) -> int:
    global _ENCODING
    if _ENCODING is None:
        _ENCODING = tiktoken.get_encoding("cl100k_base")
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return len(_ENCODING.encode(text, disallowed_special=()))


def _model_input_tokens(messages, tools):
    """Estimate images separately; base64 bytes are not ordinary text tokens."""
    bounded, images = [], 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    images += 1
                    parts.append({"type": "image_input"})
                else:
                    parts.append(part)
            bounded.append({**message, "content": parts})
        else:
            bounded.append(message)
    # shortcut: conservative 8192-token image reserve, not a provider-independent hard token bound.
    return _tokens({"messages": bounded, "tools": tools}) + images * 8192, images


def _retry_delay(exc, attempt):
    """Honor provider cooldowns without recording response bodies or headers."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", {})
    for header, scale in (("retry-after-ms", 0.001), ("retry-after", 1)):
        value = headers.get(header)
        if value is None:
            continue
        try:
            delay = float(value) * scale
        except (TypeError, ValueError):
            if header != "retry-after":
                continue
            try:
                delay = parsedate_to_datetime(value).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                continue
        if math.isfinite(delay) and delay >= 0:
            return delay, header
    return float(2**attempt), "exponential_backoff"


class _BudgetLLM:
    """Account for every request, including ContextManager summary requests."""

    def __init__(self, runner, model=None):
        self.runner = runner
        self.model_override = model

    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        with self.runner._model_lock:
            return self._chat(messages, tools, on_token, on_reasoning)

    def _chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        r = self.runner
        with r._lock:
            r._check_time()
            if r.usage["model_calls"] >= r.max_calls:
                raise RunStopped("model_call_limit")
            input_tokens, image_count = _model_input_tokens(messages, tools)
            estimated_input = math.ceil(input_tokens * 1.2) + 32
            reserve = estimated_input + r.max_output_tokens
            if r.usage["accounted_tokens"] + reserve > r.max_total_tokens:
                raise RunStopped("token_limit")
            if r.max_cost is not None:
                projected = (
                    r.usage["estimated_cost"]
                    + (estimated_input * r.input_price + r.max_output_tokens * r.output_price) / 1_000_000
                )
                if projected > r.max_cost:
                    raise RunStopped("cost_limit")
            r.usage["model_calls"] += 1
            call = r.usage["model_calls"]
        start = time.monotonic()
        r._event(
            "model_start",
            call=call,
            estimated_input_tokens=estimated_input,
            reserved_output_tokens=r.max_output_tokens,
            tool_schemas=len(tools or []),
            image_count=image_count,
        )

        def token(text):
            r._check_time()
            if on_token:
                on_token(text)

        def reasoning(_text):
            r._check_time()

        # Copy configuration so one session cannot change another's output cap.
        backend = copy.copy(self.model_override if self.model_override is not None else r.llm)
        if isinstance(getattr(backend, "extra", None), dict):
            backend.extra = dict(backend.extra)
            parameter = "max_completion_tokens" if "max_completion_tokens" in backend.extra else "max_tokens"
            backend.extra[parameter] = r.max_output_tokens
            if parameter == "max_completion_tokens":
                backend.extra.pop("max_tokens", None)
            timeout = backend.extra.get("timeout", 30.0)
            timeout = float(timeout) if isinstance(timeout, (int, float)) else 30.0
            backend.extra["timeout"] = max(0.1, min(timeout, r._remaining()))
        client = getattr(backend, "client", None)
        if client is not None and hasattr(client, "with_options"):
            backend.client = client.with_options(timeout=max(0.1, min(30.0, r._remaining())), max_retries=0)
        pending_usage = True

        def charge_unreported():
            nonlocal pending_usage
            if not pending_usage:
                return
            with r._lock:
                r.usage["unreported_calls"] += 1
                r.usage["accounted_tokens"] += reserve
                if r.usage["estimated_cost"] is not None:
                    r.usage["estimated_cost"] += (
                        estimated_input * r.input_price + r.max_output_tokens * r.output_price
                    ) / 1_000_000
            pending_usage = False

        if isinstance(backend, LLM) and client is not None:
            attempts = 0

            def bounded_stream(stream):
                try:
                    for event in stream:
                        r._check_time()
                        yield event
                finally:
                    if hasattr(stream, "close"):
                        stream.close()

            def attempt_request(params):
                nonlocal attempts, pending_usage
                if attempts:
                    charge_unreported()
                    with r._lock:
                        r._check_time()
                        if r.usage["model_calls"] >= r.max_calls:
                            raise RunStopped("model_call_limit")
                        if r.usage["accounted_tokens"] + reserve > r.max_total_tokens:
                            raise RunStopped("token_limit")
                        if (
                            r.max_cost is not None
                            and r.usage["estimated_cost"]
                            + (estimated_input * r.input_price + r.max_output_tokens * r.output_price) / 1_000_000
                            > r.max_cost
                        ):
                            raise RunStopped("cost_limit")
                        r.usage["model_calls"] += 1
                    r._event("model_retry", call=r.usage["model_calls"], retry_of=call)
                r._check_time()
                attempts += 1
                pending_usage = True
                r.usage["provider_attempts"] += 1
                params = dict(params)
                params["timeout"] = max(0.1, min(30.0, r._remaining(), float(params.get("timeout", 30))))
                response = backend.client.chat.completions.create(**params)
                return bounded_stream(response) if params.get("stream") else response

            def request(params, max_retries=3):
                for attempt in range(max_retries):
                    try:
                        return attempt_request(params)
                    except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                        if attempt == max_retries - 1:
                            raise
                        delay, reason = _retry_delay(exc, attempt)
                        error_type = type(exc).__name__
                        status = getattr(exc, "status_code", None)
                    except APIError as exc:
                        status = getattr(exc, "status_code", None)
                        if not status or status < 500 or attempt == max_retries - 1:
                            raise
                        delay, reason = _retry_delay(exc, attempt)
                        error_type = type(exc).__name__
                    r._check_time()
                    wait = min(delay, max(0, r._remaining()))
                    r._event(
                        "model_retry_wait",
                        error_type=error_type,
                        status_code=status,
                        wait_seconds=wait,
                        requested_seconds=delay,
                        reason=reason,
                    )
                    if delay >= r._remaining():
                        # Never retry earlier than requested merely to fit a task deadline.
                        r._stopped_reason = "time_limit"
                        raise RunStopped("time_limit")
                    time.sleep(wait)
                    r._check_time()

            # Preserve provider adaptation/stream retry in LLM.chat, but expose
            # every retry to this budget rather than nesting invisible retries.
            backend._call_with_retry = request
        try:
            response = backend.chat(messages=messages, tools=tools, on_token=token, on_reasoning=reasoning)
        except Exception as exc:
            # Remote errors can include headers, URLs or provider response bodies.
            charge_unreported()
            r._event("model_error", call=call, error_type=type(exc).__name__, elapsed=time.monotonic() - start)
            raise
        prompt = max(0, int(response.prompt_tokens or 0))
        completion = max(0, int(response.completion_tokens or 0))
        reported = prompt + completion > 0
        with r._lock:
            r.usage["prompt_tokens"] += prompt
            r.usage["completion_tokens"] += completion
            r.usage["accounted_tokens"] += prompt + completion if reported else reserve
            if not reported:
                r.usage["unreported_calls"] += 1
            if r.usage["estimated_cost"] is not None:
                r.usage["estimated_cost"] += (
                    (prompt if reported else estimated_input) * r.input_price
                    + (completion if reported else r.max_output_tokens) * r.output_price
                ) / 1_000_000
        r._event(
            "model_end",
            call=call,
            prompt_tokens=prompt,
            completion_tokens=completion,
            usage_reported=reported,
            elapsed=time.monotonic() - start,
            tool_calls=[tc.name for tc in response.tool_calls],
        )
        r._check_time()
        if r.usage["accounted_tokens"] > r.max_total_tokens:
            raise RunStopped("token_limit")
        if r.max_cost is not None and r.usage["estimated_cost"] > r.max_cost:
            raise RunStopped("cost_limit")
        return response
