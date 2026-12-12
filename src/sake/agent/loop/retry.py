"""Provider retry/backoff primitives for the ReAct loop."""

import asyncio
from random import uniform

from sake.agent.loop.types import RetryConfig, RuntimeForLoop
from sake.provider.exceptions import LlmError, is_retryable_error


def should_retry_provider_error(
    exc: LlmError,
    attempt: int,
    config: RetryConfig,
) -> bool:
    if attempt >= config.max_attempts:
        return False
    return is_retryable_error(exc)


async def sleep_before_retry(
    runtime: RuntimeForLoop,
    config: RetryConfig,
    attempt: int,
    exc: LlmError,
) -> None:
    delay = retry_delay_seconds(config, attempt, exc)
    await runtime.append_event(
        "loop.provider_retry",
        {
            "attempt": attempt,
            "next_attempt": attempt + 1,
            "delay_seconds": delay,
            "error_type": type(exc).__name__,
            "status_code": getattr(exc, "status_code", None),
        },
    )
    if delay > 0:
        await asyncio.sleep(delay)


def retry_delay_seconds(
    config: RetryConfig,
    attempt: int,
    exc: LlmError,
) -> float:
    retry_after = getattr(exc, "retry_after_seconds", None)
    if retry_after is not None:
        delay = float(retry_after)
        # Cap a server-supplied Retry-After too, so a huge/garbage header
        # cannot wedge a resident agent for an arbitrary duration.
        return min(delay, config.max_delay_seconds)
    delay = config.base_delay_seconds * (2 ** max(0, attempt - 1))
    if config.jitter_seconds > 0:
        delay += uniform(0, config.jitter_seconds)
    # Cap AFTER jitter so max_delay_seconds is a true hard ceiling — jitter must
    # not be able to push the wait past the documented cap.
    return min(delay, config.max_delay_seconds)
