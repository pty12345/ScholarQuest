import asyncio
import math
import random
import time
from typing import Any, Callable, Iterable, Optional, Tuple, Type

import httpx


_DEFAULT_RETRY_STATUS_CODES = {429, 500, 502, 503, 504}


def _compute_backoff_seconds(
    attempt: int,
    *,
    initial_backoff: float,
    max_backoff: float,
    jitter: float,
) -> float:
    """
    Exponential backoff with jitter.
    attempt=0 means first retry wait, attempt=1 means second retry wait, ...
    """
    base = min(max_backoff, initial_backoff * (2**attempt))
    if jitter <= 0:
        return base
    lo = max(0.0, 1.0 - jitter)
    hi = 1.0 + jitter
    return base * random.uniform(lo, hi)


def _parse_retry_after_seconds(headers: httpx.Headers) -> Optional[float]:
    # Retry-After can be seconds or an HTTP date; we only support seconds here.
    value = headers.get("Retry-After")
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


async def httpx_request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    semaphore: Optional[asyncio.Semaphore] = None,
    max_retries: int = 3,
    retry_status_codes: Iterable[int] = _DEFAULT_RETRY_STATUS_CODES,
    retry_exceptions: Tuple[Type[BaseException], ...] = (httpx.RequestError, httpx.TimeoutException),
    initial_backoff: float = 0.5,
    max_backoff: float = 8.0,
    jitter: float = 0.2,
    attempt_callback: Optional[Callable[[dict[str, Any]], None]] = None,
    **kwargs: Any,
) -> httpx.Response:
    """
    Wrap httpx.AsyncClient.request with retries.

    Fix: Always release the connection on success by reading the full body and closing the response.
    This prevents connection pool exhaustion caused by unclosed responses.

    Notes:
    - Retries on network/timeout exceptions, and on retry_status_codes (e.g. 429/5xx).
    - max_retries means "extra tries" (total attempts = max_retries + 1).
    - If server returns Retry-After (seconds), it takes precedence.
    - If caller passes stream=True, we will NOT auto-read/close; caller must manage the response.
    - attempt_callback receives one terminal record per HTTP attempt, including
      scheduled versus actual retry sleep and cancellation phase/timing.
    """
    retry_status_set = set(retry_status_codes)
    last_exc: Optional[BaseException] = None
    stream = bool(kwargs.get("stream", False))

    for attempt in range(max_retries + 1):
        attempt_started = time.perf_counter()
        semaphore_wait_seconds = 0.0
        wait_started: Optional[float] = None
        request_started: Optional[float] = None
        retry_sleep_started: Optional[float] = None
        retry_delay_scheduled_seconds = 0.0
        retry_sleep_seconds = 0.0
        request_duration_seconds = 0.0
        retry_was_scheduled = False
        acquired = False
        status_code: Optional[int] = None
        phase = "semaphore_wait" if semaphore is not None else "request"

        def emit_attempt(
            *,
            outcome: str,
            retry_scheduled: bool,
            error: Optional[BaseException] = None,
            cancelled_phase: Optional[str] = None,
        ) -> None:
            if attempt_callback is None:
                return
            record: dict[str, Any] = {
                "http_attempt_index": attempt + 1,
                "outcome": outcome,
                "status_code": status_code,
                "retry_scheduled": retry_scheduled,
                "retry_delay_scheduled_seconds": retry_delay_scheduled_seconds,
                "retry_sleep_seconds": retry_sleep_seconds,
                "semaphore_wait_seconds": semaphore_wait_seconds,
                "request_duration_seconds": request_duration_seconds,
                "attempt_duration_seconds": time.perf_counter() - attempt_started,
            }
            if error is not None:
                record.update(error_type=type(error).__name__, error=str(error))
            if cancelled_phase is not None:
                record["cancelled_phase"] = cancelled_phase
            attempt_callback(record)

        try:
            if semaphore is not None:
                wait_started = time.perf_counter()
                await semaphore.acquire()
                acquired = True
                semaphore_wait_seconds = time.perf_counter() - wait_started
            phase = "request"
            request_started = time.perf_counter()
            try:
                resp = await client.request(method, url, **kwargs)
            finally:
                if acquired:
                    semaphore.release()
                    acquired = False
            status_code = resp.status_code

            if resp.status_code in retry_status_set and attempt < max_retries:
                phase = "response_body"
                try:
                    await resp.aread()
                finally:
                    await resp.aclose()
                request_duration_seconds = time.perf_counter() - request_started

                retry_after = _parse_retry_after_seconds(resp.headers)
                retry_delay_scheduled_seconds = (
                    retry_after if retry_after is not None else _compute_backoff_seconds(
                        attempt,
                        initial_backoff=initial_backoff,
                        max_backoff=max_backoff,
                        jitter=jitter,
                    )
                )
                retry_was_scheduled = True
                phase = "retry_sleep"
                retry_sleep_started = time.perf_counter()
                await asyncio.sleep(retry_delay_scheduled_seconds)
                retry_sleep_seconds = time.perf_counter() - retry_sleep_started
                emit_attempt(outcome="response", retry_scheduled=True)
                continue

            if stream:
                request_duration_seconds = time.perf_counter() - request_started
                emit_attempt(outcome="response", retry_scheduled=False)
                return resp

            phase = "response_body"
            try:
                await resp.aread()
            finally:
                await resp.aclose()
            request_duration_seconds = time.perf_counter() - request_started
            emit_attempt(outcome="response", retry_scheduled=False)
            return resp
        except asyncio.CancelledError as exc:
            now = time.perf_counter()
            if acquired:
                semaphore.release()
                acquired = False
            if wait_started is not None and request_started is None:
                semaphore_wait_seconds = now - wait_started
            if request_started is not None and request_duration_seconds == 0.0:
                request_duration_seconds = now - request_started
            if retry_sleep_started is not None:
                retry_sleep_seconds = now - retry_sleep_started
            emit_attempt(
                outcome="cancelled",
                retry_scheduled=retry_was_scheduled,
                error=exc,
                cancelled_phase=phase,
            )
            raise
        except retry_exceptions as e:
            last_exc = e
            retry_scheduled = attempt < max_retries
            if request_started is not None:
                request_duration_seconds = time.perf_counter() - request_started
            retry_delay_scheduled_seconds = (_compute_backoff_seconds(
                attempt, initial_backoff=initial_backoff,
                max_backoff=max_backoff, jitter=jitter,
            ) if retry_scheduled else 0.0)
            retry_was_scheduled = retry_scheduled
            if not retry_scheduled:
                emit_attempt(outcome="exception", retry_scheduled=False, error=e)
                raise
            phase = "retry_sleep"
            retry_sleep_started = time.perf_counter()
            try:
                await asyncio.sleep(retry_delay_scheduled_seconds)
            except asyncio.CancelledError as exc:
                retry_sleep_seconds = time.perf_counter() - retry_sleep_started
                emit_attempt(
                    outcome="cancelled", retry_scheduled=True, error=exc,
                    cancelled_phase=phase,
                )
                raise
            retry_sleep_seconds = time.perf_counter() - retry_sleep_started
            emit_attempt(outcome="exception", retry_scheduled=True, error=e)

    assert last_exc is not None
    raise last_exc
