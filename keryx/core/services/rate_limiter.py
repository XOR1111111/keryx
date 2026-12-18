"""
keryx/core/services/rate_limiter.py
✦ Rate Limiter & Time Limit Manager ✦

Modeled after Chisa Translate's rate-limiting architecture:
- Enforces a minimum delay (min_request_delay) between consecutive API requests.
- Handles exponential backoff and countdown logs on 429 Too Many Requests.
- Retries transient network socket/timeout errors up to max_retries.
"""
import math
import re
import sys
import threading
import time
from typing import Callable, Dict, Optional, TypeVar

import keryx.core.config as config

T = TypeVar("T")


class QuotaExhaustedError(RuntimeError):
    """Raised when a provider reports an exhausted quota instead of a cooldown."""


def is_quota_exhausted_error(error: BaseException) -> bool:
    if isinstance(error, QuotaExhaustedError):
        return True
    message = str(error).lower()
    is_rate_limited = any(
        marker in message
        for marker in ("429", "too many requests", "rate limit", "quota exceeded", "resource_exhausted")
    )
    has_retry_hint = re.search(
        r"retry in\s*\d+(?:\.\d+)?\s*s|retrydelay[^\d]*\d+(?:\.\d+)?\s*s",
        message,
        re.IGNORECASE,
    )
    hard_quota_markers = (
        "exceeded your current quota",
        "exceeded your quota",
        "quota exhausted",
        "daily quota",
        "per day",
        "per_day",
    )
    return is_rate_limited and not has_retry_hint and any(
        marker in message for marker in hard_quota_markers
    )


class ProviderRateLimiter:
    """Thread-safe rate limiter per provider."""

    def __init__(self):
        self._lock = threading.Lock()
        self._last_call_time: float = 0.0

    def wait_for_slot(self, provider_name: str = "",
                      on_wait: Optional[Callable[[str], None]] = None):
        """Enforces a minimum delay between consecutive API calls."""
        min_delay = getattr(config, "min_request_delay", 2.0)
        if min_delay <= 0:
            return

        sleep_time = 0.0
        with self._lock:
            now = time.time()
            elapsed = now - self._last_call_time
            if elapsed < min_delay:
                sleep_time = min_delay - elapsed
                self._last_call_time = now + sleep_time
            else:
                self._last_call_time = now

        if sleep_time > 0:
            seconds = int(math.ceil(sleep_time))
            msg = (
                f"[Rate Limit] {provider_name or 'Provider'} menunggu {seconds}s "
                "sebelum request berikutnya dikirim."
            )
            print(msg)
            if on_wait:
                on_wait(msg)
            time.sleep(sleep_time)

    def execute_with_retry(
        self,
        api_call: Callable[[], T],
        provider_name: str = "Provider",
        max_retries: int = 3,
        on_wait: Optional[Callable[[str], None]] = None,
    ) -> Optional[T]:
        """
        Executes an API call function with proactive rate limiting delay,
        exponential backoff on 429 errors, and transient timeout retries.
        """
        self.wait_for_slot(provider_name, on_wait=on_wait)

        for attempt in range(max_retries):
            if getattr(config, "cancel_translation", False):
                return None

            try:
                with self._lock:
                    self._last_call_time = time.time()
                return api_call()

            except Exception as ex:
                if isinstance(ex, QuotaExhaustedError):
                    raise
                err_str = str(ex).lower()

                # --- 1. Rate Limit Handling (HTTP 429 / Quota exceeded) ---
                is_rate_limited = (
                    "429" in err_str
                    or "too many requests" in err_str
                    or "rate limit" in err_str
                    or "quota exceeded" in err_str
                    or "resource_exhausted" in err_str
                )
                retry_match = re.search(
                    r"retry in\s*(\d+(?:\.\d+)?)\s*s|retrydelay[^\d]*(\d+(?:\.\d+)?)\s*s",
                    err_str,
                    re.IGNORECASE,
                )
                if is_quota_exhausted_error(ex):
                    raise QuotaExhaustedError(str(ex)) from ex

                if is_rate_limited:
                    wait_seconds = 5.0 * (2.0 ** attempt)

                    # Try to parse exact retry seconds from message (e.g. "Please retry in 14.5s")
                    if retry_match:
                        try:
                            parsed = float(retry_match.group(1) or retry_match.group(2))
                            wait_seconds = parsed + 1.5
                        except ValueError:
                            pass

                    if attempt == max_retries - 1:
                        raise ex

                    total_secs = int(math.ceil(wait_seconds))
                    msg = f"[Rate Limit] Hit rate limit for {provider_name}. Retrying in {total_secs}s..."
                    print(f"\n[!] {msg}")
                    if on_wait:
                        on_wait(msg)

                    for sec in range(total_secs, 0, -1):
                        if getattr(config, "cancel_translation", False):
                            return None
                        time.sleep(1)
                    continue

                # --- 2. Transient Network / Timeout Handling ---
                is_timeout = any(
                    k in err_str for k in ["timeout", "timed out", "connection", "socket", "reset"]
                )
                if is_timeout:
                    if attempt == max_retries - 1:
                        raise ex
                    msg = f"[Network Warning] Attempt {attempt + 1}/{max_retries} for {provider_name} timed out. Retrying in 2s..."
                    print(f"\n[!] {msg}")
                    if on_wait:
                        on_wait(msg)
                    time.sleep(2)
                    continue

                # Non-retryable error or last retry
                if attempt == max_retries - 1:
                    raise ex
                time.sleep(3)

        return None


class RateLimiterRegistry:
    """Chisa-style per-provider rate limiters.

    Chisa keeps a ``Dictionary<string, ProviderRateLimiter>`` so switching or
    mixing providers does not make one provider's cooldown delay another. The
    registry keeps that behaviour while preserving the old module-level API
    (``rate_limiter.execute_with_retry(...)``).
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._limiters: Dict[str, ProviderRateLimiter] = {}

    def for_provider(self, provider_name: str = "") -> ProviderRateLimiter:
        key = (provider_name or "default").strip().lower()
        with self._lock:
            limiter = self._limiters.get(key)
            if limiter is None:
                limiter = ProviderRateLimiter()
                self._limiters[key] = limiter
            return limiter

    def wait_for_slot(self, provider_name: str = ""):
        return self.for_provider(provider_name).wait_for_slot(provider_name)

    def execute_with_retry(self, api_call, provider_name="Provider", max_retries=3, on_wait=None):
        return self.for_provider(provider_name).execute_with_retry(
            api_call, provider_name, max_retries, on_wait
        )


# Module-level singleton (registry keeps one limiter per provider)
rate_limiter = RateLimiterRegistry()
