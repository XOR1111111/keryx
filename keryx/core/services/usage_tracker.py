"""
keryx/core/services/usage_tracker.py
✦ Thread-safe LLM token usage counter ✦

Providers report every successful API call into this singleton so the
translator can show how many tokens were consumed per run. Thread-safe
because parallel mosaic workers call providers from multiple threads.
"""

import threading


class UsageTracker:
    """Accumulates prompt/completion tokens and request count."""

    def __init__(self):
        self._lock = threading.Lock()
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._requests = 0

    def reset(self):
        """Zero the counters. Call at the start of every translation run."""
        with self._lock:
            self._prompt_tokens = 0
            self._completion_tokens = 0
            self._requests = 0

    def add(self, prompt_tokens=0, completion_tokens=0):
        """Accumulate token usage from one API response.

        Values that are missing/None are treated as 0 (best-effort: some
        providers or models omit usage entirely). Request counting is done
        separately via count_request(), so a request whose usage data is
        missing is still counted as a request with 0 known tokens.
        """
        with self._lock:
            self._prompt_tokens += max(0, int(prompt_tokens or 0))
            self._completion_tokens += max(0, int(completion_tokens or 0))

    def count_request(self):
        """Count one API request (call on every successful response)."""
        with self._lock:
            self._requests += 1

    def totals(self):
        """Return (prompt_tokens, completion_tokens, request_count)."""
        with self._lock:
            return self._prompt_tokens, self._completion_tokens, self._requests

    def summary(self, label="[Usage]"):
        """Formatted one-line summary, e.g. for the console log."""
        prompt, completion, requests = self.totals()
        return (
            f"{label} {requests} permintaan API · {prompt:,} token input + "
            f"{completion:,} token output = {prompt + completion:,} token"
        )


usage_tracker = UsageTracker()