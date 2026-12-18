import re
import threading
import time
from typing import cast, overload, Dict, Literal, Union, Type, TypeAlias, Sequence

from keryx.core.types import AnyDict
from keryx.core.providers.base import APIKey, LLMProvider, ProviderError
from keryx.core.services.rate_limiter import (
    QuotaExhaustedError,
    is_quota_exhausted_error,
)
from keryx.core.services import api_pool_state
from keryx.core.providers.gemini import GeminiProvider
from keryx.core.providers.openrouter import OpenRouterProvider
from keryx.core.providers.openai import OpenAIProvider
from keryx.core.providers.zen import ZenProvider
from keryx.core.providers.opencodego import OpenCodeGoProvider
from keryx.core.providers.tokenlab import TokenLabProvider
from keryx.core.providers.custom import CustomProvider

ProviderNames: TypeAlias = Literal[
    "gemini", "openai", "zen", "openrouter", "opencodego", "tokenlab", "custom"
]

PROVIDER_MAP: Dict[ProviderNames, Type[LLMProvider]] = {
    "gemini": GeminiProvider,
    "openai": OpenAIProvider,
    "zen": ZenProvider,
    "openrouter": OpenRouterProvider,
    "opencodego": OpenCodeGoProvider,
    "tokenlab": TokenLabProvider,
    "custom": CustomProvider,
}


@overload
def create_provider(provider_name: Literal["gemini"], /, api_key: APIKey, model_name: str, **kwargs: AnyDict) -> GeminiProvider: ...
@overload
def create_provider(provider_name: Literal["openai"], /, api_key: APIKey, model_name: str, **kwargs: AnyDict) -> OpenAIProvider: ...
@overload
def create_provider(provider_name: Literal["zen"], /, api_key: APIKey, model_name: str, **kwargs: AnyDict) -> ZenProvider: ...
@overload
def create_provider(provider_name: Literal["openrouter"], /, api_key: APIKey, model_name: str, **kwargs: AnyDict) -> OpenRouterProvider: ...
@overload
def create_provider(provider_name: Literal["opencodego"], /, api_key: APIKey, model_name: str, **kwargs: AnyDict) -> OpenCodeGoProvider: ...
@overload
def create_provider(provider_name: Literal["tokenlab"], /, api_key: APIKey, model_name: str, **kwargs: AnyDict) -> TokenLabProvider: ...
@overload
def create_provider(provider_name: Literal["custom"], /, api_key: APIKey, model_name: str, **kwargs: AnyDict) -> CustomProvider: ...
@overload
def create_provider(provider_name: str, /, api_key: APIKey, model_name: str, **kwargs: AnyDict) -> LLMProvider: ...

def create_provider(
    provider_name: Union[ProviderNames, str],
    /,
    api_key: APIKey,
    model_name: str,
    **kwargs: AnyDict
) -> LLMProvider:
    name_key = provider_name.lower().strip()
    cls = PROVIDER_MAP.get(cast(ProviderNames, name_key))
    if cls is None:
        raise ValueError(f"Unknown provider: {provider_name}")

    if cls is not CustomProvider:
        kwargs.pop("base_url", None)

    return cls(api_key=api_key, model_name=model_name, **kwargs)


def _is_rate_limit_error(error: BaseException) -> bool:
    """True for provider rate limits (429 / RESOURCE_EXHAUSTED)."""
    message = str(error).lower()
    return any(
        marker in message
        for marker in ("429", "too many requests", "rate limit", "resource_exhausted", "quota")
    )


def _retry_delay_seconds(error: BaseException, default: float = 20.0) -> float:
    """Parse the provider's suggested retry delay ("retry in 37s") if present."""
    match = re.search(
        r"retry\s*(?:delay)?[^0-9]{0,12}(\d+(?:\.\d+)?)\s*s",
        str(error),
        re.IGNORECASE,
    )
    if match:
        try:
            return max(1.0, float(match.group(1)) + 1.0)
        except ValueError:
            pass
    return max(1.0, float(default))


def _quota_reset_time(error: BaseException, default_hours: float = 1.0) -> float:
    """Perkiraan kapan kuota pulih (epoch detik).

    Kalau pesan error menyebut ``retry in``, pakai itu. Kalau tidak, kuota
    harian Google AI Studio pulih pada tengah malam waktu Pasifik; kalau zona
    waktu tidak tersedia, pakai ``default_hours`` sebagai perkiraan aman.
    """
    pesan = str(error)
    if re.search(r"retry\s*(?:delay)?[^0-9]{0,12}\d", pesan, re.IGNORECASE):
        return time.time() + _retry_delay_seconds(error)
    try:
        from datetime import datetime, timedelta
        from zoneinfo import ZoneInfo

        sekarang = datetime.now(ZoneInfo("America/Los_Angeles"))
        besok = (sekarang + timedelta(days=1)).date()
        reset = datetime.combine(besok, datetime.min.time(), tzinfo=sekarang.tzinfo)
        return reset.timestamp()
    except Exception:
        return time.time() + float(default_hours) * 3600.0


class FailoverProvider(LLMProvider):
    """Use configured API keys in order, skipping exhausted/rate-limited keys.

    A rate limit (HTTP 429 / RESOURCE_EXHAUSTED) rotates to the next key
    immediately instead of sleeping for the provider's retry window on the
    first key.  Hard quota errors and invalid keys stay skipped for the rest
    of the run; rate-limited keys get a temporary per-key cooldown.
    """

    _MAX_WAIT_SECONDS = 120.0

    def __init__(self, providers: Sequence[LLMProvider], name: str = ""):
        if not providers:
            raise ValueError("At least one provider key is required")
        self._providers = list(providers)
        self._lock = threading.Lock()
        self._pool_name = str(name or self._providers[0].provider_name)
        # Urutan pemakaian. Key yang kena limit dipindah ke belakang, jadi
        # tidak dipakai lagi selama masih ada key lain yang sehat.
        self._order = list(range(len(self._providers)))
        self._exhausted = {}
        self._cooldown = {}
        self._reason = {}
        super().__init__(api_key=self._providers[0].api_key, model_name=self._providers[0].model_name)
        self._restore_state()

    def _restore_state(self):
        """Terapkan status limit dari proses sebelumnya."""
        now = time.time()
        tertahan = []
        for index, provider in enumerate(self._providers):
            entry = api_pool_state.get(self._pool_name, provider.api_key)
            if not entry:
                continue
            until = float(entry.get("until", 0.0))
            if until <= now:
                api_pool_state.clear(self._pool_name, provider.api_key)
                continue
            self._cooldown[index] = until
            self._reason[index] = str(entry.get("status") or "ratelimit")
            tertahan.append(index)
        if tertahan:
            self._order = [i for i in self._order if i not in tertahan] + tertahan

    @property
    def provider_name(self, /) -> str:
        return self._providers[0].provider_name

    def validate_api_key(self, /) -> bool:
        return any(provider.validate_api_key() for provider in self._providers)

    def _next_active(self):
        """Return ``(index, provider, wait_seconds)`` for the next usable key.

        ``provider`` is ``None`` when every remaining key is cooling down;
        ``wait_seconds`` then says how long until the first one recovers.
        """
        with self._lock:
            count = len(self._providers)
            now = time.time()
            for index in self._order:
                if index in self._exhausted:
                    continue
                if self._cooldown.get(index, 0.0) > now:
                    continue
                return index, self._providers[index], 0.0
            waits = [
                self._cooldown.get(index, 0.0) - now
                for index in self._order
                if index not in self._exhausted
            ]
            reasons = tuple(self._exhausted.values()) + tuple(self._reason.values())

        if waits:
            return None, None, max(0.5, min(waits))
        if "quota" in reasons or "ratelimit" in reasons:
            raise QuotaExhaustedError(
                f"All {count} configured {self.provider_name} API keys are exhausted or unavailable."
            )
        raise ProviderError

    def _move_to_back(self, index):
        """Pindahkan key ke urutan paling bawah (dipanggil saat kena limit)."""
        if index in self._order:
            self._order.remove(index)
            self._order.append(index)

    def _mark_exhausted(self, index, reason):
        with self._lock:
            self._exhausted[index] = reason
            self._cooldown.pop(index, None)
            self._move_to_back(index)
        return self._next_index()

    def _mark_cooldown(self, index, until, reason="ratelimit"):
        with self._lock:
            self._cooldown[index] = max(time.time() + 1.0, float(until))
            self._reason[index] = reason
            self._move_to_back(index)
            provider = self._providers[index]
        api_pool_state.mark(
            self._pool_name, provider.api_key, reason, self._cooldown[index]
        )
        return self._next_index()

    def _next_index(self):
        with self._lock:
            now = time.time()
            for index in self._order:
                if index in self._exhausted:
                    continue
                if self._cooldown.get(index, 0.0) > now:
                    continue
                return index
            return None

    def pool_status(self) -> list:
        """Status tiap key untuk ditampilkan (urut pemakaian)."""
        now = time.time()
        hasil = []
        for index, provider in enumerate(self._providers):
            until = self._cooldown.get(index, 0.0)
            if index in self._exhausted:
                status = self._exhausted[index]
            elif until > now:
                status = self._reason.get(index, "cooldown")
            else:
                status = "siap"
            hasil.append({
                "nomor": index + 1,
                "status": status,
                "sisa": max(0.0, until - now),
                "until": until if until > now else 0.0,
                "urut": self._order.index(index) + 1,
            })
        return hasil

    def translate_image(self, /, image, prompt):
        count = len(self._providers)
        rotations = 0
        max_rotations = max(3, count * 3)
        waited = 0.0

        while True:
            index, provider, wait = self._next_active()
            if provider is None:
                if waited >= self._MAX_WAIT_SECONDS:
                    raise QuotaExhaustedError(
                        f"All {count} configured {self.provider_name} API keys are cooling down."
                    )
                sleep_for = max(1.0, min(wait, self._MAX_WAIT_SECONDS - waited, 30.0))
                print(
                    f"[API Pool] Semua key {self.provider_name} sedang cooldown; "
                    f"menunggu {sleep_for:.0f}s..."
                )
                time.sleep(sleep_for)
                waited += sleep_for
                continue

            try:
                hasil = provider.translate_image(image, prompt)
            except Exception as exc:
                if isinstance(exc, ProviderError):
                    reason, label = "invalid", "tidak valid"
                elif is_quota_exhausted_error(exc):
                    reason, label = "quota", "kuota habis"
                elif _is_rate_limit_error(exc):
                    reason, label = "ratelimit", "kena limit"
                else:
                    raise

                rotations += 1
                if reason == "ratelimit":
                    if count == 1:
                        # Single key: let the rate limiter run its own backoff.
                        raise
                    until = time.time() + _retry_delay_seconds(exc)
                    next_index = self._mark_cooldown(index, until, "ratelimit")
                    self._log_limit(index, count, label, until, next_index)
                elif reason == "quota":
                    until = _quota_reset_time(exc)
                    next_index = self._mark_cooldown(index, until, "quota")
                    self._log_limit(index, count, label, until, next_index)
                else:
                    next_index = self._mark_exhausted(index, reason)
                    print(
                        f"[API Pool] Key {index + 1}/{count} {label}; "
                        + (
                            f"pindah ke key {next_index + 1}/{count}."
                            if next_index is not None
                            else "tidak ada key yang tersisa."
                        )
                    )

                if rotations >= max_rotations:
                    raise QuotaExhaustedError(
                        f"All {count} configured {self.provider_name} API keys are "
                        "rate limited or exhausted."
                    )
                continue

            # Key ini sehat lagi: hapus status limit yang tersimpan.
            api_pool_state.clear(self._pool_name, provider.api_key)
            return hasil

    def _log_limit(self, index, count, label, until, next_index):
        sisa = max(0.0, until - time.time())
        keterangan = (
            f"reset dalam {api_pool_state.format_duration(sisa)} "
            f"(jam {api_pool_state.format_clock(until)})"
        )
        print(
            f"[API Pool] Key {index + 1}/{count} {label}; {keterangan}; "
            "dipindah ke urutan bawah. "
            + (
                f"Sekarang pakai key {next_index + 1}/{count}."
                if next_index is not None
                else "Semua key lain juga sedang limit."
            )
        )

    def test_connection(self, /) -> tuple[bool, str]:
        return LLMProvider.test_connection(self)


def create_provider_pool(
    provider_name: str,
    api_keys: Sequence[str] | str,
    model_name: str,
    **kwargs: AnyDict,
) -> FailoverProvider:
    if isinstance(api_keys, str):
        api_keys = [api_keys]
    unique_keys = list(dict.fromkeys(str(key).strip() for key in api_keys if str(key).strip()))
    if not unique_keys:
        unique_keys = [""]
    providers = [
        create_provider(provider_name, api_key=key, model_name=model_name, **kwargs)
        for key in unique_keys
    ]
    return FailoverProvider(providers, name=provider_name)
