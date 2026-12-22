import time
from typing import Literal, Optional
from PIL.Image import Image

from keryx.core.providers.base import LLMProvider, ProviderError
from keryx.core.config import REQUEST_TIMEOUT
from keryx.core.services.image_service import image2jpeg_bytes
from keryx.core.services.usage_tracker import usage_tracker

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None


class GeminiProvider(LLMProvider):
    """
    Google Gemini provider using the google-genai SDK.
    """

    @property
    def provider_name(self, /) -> Literal["Google Gemini"]:
        return "Google Gemini"

    def translate_image(self, /, image: Image, prompt: str) -> Optional[str]:
        if genai is None:
            raise ImportError(
                "google-genai package is not installed. "
                "Install it with: pip install google-genai"
            )

        client = genai.Client(api_key=self.api_key)
        safety_settings = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_CIVIC_INTEGRITY", "threshold": "BLOCK_NONE"},
        ]

        model_config = {
            "temperature": 0.3,
            "top_k": 32,
            "response_mime_type": "application/json",
            "safety_settings": safety_settings,
            "http_options": {
                "timeout": REQUEST_TIMEOUT * 1000  # in milliseconds
            }
        }


        if types is not None:
            image_part = types.Part.from_bytes(
                data=image2jpeg_bytes(image, quality=92),
                mime_type="image/jpeg",
            )
            retries = 2
            while retries > 0:
                if retries == 2:
                    used_config = types.GenerateContentConfig(**model_config)
                else:
                    fallback_dict = model_config.copy()
                    fallback_dict["response_mime_type"] = None
                    used_config = types.GenerateContentConfig(**fallback_dict)

                retries -= 1
                attempt = 2 - retries

                try:
                    started = time.monotonic()
                    print(
                        f"[Gemini] Mengirim request visi ke {self.model_name} "
                        f"(percobaan {attempt}/2, timeout {REQUEST_TIMEOUT}s)..."
                    )
                    response = client.models.generate_content(
                        model=self.model_name,
                        contents=[image_part, prompt],
                        config=used_config
                    )
                    print(
                        f"[Gemini] Respons diterima dalam "
                        f"{time.monotonic() - started:.1f}s."
                    )
                    self._record_usage(response)
                    return response.text
                except Exception as e:
                    if self._is_rate_or_quota_error(e):
                        print("[Gemini] Provider mengembalikan limit atau kuota; memeriksa API key berikutnya.")
                        raise
                    self._check_api_key_error(e)
                    if retries > 0:
                        print(
                            f"[Gemini] Percobaan {attempt}/2 gagal "
                            f"({type(e).__name__}); mencoba format respons fallback."
                        )
                        continue
                    raise e

        # Final fallback without types
        retries = 2
        while retries > 0:
            if retries == 2:
                used_config = model_config
            else:
                fallback_dict = model_config.copy()
                fallback_dict["response_mime_type"] = None
                used_config = fallback_dict

            retries -= 1
            attempt = 2 - retries

            try:
                started = time.monotonic()
                print(
                    f"[Gemini] Mengirim request visi ke {self.model_name} "
                    f"(percobaan {attempt}/2, timeout {REQUEST_TIMEOUT}s)..."
                )
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=[image, prompt],
                    config=used_config  # type: ignore
                )
                print(
                    f"[Gemini] Respons diterima dalam "
                    f"{time.monotonic() - started:.1f}s."
                )
                self._record_usage(response)
                return response.text
            except Exception as e:
                if self._is_rate_or_quota_error(e):
                    print("[Gemini] Provider mengembalikan limit atau kuota; memeriksa API key berikutnya.")
                    raise
                self._check_api_key_error(e)
                if retries > 0:
                    print(
                        f"[Gemini] Percobaan {attempt}/2 gagal "
                        f"({type(e).__name__}); mencoba format respons fallback."
                    )
                    continue
                raise e

    def _record_usage(self, response) -> None:
        """Best-effort token counting from a Gemini GenerateContentResponse.

        The SDK exposes ``usage_metadata`` with prompt_token_count and
        candidates_token_count; some models/tiers omit it, which is fine.
        """
        try:
            usage_tracker.count_request()
            meta = response.usage_metadata
            if meta is None:
                return
            usage_tracker.add(
                getattr(meta, "prompt_token_count", 0),
                getattr(meta, "candidates_token_count", 0),
            )
        except Exception:
            pass

    @staticmethod
    def _is_rate_or_quota_error(err: Exception) -> bool:
        message = str(err).lower()
        return any(
            marker in message
            for marker in ("429", "resource_exhausted", "too many requests", "quota")
        )

    @staticmethod
    def _check_api_key_error(err: Exception) -> None:
        """Raise ``ProviderError`` only for genuine invalid/expired key errors.

        The old check matched any message containing "api key", which also
        matched quota/rate-limit errors that merely mention the key; those were
        then treated as an invalid key by the pool and every key got burned.
        """
        err_str = str(err).lower()
        markers = (
            "api key expired",
            "api key not valid",
            "api key is invalid",
            "api key invalid",
            "invalid api key",
            "api_key_invalid",
            "api_key_expired",
        )
        if any(marker in err_str for marker in markers):
            raise ProviderError
