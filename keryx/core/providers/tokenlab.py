from typing import Literal, Optional

import requests
from PIL.Image import Image

from keryx.core.providers._constants import DEFAULT_HEADERS
from keryx.core.providers.base import LLMProvider, ProviderError, record_usage_from_response
from keryx.core.config import REQUEST_TIMEOUT
from keryx.core.services.image_service import image2base64_jpeg


class TokenLabProvider(LLMProvider):
    """
    AMD Token Lab provider — OpenAI-compatible chat completions API with Vision support.
    Endpoint: https://api.tokenlab.amd.com/v1/chat/completions
    """

    BASE_URL = "https://api.tokenlab.amd.com/v1/chat/completions"

    @property
    def provider_name(self, /) -> Literal["AMD Token Lab"]:
        return "AMD Token Lab"

    def validate_api_key(self, /) -> bool:
        return bool(self.api_key and self.api_key.strip())

    def translate_image(self, /, image: Image, prompt: str) -> Optional[str]:
        if not self.validate_api_key():
            raise ProviderError

        img_b64 = image2base64_jpeg(image, quality=92)
        data_uri = f"data:image/jpeg;base64,{img_b64}"

        headers = DEFAULT_HEADERS.copy()
        headers["Authorization"] = f"Bearer {self.api_key.strip()}"

        payload = {
            "model": self.model_name,
            "temperature": 0.3,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ],
        }

        response = requests.post(
            self.BASE_URL,
            headers=headers,
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )

        if response.status_code == 401:
            raise ProviderError

        if response.status_code != 200:
            self._resolve_error(self.provider_name, response)

        try:
            result = response.json()
            content = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"Unexpected AMD Token Lab response format: {e}")

        record_usage_from_response(result)
        return content
