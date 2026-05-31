"""API client for LLM inference APIs."""
import requests
import time
import json
from typing import Dict, Any, Optional, Tuple
from requests.exceptions import RequestException, Timeout, ConnectionError
from utils.logger import get_logger

logger = get_logger(__name__)


class APIResponse:
    """Wrapper for API responses with metadata."""

    def __init__(
        self,
        status_code: int,
        data: Any = None,
        error: str = None,
        elapsed_ms: float = 0,
    ):
        self.status_code = status_code
        self.data = data
        self.error = error
        self.elapsed_ms = elapsed_ms
        self.success = 200 <= status_code < 300

    def __repr__(self):
        return f"APIResponse(status={self.status_code}, success={self.success}, time={self.elapsed_ms}ms)"


class LLMAPIClient:
    """Client for interacting with LLM inference APIs."""

    def __init__(
        self,
        api_url: str,
        api_key: Optional[str] = None,
        timeout: int = 30,
    ):
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.session = requests.Session()

    def _get_headers(self, custom_headers: Optional[Dict] = None) -> Dict:
        """Build request headers."""
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "LLMTestingFramework/1.0",
        }

        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        if custom_headers:
            headers.update(custom_headers)

        return headers

    def post_classification(
        self,
        payload: Dict[str, Any],
        headers: Optional[Dict] = None,
    ) -> APIResponse:
        """Send classification request to LLM API.

        Args:
            payload: Request payload with inputs and parameters
            headers: Optional custom headers

        Returns:
            APIResponse with response data and timing
        """
        try:
            start_time = time.time()

            response = self.session.post(
                self.api_url,
                json=payload,
                headers=self._get_headers(headers),
                timeout=self.timeout,
            )

            elapsed_ms = (time.time() - start_time) * 1000

            logger.info(
                f"POST {self.api_url} - Status: {response.status_code} - "
                f"Time: {elapsed_ms:.2f}ms"
            )

            response.raise_for_status()

            # HF API returns list of responses, we take first one
            response_data = response.json()
            if isinstance(response_data, list) and len(response_data) > 0:
                response_data = response_data[0]

            return APIResponse(
                status_code=response.status_code,
                data=response_data,
                elapsed_ms=elapsed_ms,
            )
        except (Timeout, ConnectionError) as e:
            elapsed_ms = (time.time() - start_time) * 1000
            logger.error(f"Connection error: {str(e)}")
            return APIResponse(
                status_code=503,
                error=str(e),
                elapsed_ms=elapsed_ms,
            )
        except RequestException as e:
            elapsed_ms = (time.time() - start_time) * 1000
            status_code = response.status_code if response else 500
            logger.error(f"Request error: {str(e)}")
            return APIResponse(
                status_code=status_code,
                error=str(e),
                elapsed_ms=elapsed_ms,
            )

    def get(
        self,
        endpoint: str,
        params: Optional[Dict] = None,
        headers: Optional[Dict] = None,
    ) -> APIResponse:
        """Perform GET request."""
        try:
            start_time = time.time()
            url = f"{self.api_url}/{endpoint.lstrip('/')}"

            response = self.session.get(
                url,
                params=params,
                headers=self._get_headers(headers),
                timeout=self.timeout,
            )

            elapsed_ms = (time.time() - start_time) * 1000
            logger.info(f"GET {url} - Status: {response.status_code} - Time: {elapsed_ms:.2f}ms")
            response.raise_for_status()

            return APIResponse(
                status_code=response.status_code,
                data=response.json(),
                elapsed_ms=elapsed_ms,
            )
        except (Timeout, ConnectionError) as e:
            elapsed_ms = (time.time() - start_time) * 1000
            logger.error(f"Connection error: {str(e)}")
            return APIResponse(status_code=503, error=str(e), elapsed_ms=elapsed_ms)
        except RequestException as e:
            elapsed_ms = (time.time() - start_time) * 1000
            logger.error(f"Request error: {str(e)}")
            return APIResponse(
                status_code=response.status_code if response else 500,
                error=str(e),
                elapsed_ms=elapsed_ms,
            )

    def close(self):
        """Close the session."""
        self.session.close()
        logger.info("API client session closed")
