import asyncio
import json
import threading
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from .base import BaseTranslationAPI
from .._proxy import refresh_system_proxy

try:
    import aiohttp
except ImportError:
    raise ImportError(
        "aiohttp not installed. Run: pip install aiohttp"
    )


class _Worker:
    """Keep a reusable HTTP session on the thread and loop that created it."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.proxy: Optional[str] = None
        self.session: Optional[aiohttp.ClientSession] = None

    async def close(self):
        if self.session is not None and not self.session.closed:
            await self.session.close()
        self.session = None

    def _shutdown(self):
        try:
            if self.session is not None and not self.session.closed:
                self.loop.run_until_complete(self.close())
        finally:
            self.loop.close()

    def __del__(self):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._shutdown()
        else:
            # The translator can be discarded during async settings reload.
            loop.run_in_executor(None, self._shutdown)


class GoogleDictionaryAPI(BaseTranslationAPI):
    """Google Dictionary Extension API wrapper."""

    SUPPORTS_CONTEXT = False
    _proxy_lock = threading.Lock()

    API_KEY = "AIzaSyA6EEtrDCfBkHV8uU2lgGY-N383ZgAOo7Y"
    API_ENDPOINT = "https://dictionaryextension-pa.googleapis.com/v1/dictionaryExtensionData"
    TIMEOUT = 2

    @staticmethod
    def _coerce_language_code(target_language: str) -> str:
        if not target_language:
            return "en"
        key = str(target_language).strip().lower().replace("_", "-")
        aliases = {
            "zh-hans": "zh-cn",
            "zh-hant": "zh-tw",
            "zh": "zh-cn",
            "zh-cn": "zh-cn",
            "zh-tw": "zh-tw",
            "zh-sg": "zh-cn",
            "zh-hk": "zh-tw",
            "zh-mo": "zh-tw",
        }
        return aliases.get(key, str(target_language).strip())

    def __init__(self, max_retries: int = 3, proxy_url: Optional[str] = None):
        self.max_retries = max_retries
        self._explicit_proxy_url = proxy_url
        self.proxy_url = self._current_proxy()
        self._session_timeout = aiohttp.ClientTimeout(total=self.TIMEOUT)
        self._local = threading.local()

    def _worker(self) -> _Worker:
        if not hasattr(self._local, "worker"):
            self._local.worker = _Worker()
        return self._local.worker

    async def _get_session(self) -> aiohttp.ClientSession:
        worker = self._worker()
        if worker.session is None or worker.session.closed:
            worker.session = aiohttp.ClientSession(timeout=self._session_timeout)
        return worker.session

    async def close(self):
        """Close the current translation worker's session."""
        worker = getattr(self._local, "worker", None)
        if worker is not None:
            await worker.close()

    def _current_proxy(self) -> Optional[str]:
        if self._explicit_proxy_url is not None:
            return self._explicit_proxy_url
        # Proxy detection updates process-wide environment variables.
        with self._proxy_lock:
            self.proxy_url = refresh_system_proxy()
            return self.proxy_url

    @staticmethod
    def _format_http_error(status: int, body: str) -> str:
        raw = str(body or "").strip()
        if raw:
            try:
                payload = json.loads(raw)
            except (TypeError, ValueError):
                payload = None
            if isinstance(payload, dict):
                err = payload.get("error")
                if isinstance(err, dict):
                    api_status = str(err.get("status") or "").strip()
                    message = str(err.get("message") or "").strip()
                    if api_status and message:
                        return f"[ERROR] HTTP {status} ({api_status}): {message}"
                    if message:
                        return f"[ERROR] HTTP {status}: {message}"
                    if api_status:
                        return f"[ERROR] HTTP {status} ({api_status})"
        return f"[ERROR] HTTP {status}: {raw[:300]}" if raw else f"[ERROR] HTTP {status}"

    async def _translate_async(
        self, text: str, source_language: str, target_language: str
    ) -> str:
        api_language = self._coerce_language_code(target_language)
        for attempt in range(self.max_retries + 1):
            try:
                proxy = self._current_proxy()
                worker = self._worker()
                if worker.proxy != proxy:
                    await worker.close()
                    worker.proxy = proxy
                encoded = urllib.parse.quote(text)
                url = (
                    f"{self.API_ENDPOINT}?"
                    f"language={api_language}&"
                    f"key={self.API_KEY}&"
                    f"term={encoded}&"
                    f"strategy=2"
                )
                headers = {
                    "x-referer": "chrome-extension://mgijmajocgfcbeboacabfgobmjgjcoja"
                }
                session = await self._get_session()
                async with session.get(url, headers=headers, proxy=proxy) as resp:
                    if resp.status == 200:
                        data = json.loads(await resp.text())
                        if "translateResponse" in data:
                            return data["translateResponse"].get("translateText", "")
                        return "[ERROR] Unexpected API response format"
                    return self._format_http_error(resp.status, await resp.text())
            except (
                aiohttp.ClientConnectionError,
                aiohttp.ClientSSLError,
                ConnectionError,
                BrokenPipeError,
            ) as e:
                if attempt < self.max_retries:
                    await self.close()
                    continue
                return f"[ERROR] Connection failed after {self.max_retries + 1} attempts: {e}"
            except asyncio.TimeoutError:
                if attempt < self.max_retries:
                    await self.close()
                    continue
                return f"[ERROR] Timeout after {self.max_retries + 1} attempts"
            except Exception as e:
                return f"[ERROR] {e}"
        return "[ERROR] Unknown error"

    def translate(
        self,
        text: str,
        source_language: str = "auto",
        target_language: str = "zh-CN",
        context: Optional[str] = None,
        **kwargs,
    ) -> str:
        if context is not None:
            raise NotImplementedError(
                "Google Dictionary API does not support native context."
            )
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            # A synchronous caller cannot nest a loop on its own async thread.
            with ThreadPoolExecutor(max_workers=1) as executor:
                return executor.submit(
                    self._run_translation, text, source_language, target_language
                ).result()
        return self._run_translation(text, source_language, target_language)

    def _run_translation(self, text: str, source_language: str, target_language: str) -> str:
        return self._worker().loop.run_until_complete(
            self._translate_async(text, source_language, target_language)
        )
