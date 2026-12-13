"""Async HTTP client for LOKI Remake API (Modal) with HMAC webhook verification."""

from __future__ import annotations

import hashlib
import hmac
from typing import Any

import httpx


class LokiNotConfiguredError(RuntimeError):
    """Raised when LOKI_API_URL or LOKI_API_TOKEN is missing."""


class LokiApiError(RuntimeError):
    """Raised when LOKI Remake API returns a non-2xx response."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class LokiClient:
    """Server-side client for LOKI Remake API. Never expose its Bearer token to the frontend."""

    def __init__(self, base_url: str, token: str, webhook_secret: str = "") -> None:
        self.base_url = base_url.strip().rstrip("/")
        self._token = token.strip()
        self._webhook_secret = webhook_secret.strip()

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self._token)

    @property
    def webhook_enabled(self) -> bool:
        return bool(self._webhook_secret)

    def _headers(self) -> dict[str, str]:
        if not self.enabled:
            raise LokiNotConfiguredError("LOKI Remake API не настроен на сервере (LOKI_API_URL / LOKI_API_TOKEN)")
        return {"Authorization": f"Bearer {self._token}"}

    def verify_webhook(self, raw_body: bytes, header_sig: str | None) -> bool:
        if not self._webhook_secret or not header_sig:
            return False
        expected = "sha256=" + hmac.new(self._webhook_secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, header_sig.strip())

    @staticmethod
    def _error_detail(resp: httpx.Response) -> str:
        try:
            data = resp.json()
            if isinstance(data, dict):
                detail = data.get("detail") or data.get("error") or data.get("message")
                if detail:
                    return str(detail)
        except Exception:
            pass
        text = (resp.text or "").strip()
        return text[:300] if text else f"HTTP {resp.status_code}"

    async def health(self) -> dict[str, Any]:
        if not self.base_url:
            raise LokiNotConfiguredError("LOKI_API_URL не настроен")
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(f"{self.base_url}/health")
            if resp.status_code >= 400:
                raise LokiApiError(resp.status_code, self._error_detail(resp))
            return resp.json()

    async def analyze_upload(self, video_bytes: bytes, filename: str, max_people: int = 8) -> dict[str, Any]:
        headers = self._headers()
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{self.base_url}/v1/analyses/upload",
                headers=headers,
                files={"video": (filename or "clip.mp4", video_bytes, "video/mp4")},
                data={"max_people": str(max(1, min(max_people, 12)))},
            )
            if resp.status_code >= 400:
                raise LokiApiError(resp.status_code, self._error_detail(resp))
            return resp.json()

    async def download_avatar(self, avatar_url: str) -> bytes:
        headers = self._headers()
        url = avatar_url if avatar_url.startswith("http") else f"{self.base_url}{avatar_url}"
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            resp = await client.get(url, headers=headers)
            if resp.status_code >= 400:
                raise LokiApiError(resp.status_code, self._error_detail(resp))
            return resp.content

    async def create_job_upload(
        self,
        *,
        analysis_id: str,
        target_person_ids: list[str],
        ref_images: list[tuple[str, bytes, str]],
        preset: str = "auto",
        short_edge: int = 736,
        seed: int | None = None,
        webhook_url: str | None = None,
        external_job_id: str | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        headers = self._headers()
        data: dict[str, str] = {
            "analysis_id": analysis_id,
            "target_person_ids": ",".join(target_person_ids),
            "preset": preset,
            "short_edge": str(short_edge),
            "use_cache": "true" if use_cache else "false",
        }
        if seed is not None:
            data["seed"] = str(seed)
        if webhook_url:
            data["webhook_url"] = webhook_url
        if external_job_id:
            data["external_job_id"] = external_job_id

        files = [("ref_images", (fname, blob, mime)) for fname, blob, mime in ref_images]
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{self.base_url}/v1/jobs/upload",
                headers=headers,
                data=data,
                files=files,
            )
            if resp.status_code >= 400:
                raise LokiApiError(resp.status_code, self._error_detail(resp))
            return resp.json()

    async def get_job(self, loki_job_id: str) -> dict[str, Any]:
        headers = self._headers()
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(f"{self.base_url}/v1/jobs/{loki_job_id}", headers=headers)
            if resp.status_code >= 400:
                raise LokiApiError(resp.status_code, self._error_detail(resp))
            return resp.json()

    async def download_result(self, loki_job_id: str) -> bytes:
        headers = self._headers()
        async with httpx.AsyncClient(timeout=180.0, follow_redirects=True) as client:
            resp = await client.get(f"{self.base_url}/v1/jobs/{loki_job_id}/result.mp4", headers=headers)
            if resp.status_code >= 400:
                raise LokiApiError(resp.status_code, self._error_detail(resp))
            return resp.content
