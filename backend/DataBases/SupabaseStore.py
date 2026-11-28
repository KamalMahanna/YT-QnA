import logging
import os
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)

DEFAULT_STORAGE_BUCKET = os.getenv("SUPABASE_STORAGE_BUCKET", "video-audio")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SupabaseStore:
    """Lightweight async client for Supabase Postgres (videos) and Storage (TTS audio)."""

    def __init__(
        self,
        supabase_url: str | None = None,
        service_role_key: str | None = None,
        storage_bucket: str | None = None,
        client: httpx.AsyncClient | None = None,
    ):
        raw_url = supabase_url if supabase_url is not None else os.getenv("SUPABASE_URL", "")
        self.url = raw_url.strip().rstrip("/")
        raw_key = (
            service_role_key
            if service_role_key is not None
            else os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
        )
        self.service_key = raw_key.strip()
        raw_bucket = (
            storage_bucket
            if storage_bucket is not None
            else os.getenv("SUPABASE_STORAGE_BUCKET", DEFAULT_STORAGE_BUCKET)
        )
        self.bucket = raw_bucket.strip() or "video-audio"
        self._client = client
        self._owns_client = client is None

    @property
    def is_configured(self) -> bool:
        return bool(self.url and self.service_key)

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=20.0)
        return self._client

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {
            "apikey": self.service_key,
            "Authorization": f"Bearer {self.service_key}",
        }
        if extra:
            headers.update(extra)
        return headers

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _upsert_video_fields(self, fields: dict[str, Any]) -> bool:
        if not self.is_configured:
            return False
        payload = {**fields, "updated_at": _utc_now_iso()}
        try:
            res = await self._get_client().post(
                f"{self.url}/rest/v1/videos?on_conflict=video_id",
                headers=self._headers(
                    {
                        "Content-Type": "application/json",
                        "Prefer": "resolution=merge-duplicates,return=minimal",
                    }
                ),
                json=payload,
            )
            res.raise_for_status()
            return True
        except Exception as e:
            logger.warning("Supabase upsert failed for %s: %s", fields.get("video_id"), e)
            return False

    async def get_video(self, video_id: str) -> dict[str, Any] | None:
        if not self.is_configured:
            return None
        safe_id = quote(video_id, safe="")
        try:
            res = await self._get_client().get(
                f"{self.url}/rest/v1/videos?video_id=eq.{safe_id}&select=*",
                headers=self._headers(),
            )
            res.raise_for_status()
            rows = res.json()
            return rows[0] if isinstance(rows, list) and rows else None
        except Exception as e:
            logger.warning("Supabase get_video failed for %s: %s", video_id, e)
            return None

    async def video_exists(self, video_id: str) -> bool:
        row = await self.get_video(video_id)
        if not row:
            return False
        return bool(row.get("chunk_count") or row.get("timeline"))

    async def get_timeline(self, video_id: str) -> list[dict[str, Any]] | None:
        if not self.is_configured:
            return None
        safe_id = quote(video_id, safe="")
        try:
            res = await self._get_client().get(
                f"{self.url}/rest/v1/videos?video_id=eq.{safe_id}&select=timeline",
                headers=self._headers(),
            )
            res.raise_for_status()
            rows = res.json()
            if isinstance(rows, list) and rows:
                timeline = rows[0].get("timeline")
                if isinstance(timeline, list) and timeline:
                    return timeline
            return None
        except Exception as e:
            logger.warning("Supabase get_timeline failed for %s: %s", video_id, e)
            return None

    async def upsert_timeline(self, video_id: str, timeline: list[dict[str, Any]]) -> bool:
        return await self._upsert_video_fields(
            {
                "video_id": video_id,
                "timeline": timeline,
                "chunk_count": len(timeline),
            }
        )

    async def get_summary(self, video_id: str) -> str | None:
        if not self.is_configured:
            return None
        safe_id = quote(video_id, safe="")
        try:
            res = await self._get_client().get(
                f"{self.url}/rest/v1/videos?video_id=eq.{safe_id}&select=summary",
                headers=self._headers(),
            )
            res.raise_for_status()
            rows = res.json()
            if isinstance(rows, list) and rows:
                summary = rows[0].get("summary")
                if isinstance(summary, str) and summary.strip():
                    return summary
            return None
        except Exception as e:
            logger.warning("Supabase get_summary failed for %s: %s", video_id, e)
            return None

    async def save_summary(self, video_id: str, summary: str) -> bool:
        if not self.is_configured or not summary.strip():
            return False
        # Clear any previously synthesized TTS audio since summary text changed
        await self.delete_audio(f"{video_id}/summary.wav")
        return await self._upsert_video_fields(
            {
                "video_id": video_id,
                "summary": summary,
                "audio_path": None,
            }
        )

    async def get_audio_for_video(self, video_id: str) -> bytes | None:
        if not self.is_configured:
            return None
        row = await self.get_video(video_id)
        if not row or not row.get("audio_path"):
            return None
        object_path = quote(str(row["audio_path"]).lstrip("/"), safe="/")
        safe_bucket = quote(self.bucket, safe="")
        try:
            res = await self._get_client().get(
                f"{self.url}/storage/v1/object/{safe_bucket}/{object_path}",
                headers=self._headers(),
            )
            if res.status_code == 200 and res.content:
                return res.content
            return None
        except Exception as e:
            logger.warning("Supabase get_audio failed for %s: %s", video_id, e)
            return None

    async def save_audio_for_video(self, video_id: str, audio_bytes: bytes) -> str | None:
        if not self.is_configured or not audio_bytes:
            return None
        object_path = f"{video_id}/summary.wav"
        safe_bucket = quote(self.bucket, safe="")
        safe_path = quote(object_path, safe="/")
        try:
            res = await self._get_client().post(
                f"{self.url}/storage/v1/object/{safe_bucket}/{safe_path}",
                headers=self._headers(
                    {
                        "Content-Type": "audio/wav",
                        "x-upsert": "true",
                    }
                ),
                content=audio_bytes,
            )
            res.raise_for_status()
            await self._upsert_video_fields(
                {
                    "video_id": video_id,
                    "audio_path": object_path,
                }
            )
            return object_path
        except Exception as e:
            logger.warning("Supabase save_audio failed for %s: %s", video_id, e)
            return None

    async def delete_audio(self, object_path: str) -> None:
        if not self.is_configured or not object_path:
            return
        safe_bucket = quote(self.bucket, safe="")
        safe_path = quote(object_path.lstrip("/"), safe="/")
        try:
            await self._get_client().delete(
                f"{self.url}/storage/v1/object/{safe_bucket}/{safe_path}",
                headers=self._headers(),
            )
        except Exception as e:
            logger.debug("Supabase delete_audio ignored for %s: %s", object_path, e)

    async def delete_video(self, video_id: str) -> None:
        if not self.is_configured:
            return
        await self.delete_audio(f"{video_id}/summary.wav")
        safe_id = quote(video_id, safe="")
        try:
            await self._get_client().delete(
                f"{self.url}/rest/v1/videos?video_id=eq.{safe_id}",
                headers=self._headers(),
            )
        except Exception as e:
            logger.warning("Supabase delete_video failed for %s: %s", video_id, e)
