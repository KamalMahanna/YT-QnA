import json
import logging
import os
import uuid
from typing import Any

import redis.asyncio as aioredis

logger = logging.getLogger(__name__)

DEFAULT_LOCK_TTL_SECONDS = 300
DEFAULT_STATUS_TTL_SECONDS = 600

_RELEASE_LOCK_LUA = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
else
    return 0
end
"""


class RedisCoordinator:
    """Async Redis helper for distributed locking and shared job status across workers."""

    def __init__(
        self,
        redis_url: str | None = None,
        client: Any | None = None,
    ):
        raw_url = redis_url if redis_url is not None else os.getenv("REDIS_URL", "")
        self.redis_url = raw_url.strip()
        self._client = client
        self._owns_client = client is None

    @property
    def is_configured(self) -> bool:
        return bool(self.redis_url or self._client is not None)

    def _get_client(self):
        if self._client is None and self.redis_url:
            self._client = aioredis.from_url(self.redis_url, decode_responses=True)
        return self._client

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def acquire_lock(self, key: str, ttl: int = DEFAULT_LOCK_TTL_SECONDS) -> str | None:
        """Attempt atomic lock acquisition.

        Returns:
            owner token string if lock was acquired,
            "" (empty string) if lock is already held by another worker,
            None if Redis is unavailable (caller may fall back to local lock).
        """
        client = self._get_client()
        if client is None:
            return None

        token = uuid.uuid4().hex
        try:
            acquired = await client.set(key, token, nx=True, ex=ttl)
            return token if acquired else ""
        except Exception as e:
            logger.warning("Redis acquire_lock failed for %s: %s", key, e)
            return None

    async def release_lock(self, key: str, token: str) -> None:
        """Release lock only if this worker still owns it."""
        if not token:
            return
        client = self._get_client()
        if client is None:
            return
        try:
            await client.eval(_RELEASE_LOCK_LUA, 1, key, token)
        except Exception as e:
            logger.warning("Redis release_lock failed for %s: %s", key, e)

    async def get_status(self, key: str) -> dict[str, Any] | None:
        client = self._get_client()
        if client is None:
            return None
        try:
            raw = await client.get(key)
            if raw:
                data = json.loads(raw)
                return data if isinstance(data, dict) else None
            return None
        except Exception as e:
            logger.warning("Redis get_status failed for %s: %s", key, e)
            return None

    async def set_status(
        self,
        key: str,
        payload: dict[str, Any],
        ttl: int = DEFAULT_STATUS_TTL_SECONDS,
    ) -> None:
        client = self._get_client()
        if client is None:
            return
        try:
            await client.set(key, json.dumps(payload), ex=ttl)
        except Exception as e:
            logger.warning("Redis set_status failed for %s: %s", key, e)
