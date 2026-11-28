import json
import unittest
from unittest.mock import AsyncMock, MagicMock

import httpx

from DataBases.RedisLock import RedisCoordinator
from DataBases.SupabaseStore import SupabaseStore


class TestSupabaseStore(unittest.IsolatedAsyncioTestCase):
    async def test_timeline_summary_audio_and_delete(self):
        requests_log: list[tuple[str, str, bytes]] = []
        state = {"row": None, "audio": None}

        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            method = request.method
            requests_log.append((method, str(request.url), request.content))

            if path == "/rest/v1/videos" and method == "POST":
                body = json.loads(request.content.decode("utf-8"))
                current = dict(state["row"] or {})
                current.update(body)
                state["row"] = current
                return httpx.Response(201)

            if path == "/rest/v1/videos" and method == "GET":
                rows = [state["row"]] if state["row"] else []
                return httpx.Response(200, json=rows)

            if path == "/rest/v1/videos" and method == "DELETE":
                state["row"] = None
                return httpx.Response(204)

            if path.startswith("/storage/v1/object/video-audio/") and method == "POST":
                state["audio"] = request.content
                return httpx.Response(200, json={"Key": "video-audio/vid1/summary.wav"})

            if path.startswith("/storage/v1/object/video-audio/") and method == "GET":
                if state["audio"] is None:
                    return httpx.Response(404)
                return httpx.Response(200, content=state["audio"])

            if path.startswith("/storage/v1/object/video-audio/") and method == "DELETE":
                state["audio"] = None
                return httpx.Response(200)

            return httpx.Response(404)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        store = SupabaseStore(
            supabase_url="https://demo.supabase.co",
            service_role_key="service-secret",
            storage_bucket="video-audio",
            client=client,
        )

        # Store >150 timeline chunks cleanly without Pinecone cap
        long_timeline = [
            {"chunk_id": f"vid1#chunk_{i}", "start": float(i * 30), "timestamp": "00:00", "text": f"Beat {i}"}
            for i in range(210)
        ]
        self.assertTrue(await store.upsert_timeline("vid1", long_timeline))
        fetched_timeline = await store.get_timeline("vid1")
        self.assertEqual(len(fetched_timeline), 210)
        self.assertEqual(fetched_timeline[-1]["text"], "Beat 209")

        # Summary + Audio save & retrieve
        self.assertTrue(await store.save_summary("vid1", "Executive summary"))
        self.assertEqual(await store.get_summary("vid1"), "Executive summary")

        saved_path = await store.save_audio_for_video("vid1", b"RIFFwavbytes")
        self.assertEqual(saved_path, "vid1/summary.wav")
        self.assertEqual(await store.get_audio_for_video("vid1"), b"RIFFwavbytes")

        # Updating summary clears stale audio
        self.assertTrue(await store.save_summary("vid1", "Regenerated summary"))
        self.assertIsNone(await store.get_audio_for_video("vid1"))

        # Delete cleans both row and audio
        await store.delete_video("vid1")
        self.assertIsNone(await store.get_video("vid1"))
        await client.aclose()


class TestRedisCoordinator(unittest.IsolatedAsyncioTestCase):
    async def test_distributed_lock_and_status(self):
        mock_redis = MagicMock()
        mock_redis.set = AsyncMock(side_effect=[True, False, True])
        mock_redis.eval = AsyncMock(return_value=1)
        mock_redis.get = AsyncMock(return_value='{"status": "processing", "stage": "chunking"}')

        coord = RedisCoordinator(redis_url="redis://localhost:6379/0", client=mock_redis)
        self.assertTrue(coord.is_configured)

        # First caller acquires lock token
        token = await coord.acquire_lock("lock:video:v1", ttl=300)
        self.assertTrue(bool(token))

        # Second caller sees empty string (lock held by another worker)
        busy_token = await coord.acquire_lock("lock:video:v1", ttl=300)
        self.assertEqual(busy_token, "")

        # Release invokes Lua check-and-delete
        await coord.release_lock("lock:video:v1", token)
        mock_redis.eval.assert_awaited_once()

        # Status roundtrip
        await coord.set_status("status:video:v1", {"status": "processing", "stage": "chunking"})
        status_data = await coord.get_status("status:video:v1")
        self.assertEqual(status_data["stage"], "chunking")
