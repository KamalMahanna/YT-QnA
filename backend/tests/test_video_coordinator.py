import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from api.services import STATUS_FAILED, STATUS_PROCESSING, STATUS_READY, VideoTaskCoordinator


class TestVideoTaskCoordinator(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.mock_store = MagicMock()
        self.mock_transcript = MagicMock()
        self.coordinator = VideoTaskCoordinator(
            store=self.mock_store,
            transcript_service=self.mock_transcript,
            groq_api_key="test_groq_key",
        )

    async def test_video_already_exists(self):
        self.mock_store.video_chunk_count.return_value = 187
        result = await self.coordinator.process_video("v123", force=False)
        self.assertEqual(result["status"], STATUS_READY)
        self.assertTrue(result.get("cached"))
        self.assertEqual(result["chunk_count"], 187)
        self.assertEqual((await self.coordinator.get_status("v123"))["chunk_count"], 187)
        self.mock_transcript.with_youtube_api.assert_not_called()

    async def test_process_video_success(self):
        self.mock_store.video_chunk_count.return_value = 0
        self.mock_transcript.with_youtube_api.return_value = [
            {"text": "Intro text segment", "start": 0.0},
            {"text": "Second text segment", "start": 5.0},
        ]

        result = await self.coordinator.process_video("v123", force=False)
        self.assertEqual(result["status"], STATUS_READY)
        self.mock_store.add_documents.assert_called_once()
        chunks = self.coordinator.get_video_chunks("v123")
        self.assertTrue(len(chunks) > 0)

    async def test_concurrent_processing_lock(self):
        """Verify that a second concurrent request while first is running gets 'processing' status."""
        self.mock_store.video_chunk_count.return_value = 0

        # Simulate a slow transcript fetch
        async def slow_fetch(vid):
            await asyncio.sleep(0.1)
            return [{"text": "Hello world", "start": 0.0}]

        # Wrap in regular method that blocks inside asyncio thread or mock
        loop = asyncio.get_running_loop()

        def blocking_fetch(vid):
            import time
            time.sleep(0.05)
            return [{"text": "Hello world", "start": 0.0}]

        self.mock_transcript.with_youtube_api.side_effect = blocking_fetch

        # Launch two tasks in parallel
        t1 = asyncio.create_task(self.coordinator.process_video("v_concurrent"))
        # Tiny yield to let t1 start and acquire the lock
        await asyncio.sleep(0.01)
        t2 = asyncio.create_task(self.coordinator.process_video("v_concurrent"))

        res1, res2 = await asyncio.gather(t1, t2)

        # One should be READY, and the other should get PROCESSING
        statuses = {res1["status"], res2["status"]}
        self.assertIn(STATUS_READY, statuses)
        self.assertIn(STATUS_PROCESSING, statuses)

    async def test_process_video_failure(self):
        self.mock_store.video_chunk_count.return_value = 0
        self.mock_transcript.with_youtube_api.side_effect = Exception("Captions disabled")
        self.mock_transcript.with_whisper.side_effect = Exception("Whisper failed")

        result = await self.coordinator.process_video("v_fail")
        self.assertEqual(result["status"], STATUS_FAILED)
        self.assertIn("error", result)

    async def test_redis_lock_blocks_concurrent_worker(self):
        mock_redis = MagicMock()
        mock_redis.is_configured = True
        mock_redis.acquire_lock = AsyncMock(return_value="")
        mock_redis.release_lock = AsyncMock()
        self.mock_store.video_chunk_count.return_value = 0

        coord = VideoTaskCoordinator(
            store=self.mock_store,
            transcript_service=self.mock_transcript,
            groq_api_key="test_groq_key",
            redis_coordinator=mock_redis,
        )
        result = await coord.process_video("v_busy")
        self.assertEqual(result["status"], STATUS_PROCESSING)
        self.mock_transcript.with_youtube_api.assert_not_called()

    async def test_process_video_persists_and_reads_full_timeline_from_supabase(self):
        mock_supa = MagicMock()
        mock_supa.is_configured = True
        mock_supa.upsert_timeline = AsyncMock(return_value=True)
        long_timeline = [
            {"chunk_id": f"v_long#chunk_{i}", "start": float(i), "timestamp": "00:00", "text": f"Segment {i}"}
            for i in range(180)
        ]
        mock_supa.get_timeline = AsyncMock(return_value=long_timeline)

        self.mock_store.video_chunk_count.return_value = 0
        self.mock_transcript.with_youtube_api.return_value = [
            {"text": "Hello world", "start": 0.0},
        ]

        coord = VideoTaskCoordinator(
            store=self.mock_store,
            transcript_service=self.mock_transcript,
            groq_api_key="test_groq_key",
            supabase_store=mock_supa,
        )

        res = await coord.process_video("v123")
        self.assertEqual(res["status"], STATUS_READY)
        mock_supa.upsert_timeline.assert_awaited_once()

        # Cold-start read for another video hits Supabase (>150 beats) without Pinecone fallback
        timeline = await coord.get_video_timeline("v_long")
        self.assertEqual(len(timeline), 180)
        self.mock_store.get_video_timeline.assert_not_called()


if __name__ == "__main__":
    unittest.main()
