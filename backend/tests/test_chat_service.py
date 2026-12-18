import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from api.chat_service import ChatService


class TestChatService(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.mock_store = MagicMock()

    @patch("api.chat_service.genai.Client")
    @patch("api.chat_service.GeminiLLM")
    @patch("api.chat_service.Summarizer")
    async def test_detailed_stream(self, _summary, _llm, client):
        models = client.return_value.models
        models.generate_content_stream.return_value = [
            MagicMock(text="Answer", usage_metadata=None),
            MagicMock(text="", usage_metadata=MagicMock(
                prompt_token_count=123, candidates_token_count=32, total_token_count=165,
            )),
        ]
        text = "A long chunk " * 25 + "with a final sentence."
        self.mock_store.retrieve_documents.return_value = [{"start": 15, "text": text}]
        service = ChatService(gemini_api_key="fake_key", store=self.mock_store)

        async def stream(detailed):
            return [json.loads(e[6:]) async for e in service.stream_rag_answer(
                "Question", "abc", detailed=detailed, sources_by_number={2: "abc"}
            )]

        with self.assertLogs("api.chat_service", level="INFO") as logs:
            regular = await stream(False)
        output = "\n".join(logs.output)
        for field in ("chunks_by_video={2: 1}", "prompt_token_count=123",
                      "candidates_token_count=32", "total_token_count=165", "duration_ms="):
            self.assertIn(field, output)
        for private in ("Question", "A long chunk", "fake_key", "Answer"):
            self.assertNotIn(private, output)
        self.assertNotIn("text", regular[0]["sources"][0])
        self.assertNotIn("usage", regular[-1])
        models.get.assert_not_called()
        events = await stream(True)
        source = events[0]["sources"][0]
        self.assertEqual(source["text"], text)
        self.assertEqual(source["video_number"], 2)
        self.assertIn(text, models.generate_content_stream.call_args.kwargs["config"].system_instruction)
        self.assertEqual(events[-1]["usage"], {
            "prompt_token_count": 123, "candidates_token_count": 32,
            "total_token_count": 165,
        })
        models.get.assert_not_called()

    @patch("api.chat_service.genai.Client")
    @patch("api.chat_service.GeminiLLM")
    @patch("api.chat_service.Summarizer")
    async def test_multi_video_evidence(self, _summary, _llm, client):
        store = self.mock_store
        store.embed_query_vector.return_value = [0.3]
        store.retrieve_documents.side_effect = lambda q, vid, n, vec: [
            {"start": 12, "text": f"Excerpt from {vid}"}
        ]
        service = ChatService(gemini_api_key="fake_key", store=store)
        events = [json.loads(e[6:]) async for e in service.stream_rag_answer(
            "Compare", "abc", sources_by_number={1: "abc", 3: "xyz"}
        )]
        store.embed_query_vector.assert_called_once_with("Compare")
        store.retrieve_documents.assert_any_call("Compare", "abc", 5, [0.3])
        store.retrieve_documents.assert_any_call("Compare", "xyz", 5, [0.3])
        store.search_semantic_cache.assert_not_called()
        store.store_semantic_cache.assert_not_called()
        self.assertEqual([(s["video_number"], s["video_id"]) for s in events[0]["sources"]],
                         [(1, "abc"), (3, "xyz")])
        prompt = client.return_value.models.generate_content_stream.call_args.kwargs["config"].system_instruction
        self.assertIn("Excerpt from abc", prompt)
        self.assertIn("Excerpt from xyz", prompt)

        cached = AsyncMock(return_value="Saved overview")
        for question in ("Compare", "Give a combined summary"):
            _ = [e async for e in service.stream_rag_answer(
                question, "abc", sources_by_number={1: "abc", 3: "xyz"}, get_summary=cached
            )]
            prompt = client.return_value.models.generate_content_stream.call_args.kwargs["config"].system_instruction
            self.assertEqual(prompt.count("Saved overview"), 0 if question == "Compare" else 2)
        self.assertEqual(cached.await_count, 2)

    @patch("api.chat_service.genai.Client")
    @patch("api.chat_service.GeminiLLM")
    @patch("api.chat_service.Summarizer")
    def test_build_rag_context(self, mock_sum_cls, mock_llm_cls, mock_genai_client_cls):
        service = ChatService(gemini_api_key="fake_key", store=self.mock_store)

        chunks = [
            {"start": 30, "text": "This is segment 1."},
            {"start": 125, "text": "This is segment 2."},
        ]

        context_str, sources = service.build_rag_context(chunks, "v123")
        self.assertIn("[00:30](https://www.youtube.com/watch?v=v123&t=30s)", context_str)
        self.assertIn("[02:05](https://www.youtube.com/watch?v=v123&t=125s)", context_str)
        self.assertEqual(len(sources), 2)
        self.assertEqual(sources[0]["timestamp"], "00:30")
        self.assertEqual(sources[1]["timestamp"], "02:05")

    @patch("api.chat_service.genai.Client")
    @patch("api.chat_service.GeminiLLM")
    @patch("api.chat_service.Summarizer")
    async def test_stream_rag_answer(self, mock_sum_cls, mock_llm_cls, mock_genai_client_cls):
        mock_client = MagicMock()
        mock_genai_client_cls.return_value = mock_client

        # Mock chunk stream response
        chunk1 = MagicMock(text="Hello ")
        chunk2 = MagicMock(text="world!")
        mock_client.models.generate_content_stream.return_value = [chunk1, chunk2]

        self.mock_store.retrieve_documents.return_value = [
            {"start": 10, "text": "Relevant snippet."}
        ]

        service = ChatService(gemini_api_key="fake_key", store=self.mock_store)

        events = []
        async for sse_event in service.stream_rag_answer("What is this?", "v123"):
            events.append(sse_event)

        # First event is sources
        self.assertTrue(events[0].startswith("data: "))
        evt0 = json.loads(events[0][6:])
        self.assertEqual(evt0["type"], "sources")
        self.assertEqual(len(evt0["sources"]), 1)

        # Tokens
        tokens = [json.loads(e[6:])["token"] for e in events if json.loads(e[6:])["type"] == "token"]
        self.assertEqual("".join(tokens), "Hello world!")

        # Done event
        last_evt = json.loads(events[-1][6:])
        self.assertEqual(last_evt["type"], "done")

    @patch("api.chat_service.genai.Client")
    @patch("api.chat_service.GeminiLLM")
    @patch("api.chat_service.Summarizer")
    async def test_generate_summary(self, mock_sum_cls, mock_llm_cls, mock_genai_client_cls):
        mock_sum = MagicMock()
        mock_sum.summarize_transcript.return_value = "Video summary result."
        mock_sum_cls.return_value = mock_sum

        service = ChatService(gemini_api_key="fake_key", store=self.mock_store)
        summary = await service.generate_summary(["chunk1", "chunk2"])
        self.assertEqual(summary, "Video summary result.")

    @patch("api.chat_service.genai.Client")
    @patch("api.chat_service.GeminiLLM")
    @patch("api.chat_service.Summarizer")
    async def test_stream_rag_answer_semantic_cache_hit(
        self, mock_sum_cls, mock_llm_cls, mock_genai_client_cls
    ):
        mock_client = MagicMock()
        mock_genai_client_cls.return_value = mock_client

        cached_sources = [{"source_idx": 1, "start": 42, "timestamp": "00:42", "url": "u", "snippet": "s"}]
        self.mock_store.embed_query_vector.return_value = [0.1] * 768
        self.mock_store.search_semantic_cache.return_value = {
            "answer": "Cached conclusion [00:42].",
            "sources": cached_sources,
            "score": 0.97,
        }

        service = ChatService(gemini_api_key="fake_key", store=self.mock_store)
        with self.assertLogs("api.chat_service", level="INFO") as logs:
            events = [e async for e in service.stream_rag_answer("Core conclusions?", "v123")]
        self.assertIn("cached=true chunks=0", logs.output[-1])

        parsed = [json.loads(e[6:]) for e in events]
        self.assertEqual(parsed[0]["type"], "sources")
        self.assertTrue(parsed[0]["cached"])
        self.assertEqual(parsed[0]["sources"], cached_sources)
        self.assertEqual(parsed[1], {"type": "token", "token": "Cached conclusion [00:42]."})
        self.assertEqual(parsed[2], {"type": "done", "cached": True})
        self.mock_store.retrieve_documents.assert_not_called()
        mock_client.models.generate_content_stream.assert_not_called()

    @patch("api.chat_service.genai.Client")
    @patch("api.chat_service.GeminiLLM")
    @patch("api.chat_service.Summarizer")
    async def test_stream_rag_answer_semantic_cache_miss_stores_result(
        self, mock_sum_cls, mock_llm_cls, mock_genai_client_cls
    ):
        mock_client = MagicMock()
        mock_genai_client_cls.return_value = mock_client
        mock_client.models.generate_content_stream.return_value = [
            MagicMock(text="Answer "),
            MagicMock(text="[00:10]."),
        ]

        query_vec = [0.2] * 768
        self.mock_store.embed_query_vector.return_value = query_vec
        self.mock_store.search_semantic_cache.return_value = None
        self.mock_store.retrieve_documents.return_value = [{"start": 10, "text": "Snippet"}]

        service = ChatService(gemini_api_key="fake_key", store=self.mock_store)
        events = [e async for e in service.stream_rag_answer("What is X?", "v123")]

        self.mock_store.retrieve_documents.assert_called_once_with("What is X?", "v123", 5, query_vec)
        self.mock_store.store_semantic_cache.assert_called_once()
        store_args = self.mock_store.store_semantic_cache.call_args.args
        self.assertEqual(store_args[0], "What is X?")
        self.assertEqual(store_args[1], query_vec)
        self.assertEqual(store_args[2], "v123")
        self.assertEqual(store_args[3], "Answer [00:10].")
        self.assertEqual(json.loads(events[-1][6:])["type"], "done")

    @patch("api.chat_service.genai.Client")
    @patch("api.chat_service.GeminiLLM")
    @patch("api.chat_service.Summarizer")
    async def test_stream_rag_answer_skips_semantic_cache_with_history(
        self, mock_sum_cls, mock_llm_cls, mock_genai_client_cls
    ):
        mock_client = MagicMock()
        mock_genai_client_cls.return_value = mock_client
        mock_client.models.generate_content_stream.return_value = [MagicMock(text="Follow-up.")]
        self.mock_store.retrieve_documents.return_value = [{"start": 5, "text": "Context"}]

        service = ChatService(gemini_api_key="fake_key", store=self.mock_store)
        history = [{"role": "user", "text": "Hi"}, {"role": "model", "text": "Hello"}]
        _ = [e async for e in service.stream_rag_answer("Explain more", "v123", history=history)]

        self.mock_store.embed_query_vector.assert_not_called()
        self.mock_store.search_semantic_cache.assert_not_called()
        self.mock_store.store_semantic_cache.assert_not_called()
        self.mock_store.retrieve_documents.assert_called_once_with("Explain more", "v123", 5)

    @patch("api.chat_service.genai.Client")
    @patch("api.chat_service.GeminiLLM")
    @patch("api.chat_service.Summarizer")
    async def test_stream_rag_answer_rate_limit_retries_then_succeeds(
        self, mock_sum_cls, mock_llm_cls, mock_genai_client_cls
    ):
        mock_client = MagicMock()
        mock_genai_client_cls.return_value = mock_client
        mock_client.models.generate_content_stream.side_effect = [
            Exception("429 RESOURCE_EXHAUSTED: rate limit"),
            [MagicMock(text="Recovered answer.")],
        ]
        self.mock_store.retrieve_documents.return_value = [{"start": 10, "text": "Snippet"}]

        service = ChatService(
            gemini_api_key="fake_key",
            store=self.mock_store,
            retry_delay_seconds=0.01,
            max_retries=2,
        )
        events = [e async for e in service.stream_rag_answer("Test retry", "v123")]
        data_events = [json.loads(e[6:]) for e in events if e.startswith("data: ")]

        statuses = [ev for ev in data_events if ev["type"] == "status"]
        tokens = [ev["token"] for ev in data_events if ev["type"] == "token"]
        self.assertEqual(len(statuses), 1)
        self.assertEqual(statuses[0]["status"], "retrying")
        self.assertEqual("".join(tokens), "Recovered answer.")
        self.assertEqual(mock_client.models.generate_content_stream.call_count, 2)

    @patch("api.chat_service.genai.Client")
    @patch("api.chat_service.GeminiLLM")
    @patch("api.chat_service.Summarizer")
    async def test_stream_rag_answer_invalid_key_and_context_limit_fail_fast(
        self, mock_sum_cls, mock_llm_cls, mock_genai_client_cls
    ):
        mock_client = MagicMock()
        mock_genai_client_cls.return_value = mock_client
        self.mock_store.retrieve_documents.return_value = [{"start": 10, "text": "Snippet"}]

        service = ChatService(
            gemini_api_key="fake_key",
            store=self.mock_store,
            retry_delay_seconds=0.01,
            max_retries=3,
        )

        # Invalid API key fails without retrying
        mock_client.models.generate_content_stream.side_effect = Exception("401 API_KEY_INVALID")
        events_key = [e async for e in service.stream_rag_answer("Hi", "v123", api_key="bad_user_key")]
        err_key = json.loads(events_key[-1][6:])
        self.assertEqual(err_key["type"], "error")
        self.assertEqual(err_key["code"], "invalid_api_key")
        self.assertEqual(mock_client.models.generate_content_stream.call_count, 1)

        # Context limit fails without retrying
        mock_client.models.generate_content_stream.reset_mock()
        mock_client.models.generate_content_stream.side_effect = Exception(
            "400 The input token count exceeds the maximum number of tokens allowed"
        )
        events_ctx = [e async for e in service.stream_rag_answer("Hi", "v123")]
        err_ctx = json.loads(events_ctx[-1][6:])
        self.assertEqual(err_ctx["type"], "error")
        self.assertEqual(err_ctx["code"], "context_limit")
        self.assertEqual(mock_client.models.generate_content_stream.call_count, 1)

    @patch("api.chat_service.genai.Client")
    @patch("api.chat_service.GeminiLLM")
    @patch("api.chat_service.Summarizer")
    async def test_byok_used_for_summary_and_tts(
        self, mock_sum_cls, mock_llm_cls, mock_genai_client_cls
    ):
        server_sum = MagicMock()
        user_sum = MagicMock()
        user_sum.summarize_transcript.return_value = "User key summary"
        mock_sum_cls.side_effect = [server_sum, user_sum]

        server_llm = MagicMock()
        user_llm = MagicMock()
        user_llm.TTS.return_value = b"\x00\x01"
        mock_llm_cls.side_effect = [server_llm, user_llm]

        service = ChatService(gemini_api_key="server_key", store=self.mock_store)
        summary = await service.generate_summary(["chunk"], api_key="user_key_123")
        wav = await service.generate_tts("hello", api_key="user_key_123")

        self.assertEqual(summary, "User key summary")
        self.assertTrue(wav.startswith(b"RIFF"))
        mock_sum_cls.assert_any_call("user_key_123")
        mock_llm_cls.assert_any_call("user_key_123")

    @patch("api.chat_service.genai.Client")
    @patch("api.chat_service.GeminiLLM")
    @patch("api.chat_service.Summarizer")
    async def test_stream_rag_answer_batches_tokens_and_uses_flash_lite(
        self, mock_sum_cls, mock_llm_cls, mock_genai_client_cls
    ):
        mock_client = MagicMock()
        mock_genai_client_cls.return_value = mock_client
        # 10 chunks of 20 chars (200 chars total) should be batched into fewer than 10 SSE events
        mock_client.models.generate_content_stream.return_value = [
            MagicMock(text=f"chunk-{i:02d}-12345678901") for i in range(10)
        ]
        self.mock_store.retrieve_documents.return_value = [{"start": 10, "text": "Snippet"}]

        service = ChatService(gemini_api_key="fake_key", store=self.mock_store)
        events = [e async for e in service.stream_rag_answer("Batch test", "v123", history=[{"role": "user", "text": "hi"}])]

        call_kwargs = mock_client.models.generate_content_stream.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "gemini-3.5-flash-lite")

        token_events = [json.loads(e[6:])["token"] for e in events if json.loads(e[6:])["type"] == "token"]
        self.assertLess(len(token_events), 10)
        self.assertEqual(
            "".join(token_events),
            "".join(f"chunk-{i:02d}-12345678901" for i in range(10)),
        )


if __name__ == "__main__":
    unittest.main()
