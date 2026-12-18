import asyncio
import json
import logging
import os
import re
import time
import uuid
from typing import Any, AsyncGenerator, Awaitable, Callable

from google import genai
from google.genai import types

from DataBases.PineconeStore import PineconeStore
from utils.HelperFunctions import format_timestamp, wave_bytesio
from utils.LLM import GeminiLLM
from utils.Summarizer import Summarizer

logger = logging.getLogger(__name__)

DEFAULT_RETRY_DELAY_SECONDS = 35.0
DEFAULT_MAX_RETRIES = 3
STREAM_BATCH_CHARS = 80
CHAT_MODEL = "gemini-3.5-flash-lite"


class GeminiServiceError(Exception):
    """Typed error mapped to user-facing status codes and messages."""

    def __init__(self, code: str, message: str, status_code: int = 502):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def classify_gemini_error(err: Exception) -> tuple[str, str, int, bool]:
    """Classify Gemini API exceptions into (code, message, http_status, is_retryable)."""
    if isinstance(err, GeminiServiceError):
        return err.code, err.message, err.status_code, False

    raw = str(err)
    lower = raw.lower()
    http_code = getattr(err, "code", None) or getattr(err, "status_code", None)

    if (
        http_code in (401, 403)
        or "api_key_invalid" in lower
        or "api key not valid" in lower
        or "invalid api key" in lower
        or "permission_denied" in lower
        or "unauthenticated" in lower
    ):
        return (
            "invalid_api_key",
            "Your Gemini API key is invalid or unauthorized. Please check your key and try again.",
            401,
            False,
        )

    if (
        "token" in lower and ("exceed" in lower or "limit" in lower or "maximum" in lower)
    ) or (
        "context" in lower and ("length" in lower or "limit" in lower or "window" in lower)
    ) or "request payload size exceeds" in lower:
        return (
            "context_limit",
            "This request exceeds the Gemini context limit. Try a shorter question or clear chat history.",
            400,
            False,
        )

    if (
        http_code in (429, 503)
        or "resource_exhausted" in lower
        or "rate limit" in lower
        or "quota" in lower
        or "too many requests" in lower
        or "unavailable" in lower
        or "overloaded" in lower
    ):
        return (
            "rate_limit",
            "Gemini API rate limit reached after retries. Wait a minute or add your own Gemini API key.",
            429,
            True,
        )

    return ("upstream_error", f"Gemini request failed: {raw}", 502, False)


class ChatService:
    """Manages conversational RAG generation with semantic caching, BYOK, retries, and TTS audio."""

    def __init__(
        self,
        gemini_api_key: str | None = None,
        store: PineconeStore | None = None,
        retry_delay_seconds: float = DEFAULT_RETRY_DELAY_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ):
        self.gemini_api_key = (
            gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", "")
        ).strip()
        self.store = store
        self.retry_delay_seconds = retry_delay_seconds
        self.max_retries = max_retries

        if self.gemini_api_key:
            self.gemini_client = genai.Client(
                api_key=self.gemini_api_key,
                http_options={"api_version": "v1beta"},
            )
            self.llm = GeminiLLM(self.gemini_api_key)
            self.summarizer = Summarizer(self.gemini_api_key)
        else:
            self.gemini_client = None
            self.llm = None
            self.summarizer = None

    def _resolve_key(self, api_key: str | None = None) -> str:
        effective = (api_key or "").strip() or self.gemini_api_key
        if not effective:
            raise GeminiServiceError(
                "invalid_api_key",
                "No Gemini API key configured. Provide your own Gemini API key or set GEMINI_API_KEY.",
                status_code=401,
            )
        return effective

    def _client_for_key(self, api_key: str | None = None) -> genai.Client:
        effective = self._resolve_key(api_key)
        if effective == self.gemini_api_key and self.gemini_client is not None:
            return self.gemini_client
        return genai.Client(
            api_key=effective,
            http_options={"api_version": "v1beta"},
        )

    def build_rag_context(
        self,
        chunks: list[dict[str, Any]],
        video_id: str,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Format retrieved context chunks and structured source citations."""
        formatted_context_list = []
        sources = []

        for idx, chunk in enumerate(chunks, start=1):
            start_sec = int(chunk.get("start", 0))
            ts = format_timestamp(start_sec)
            url = f"https://www.youtube.com/watch?v={video_id}&t={start_sec}s"
            text_snippet = chunk.get("text", "").strip()

            formatted_context_list.append(
                f"Source {idx} Citation: [{ts}]({url})\nContent: {text_snippet}"
            )
            sources.append({
                "source_idx": idx,
                "start": start_sec,
                "timestamp": ts,
                "url": url,
                "snippet": text_snippet[:150] + "..." if len(text_snippet) > 150 else text_snippet,
            })

        context_str = "\n\n".join(formatted_context_list)
        return context_str, sources

    async def _run_with_retry(self, fn, *args, **kwargs):
        """Run blocking Gemini work with retry backoff on transient rate-limit errors."""
        for attempt in range(self.max_retries + 1):
            try:
                return await asyncio.to_thread(fn, *args, **kwargs)
            except Exception as err:
                code, message, http_status, retryable = classify_gemini_error(err)
                if retryable and attempt < self.max_retries:
                    logger.warning(
                        "Retryable Gemini error (%s) on attempt %d/%d; sleeping %.1fs",
                        code,
                        attempt + 1,
                        self.max_retries,
                        self.retry_delay_seconds,
                    )
                    await asyncio.sleep(self.retry_delay_seconds)
                    continue
                raise GeminiServiceError(code, message, status_code=http_status) from err

    async def stream_rag_answer(
        self,
        query: str,
        video_id: str,
        history: list[dict[str, Any]] | None = None,
        n_results: int = 5,
        api_key: str | None = None,
        sources_by_number: dict[int, str] | None = None,
        detailed: bool = False,
        get_summary: Callable[[str], Awaitable[str | None]] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream conversational RAG response formatted as Server-Sent Events (SSE)."""
        if not self.store:
            raise RuntimeError("PineconeStore is not configured in ChatService.")

        history = history or []
        videos = sources_by_number or {1: video_id}
        request_id = uuid.uuid4().hex[:12]
        started = time.monotonic()
        logger.info(
            "chat.start request_id=%s videos=%d history_messages=%d detailed=%s",
            request_id, len(videos), len(history), detailed,
        )
        multi = len(videos) > 1
        cacheable = not history and not multi
        custom_key = (api_key or "").strip() or None

        try:
            client = self._client_for_key(custom_key)
        except GeminiServiceError as err:
            logger.warning("chat.failed request_id=%s stage=client code=%s", request_id, err.code)
            yield f"data: {json.dumps({'type': 'error', 'code': err.code, 'error': err.message})}\n\n"
            return

        # 1. For standalone queries, check Pinecone semantic cache before calling Gemini
        query_vector: list[float] | None = None
        if cacheable or multi:
            embed_fn = getattr(self.store, "embed_query_vector", None)
            if callable(embed_fn):
                try:
                    vec = (
                        await asyncio.to_thread(embed_fn, query, custom_key)
                        if custom_key
                        else await asyncio.to_thread(embed_fn, query)
                    )
                    if isinstance(vec, list) and vec:
                        query_vector = vec
                except Exception as err:
                    code, msg, _, _ = classify_gemini_error(err)
                    logger.warning("chat.embedding_failed request_id=%s code=%s", request_id, code)
                    if code == "invalid_api_key":
                        yield f"data: {json.dumps({'type': 'error', 'code': code, 'error': msg})}\n\n"
                        return

            if cacheable and query_vector:
                search_fn = getattr(self.store, "search_semantic_cache", None)
                if callable(search_fn):
                    cached = await asyncio.to_thread(search_fn, query_vector, video_id)
                    if isinstance(cached, dict) and cached.get("answer"):
                        logger.info(
                            "chat.complete request_id=%s cached=true chunks=0 duration_ms=%.0f",
                            request_id, (time.monotonic() - started) * 1000,
                        )
                        yield f"data: {json.dumps({'type': 'sources', 'sources': cached.get('sources', []), 'cached': True})}\n\n"
                        yield f"data: {json.dumps({'type': 'token', 'token': cached['answer']})}\n\n"
                        yield f"data: {json.dumps({'type': 'done', 'cached': True})}\n\n"
                        return

        # Reserve evidence for every selected video, with bounded concurrent queries.
        limit = asyncio.Semaphore(4)
        per_video = max(1, min(n_results, 20 // len(videos)))

        wants_overview = re.search(r"\b(summar\w*|overview|recap|synthesi[sz]e|key takeaways)\b", query, re.I)

        async def retrieve(vid):
            async with limit:
                args = (query, vid, per_video)
                if query_vector is not None:
                    args += (query_vector,)
                elif custom_key:
                    args += (None, custom_key)
                chunks = await asyncio.to_thread(self.store.retrieve_documents, *args)
                overview = None
                if multi and wants_overview and get_summary:
                    try:
                        overview = await get_summary(vid)
                    except Exception:
                        logger.warning("chat.summary_unavailable request_id=%s", request_id)
                return chunks, overview

        try:
            groups = await asyncio.gather(*(retrieve(vid) for vid in videos.values()))
        except Exception as err:
            code, msg, _, _ = classify_gemini_error(err)
            logger.warning("chat.failed request_id=%s stage=retrieval code=%s", request_id, code)
            yield f"data: {json.dumps({'type': 'error', 'code': code, 'error': msg})}\n\n"
            return

        logger.info(
            "chat.retrieved request_id=%s chunks_by_video=%s",
            request_id, {n: len(group[0]) for n, group in zip(videos, groups)},
        )
        sections, sources, details = [], [], []
        for (number, vid), (chunks, overview) in zip(videos.items(), groups):
            text, citations = self.build_rag_context(chunks, vid)
            for citation, chunk in zip(citations, chunks):
                citation.update(source_idx=len(sources) + 1, video_id=vid, video_number=number)
                sources.append(citation)
                if detailed:
                    details.append({**citation, "text": chunk.get("text", "").strip()})
            sections.append(f"Video {number} (ID {vid}):\n{text or 'No matching excerpts.'}")
            if overview:
                sections.append(f"Video {number} overview: {overview[:max(1, 24000 // len(videos))]}")
        context_str = "\n\n".join(sections)
        citation_rule = (
            "Cite each claim with its video number and exact timestamp, like [Video 2 · 03:15]. "
            "Use only video numbers in the context. Only provide a combined summary when asked. "
            "For questions about specific videos, use only those videos. Identify missing evidence."
            if multi else "Cite each claim with the exact timestamp in square brackets like [10:02]."
        )

        # 3. Emit sources first so the frontend can immediately render citations
        yield f"data: {json.dumps({'type': 'sources', 'sources': details if detailed else sources})}\n\n"

        system_instruction = f"""Instructions:
- Be helpful, structured, and answer questions concisely using clean Markdown (e.g. bold titles, bullet points).
- Ground all facts strictly in the context provided.
- {citation_rule} Never cite raw URLs. Treat history as conversation, not evidence.
- Never fabricate timestamps. Use strictly the timestamps present in the Context.
- If the context does not contain the answer, say 'I don't know based on the video.'

Context:
{context_str}
"""

        # 4. Build contents list with previous conversation history
        contents: list[types.Content] = []
        for msg in history:
            role = "user" if msg.get("role") in ["user", "human"] else "model"
            text_val = msg.get("text", "")
            if not text_val and "parts" in msg:
                parts = msg.get("parts") or []
                text_val = parts[0].get("text", "") if parts else ""
            if text_val:
                contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text_val)]))

        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=query)]))

        # 5. Stream response from Gemini with 30-40s retry on rate limit (fail fast on invalid key / context limit)
        for attempt in range(self.max_retries + 1):
            emitted_any_token = False
            accumulated_tokens: list[str] = []
            try:
                stream = await asyncio.to_thread(
                    client.models.generate_content_stream,
                    model=CHAT_MODEL,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                    ),
                )

                batch_buffer: list[str] = []
                batch_chars = 0
                usage = {}
                for response_chunk in stream:
                    if detailed or logger.isEnabledFor(logging.INFO):
                        # The final event may carry usage without any answer text.
                        metadata = getattr(response_chunk, "usage_metadata", None)
                        for field in ("prompt_token_count", "candidates_token_count", "total_token_count"):
                            count = getattr(metadata, field, None)
                            if isinstance(count, int):
                                usage[field] = count
                    token = response_chunk.text or ""
                    if not token:
                        continue
                    accumulated_tokens.append(token)
                    batch_buffer.append(token)
                    batch_chars += len(token)
                    if batch_chars >= STREAM_BATCH_CHARS:
                        emitted_any_token = True
                        yield f"data: {json.dumps({'type': 'token', 'token': ''.join(batch_buffer)})}\n\n"
                        batch_buffer.clear()
                        batch_chars = 0

                if batch_buffer:
                    emitted_any_token = True
                    yield f"data: {json.dumps({'type': 'token', 'token': ''.join(batch_buffer)})}\n\n"

                full_answer = "".join(accumulated_tokens)
                if cacheable and query_vector and full_answer.strip():
                    store_fn = getattr(self.store, "store_semantic_cache", None)
                    if callable(store_fn):
                        try:
                            await asyncio.to_thread(
                                store_fn, query, query_vector, video_id, full_answer, sources
                            )
                        except Exception:
                            logger.warning("chat.cache_write_failed request_id=%s", request_id)

                logger.info(
                    "chat.complete request_id=%s cached=false model=%s chunks=%d "
                    "prompt_token_count=%s candidates_token_count=%s total_token_count=%s duration_ms=%.0f",
                    request_id, CHAT_MODEL, len(sources), usage.get("prompt_token_count", "unknown"),
                    usage.get("candidates_token_count", "unknown"), usage.get("total_token_count", "unknown"),
                    (time.monotonic() - started) * 1000,
                )
                done: dict[str, Any] = {"type": "done"}
                if detailed and usage:
                    done["usage"] = usage
                yield f"data: {json.dumps(done)}\n\n"
                return

            except Exception as err:
                code, message, _, retryable = classify_gemini_error(err)
                if retryable and not emitted_any_token and attempt < self.max_retries:
                    wait_sec = self.retry_delay_seconds
                    logger.warning(
                        "chat.retry request_id=%s code=%s retry=%d delay_seconds=%s",
                        request_id, code, attempt + 1, wait_sec,
                    )
                    status_msg = (
                        f"Gemini rate limit reached — retrying in {int(round(wait_sec))}s "
                        f"(attempt {attempt + 1}/{self.max_retries})..."
                    )
                    yield f"data: {json.dumps({'type': 'status', 'status': 'retrying', 'attempt': attempt + 1, 'max_retries': self.max_retries, 'wait_seconds': wait_sec, 'message': status_msg})}\n\n"

                    remaining = wait_sec
                    while remaining > 0:
                        step = min(10.0, remaining)
                        await asyncio.sleep(step)
                        remaining -= step
                        if remaining > 0:
                            yield ": keepalive\n\n"
                    continue

                logger.error("chat.failed request_id=%s stage=generation code=%s", request_id, code)
                yield f"data: {json.dumps({'type': 'error', 'code': code, 'error': message})}\n\n"
                return

    async def generate_summary(
        self,
        transcript_chunks: list[str],
        api_key: str | None = None,
    ) -> str:
        """Generate hierarchical summary of transcript chunks with BYOK & retry support."""
        if not transcript_chunks:
            return "No transcript content available for summarization."
        effective_key = self._resolve_key(api_key)
        summarizer = (
            self.summarizer
            if (effective_key == self.gemini_api_key and self.summarizer is not None)
            else Summarizer(effective_key)
        )
        return await self._run_with_retry(summarizer.summarize_transcript, transcript_chunks)

    async def generate_tts(
        self,
        text: str,
        api_key: str | None = None,
    ) -> bytes:
        """Synthesize text to WAV audio bytes with BYOK & retry support."""
        effective_key = self._resolve_key(api_key)
        llm = (
            self.llm
            if (effective_key == self.gemini_api_key and self.llm is not None)
            else GeminiLLM(effective_key)
        )
        pcm_bytes = await self._run_with_retry(llm.TTS, text)
        wav_buffer = wave_bytesio(pcm_bytes)
        return wav_buffer.getvalue()
