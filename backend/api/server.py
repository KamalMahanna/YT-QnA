import asyncio
import inspect
import logging
import os
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from api.chat_service import ChatService, GeminiServiceError
from api.services import (
    STATUS_PROCESSING,
    STATUS_READY,
    VideoTaskCoordinator,
)
from DataBases.PineconeStore import PineconeStore
from DataBases.RedisLock import RedisCoordinator
from DataBases.SupabaseStore import SupabaseStore
from utils.HelperFunctions import get_video_id

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("yt_qna_api")


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


# Pydantic Schemas
class ProcessVideoRequest(BaseModel):
    url: str = Field(..., description="YouTube video URL or 11-char video ID")
    force: bool = Field(False, description="Force re-indexing even if already cached")


class ChatStreamRequest(BaseModel):
    detailed: bool = False
    video_id: str | None = None
    video_ids: list[str] | None = None
    video_numbers: list[int] | None = None
    prompt: str
    history: list[dict[str, Any]] = []


class SummaryRequest(BaseModel):
    video_id: str
    force: bool = Field(False, description="Force regeneration even if cached in Supabase")


class TTSRequest(BaseModel):
    text: str
    video_id: str | None = Field(None, description="Optional video ID for Supabase Storage audio caching")
    force: bool = Field(False, description="Force TTS regeneration even if cached")


def create_app(
    store: PineconeStore | None = None,
    coordinator: VideoTaskCoordinator | None = None,
    chat_service: ChatService | None = None,
    supabase_store: SupabaseStore | None = None,
    redis_coordinator: RedisCoordinator | None = None,
) -> FastAPI:
    """Application factory for dependency injection and testing."""

    pinecone_key = os.getenv("PINECONE_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")

    if store is None and pinecone_key and gemini_key:
        try:
            store = PineconeStore(pinecone_api_key=pinecone_key, gemini_api_key=gemini_key)
            logger.info("PineconeStore initialized successfully")
        except Exception as e:
            logger.warning("Could not initialize PineconeStore at startup: %s", e)

    if supabase_store is None:
        supabase_store = SupabaseStore()
        if supabase_store.is_configured:
            logger.info("SupabaseStore configured (bucket=%s)", supabase_store.bucket)

    if redis_coordinator is None:
        redis_coordinator = RedisCoordinator()
        if redis_coordinator.is_configured:
            logger.info("RedisCoordinator configured for distributed locking")

    if coordinator is None:
        coordinator = VideoTaskCoordinator(
            store=store,
            supabase_store=supabase_store,
            redis_coordinator=redis_coordinator,
        )

    if chat_service is None and gemini_key:
        try:
            chat_service = ChatService(gemini_api_key=gemini_key, store=store)
            logger.info("ChatService initialized successfully")
        except Exception as e:
            logger.warning("Could not initialize ChatService at startup: %s", e)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("Starting YouTube QnA API server...")
        yield
        logger.info("Shutting down YouTube QnA API server...")
        if app.state.supabase_store:
            await app.state.supabase_store.aclose()
        if app.state.redis_coordinator:
            await app.state.redis_coordinator.aclose()

    app = FastAPI(
        title="YouTube QnA API",
        version="1.0.0",
        description="YouTube QnA API with Pinecone RAG + semantic cache, Supabase persistence, Redis locking, and BYOK support.",
        lifespan=lifespan,
    )

    # Enable CORS for local development and Render/Vercel frontends
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.store = store
    app.state.coordinator = coordinator
    app.state.chat_service = chat_service
    app.state.supabase_store = supabase_store
    app.state.redis_coordinator = redis_coordinator
    app.state.summary_locks: dict[str, asyncio.Lock] = {}

    def _get_chat_service(user_api_key: str | None) -> ChatService:
        if app.state.chat_service is not None:
            if not app.state.chat_service.store and app.state.store:
                app.state.chat_service.store = app.state.store
            return app.state.chat_service
        clean_key = (user_api_key or "").strip()
        if clean_key:
            return ChatService(gemini_api_key=clean_key, store=app.state.store)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ChatService is not initialized. Provide your own X-Gemini-Api-Key or configure GEMINI_API_KEY.",
        )

    @app.get("/api/health")
    async def health_check():
        """Health check and cold-start wake endpoint."""
        return {
            "status": "ok",
            "service": "yt-qna-backend",
            "version": "1.0.0",
            "pinecone_ready": app.state.store is not None,
            "supabase_ready": bool(app.state.supabase_store and app.state.supabase_store.is_configured),
            "redis_ready": bool(app.state.redis_coordinator and app.state.redis_coordinator.is_configured),
        }

    @app.post("/api/video/process")
    async def process_video(req: ProcessVideoRequest):
        """Process YouTube video transcript and index in Pinecone + Supabase."""
        video_id = get_video_id(req.url)
        if not video_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid YouTube URL. Could not extract valid 11-character video ID.",
            )

        if not app.state.coordinator.store and app.state.store:
            app.state.coordinator.store = app.state.store

        result = await app.state.coordinator.process_video(video_id, force=req.force)
        res_status = result.get("status")

        if res_status == STATUS_PROCESSING:
            return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=result)
        elif res_status == STATUS_READY:
            return JSONResponse(status_code=status.HTTP_200_OK, content=result)
        else:
            return JSONResponse(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, content=result)

    @app.get("/api/video/status/{video_id}")
    async def get_video_status(video_id: str):
        """Poll processing status of a video."""
        return await _maybe_await(app.state.coordinator.get_status(video_id))

    @app.get("/api/video/timeline/{video_id}")
    async def get_video_timeline(video_id: str):
        """Retrieve complete chronological transcript timeline beats."""
        timeline = await _maybe_await(app.state.coordinator.get_video_timeline(video_id))
        return {"video_id": video_id, "timeline": timeline}

    @app.post("/api/chat/stream")
    async def chat_stream(
        req: ChatStreamRequest,
        x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-Api-Key"),
    ):
        """Stream conversational RAG response via Server-Sent Events (SSE)."""
        chat_svc = _get_chat_service(x_gemini_api_key)
        clean_key = (x_gemini_api_key or "").strip() or None

        ids = req.video_ids if req.video_ids is not None else ([req.video_id] if req.video_id else [])
        numbers = req.video_numbers if req.video_numbers is not None else list(range(1, len(ids) + 1))
        if (not ids or not all(ids) or len(set(ids)) != len(ids)
                or len(numbers) != len(ids) or len(set(numbers)) != len(ids) or min(numbers) < 1):
            raise HTTPException(status_code=422, detail="Select valid video sources.")
        options = {}
        if req.detailed:
            options["detailed"] = True
        if clean_key:
            options["api_key"] = clean_key
        if req.video_ids is not None:
            options["sources_by_number"] = dict(zip(numbers, ids))
            supa = app.state.supabase_store
            if len(ids) > 1 and supa and supa.is_configured:
                options["get_summary"] = supa.get_summary
        stream = chat_svc.stream_rag_answer(
            query=req.prompt, video_id=ids[0], history=req.history, **options,
        )

        return StreamingResponse(
            stream,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/video/summary")
    async def get_video_summary(
        req: SummaryRequest,
        x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-Api-Key"),
    ):
        """Retrieve cached summary from Supabase or generate with Gemini."""
        supa = app.state.supabase_store
        if not req.force and supa and supa.is_configured:
            cached_summary = await supa.get_summary(req.video_id)
            if cached_summary:
                return {"video_id": req.video_id, "summary": cached_summary, "cached": True}

        chat_svc = _get_chat_service(x_gemini_api_key)
        clean_key = (x_gemini_api_key or "").strip() or None

        summary_lock = app.state.summary_locks.setdefault(req.video_id, asyncio.Lock())
        async with summary_lock:
            if not req.force and supa and supa.is_configured:
                cached_summary = await supa.get_summary(req.video_id)
                if cached_summary:
                    return {"video_id": req.video_id, "summary": cached_summary, "cached": True}

            if isinstance(app.state.coordinator, VideoTaskCoordinator):
                chunks = await app.state.coordinator.get_video_chunks_async(req.video_id)
            else:
                chunks = await _maybe_await(app.state.coordinator.get_video_chunks(req.video_id))

            if not chunks and app.state.store:
                chunks = app.state.store.get_video_chunks(req.video_id)

            if not chunks:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"No transcript chunks found for video {req.video_id}. Please process the video first.",
                )

            try:
                summary_text = (
                    await chat_svc.generate_summary(chunks, api_key=clean_key)
                    if clean_key
                    else await chat_svc.generate_summary(chunks)
                )
            except GeminiServiceError as err:
                return JSONResponse(
                    status_code=err.status_code,
                    content={"code": err.code, "detail": err.message},
                )

            if supa and supa.is_configured and summary_text.strip():
                await supa.save_summary(req.video_id, summary_text)

            return {"video_id": req.video_id, "summary": summary_text, "cached": False}

    @app.post("/api/video/tts")
    async def get_video_tts(
        req: TTSRequest,
        x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-Api-Key"),
    ):
        """Serve cached WAV audio from Supabase Storage or synthesize via Gemini TTS."""
        if not req.text.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Text cannot be empty.",
            )

        supa = app.state.supabase_store
        if req.video_id and not req.force and supa and supa.is_configured:
            cached_wav = await supa.get_audio_for_video(req.video_id)
            if cached_wav:
                return Response(content=cached_wav, media_type="audio/wav")

        chat_svc = _get_chat_service(x_gemini_api_key)
        clean_key = (x_gemini_api_key or "").strip() or None

        try:
            wav_bytes = (
                await chat_svc.generate_tts(req.text, api_key=clean_key)
                if clean_key
                else await chat_svc.generate_tts(req.text)
            )
        except GeminiServiceError as err:
            return JSONResponse(
                status_code=err.status_code,
                content={"code": err.code, "detail": err.message},
            )
        except Exception as e:
            logger.exception("TTS audio synthesis failed: %s", e)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"TTS synthesis failed: {e}",
            )

        if req.video_id and supa and supa.is_configured:
            await supa.save_audio_for_video(req.video_id, wav_bytes)

        return Response(content=wav_bytes, media_type="audio/wav")

    return app


# Default app instance for uvicorn
app = create_app()
