# YouTube QnA — Studio Edition

A full-stack video conversational intelligence application built with a decoupled **FastAPI** backend and a warm **Sticker Design Language** React 19 frontend. Optimized for **Render Free Tier** using **Pinecone Serverless** (RAG + semantic Q&A caching), **Supabase** (Postgres + Storage for timelines, summaries, and TTS audio), **Redis** (distributed ingestion lock and shared status), and **Google Gemini** with optional Bring-Your-Own-Key (**BYOK**) support.

---

## Features

- **Warm Sticker Design System:**
  - Single light theme (`#F47A20` orange paper, `#FFE9CF` cream bands/cards, `#2B1608` chocolate brown ink/borders, `#FFC857` sesame labels) paired with **Bagel Fat One** display headings and **DM Sans** body/UI typography.
  - Hard `4px 4px 0 #2B1608` offset shadows, `3px` solid brown borders, `motion/react` spring slap-on entrance and hover-straighten interactions, plus `prefers-reduced-motion` support.
- **Synchronized Video Player & Scroll-Sync Timeline:**
  - Embedded YouTube IFrame player (`0.25s` playhead polling) linked to chronological transcript beats with search filtering, auto-follow toggle, and clickable `[MM:SS]` timestamp chips.
  - Full ordered timelines are persisted in **Supabase Postgres** (`public.videos`), removing Pinecone's 150-chunk zero-vector fallback cap on long lectures.
- **Real-Time SSE Chat & Pinecone Semantic Q&A Cache:**
  - Token-by-token streaming RAG using `gemini-2.5-flash` with clickable inline timestamp citations.
  - Standalone first-turn queries (`history == []`) embed once via `gemini-embedding-2` (768-dim) and check a dedicated Pinecone `__qa_cache__` namespace (`score >= 0.94`). Cache hits stream immediately without calling Gemini; cache misses reuse the exact query vector for RAG retrieval and store the answer (under 36 KB metadata limit).
- **Optional BYOK, Smart Retries & Typed Errors:**
  - Users can optionally supply a personal Gemini API key (`X-Gemini-Api-Key`, stored in browser `sessionStorage` only) for Q&A, summaries, and TTS audio.
  - Invalid key (`401`) and context-limit (`400`) errors fail fast with clear user-facing messages. Rate-limit/transient overload errors (`429`/`503`) retry up to 3 times with a `35s` backoff while emitting SSE `status` updates and `: keepalive` heartbeats.
- **Persistent Executive Summaries & Voice Briefings:**
  - Hierarchical map-reduce summaries are cached per `video_id` in **Supabase Postgres** (bypassed on **Regenerate** via `force: true`).
  - Synthesized `gemini-3.8-flash-tts` WAV briefings are cached in **Supabase Storage** (`{video_id}/summary.wav`) and automatically invalidated when a summary is regenerated or a video is re-indexed.
- **Distributed Single-Flight Ingestion Lock:**
  - **Redis** (`SET lock:video:{video_id} <token> NX EX 300` + Lua compare-and-delete release) coordinates concurrent requests for the same unindexed video across workers and shares `status:video:{video_id}` (`processing` / `ready` / `failed`). Automatically falls back to an in-memory `asyncio.Lock` when `REDIS_URL` is unset.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Client ["Client Browser (React 19 + Tailwind v4)"]
        UI["Sticker UI + BYOK Panel"]
        YT["YouTube IFrame Player"]
        BrowserStore["localStorage (Chat, Summary, Recents) + sessionStorage (BYOK)"]
    end

    subgraph Backend ["FastAPI Service (Render Free Tier)"]
        API["REST + SSE Endpoints (server.py)"]
        Coord["VideoTaskCoordinator (services.py)"]
        ChatSvc["ChatService (Retry + Error Classifier)"]
        Transcript["YouTube Captions + Groq Whisper Fallback"]
    end

    subgraph DataLayer ["Cloud Data, Cache & AI"]
        Redis[("Redis (Distributed Lock + Job Status)")]
        Pinecone[("Pinecone Serverless (video_id Chunks + __qa_cache__)")]
        SupaDB[("Supabase Postgres (public.videos: timeline, summary, audio_path)")]
        SupaStore[("Supabase Storage (video-audio/{video_id}/summary.wav)")]
        Gemini["Google Gemini (Flash, Embeddings, TTS)"]
    end

    UI -- "1. POST /api/video/process" --> API
    API --> Coord
    Coord <--> Redis
    Coord --> Transcript
    Coord -- "Embed + Upsert Chunks" --> Pinecone
    Coord -- "Upsert Full Timeline" --> SupaDB

    UI -- "2. POST /api/chat/stream (+ optional X-Gemini-Api-Key)" --> API
    API --> ChatSvc
    ChatSvc -- "1x Embed + Semantic Cache Check (__qa_cache__)" --> Pinecone
    ChatSvc -- "Miss: Retrieve Chunks + Stream SSE" --> Gemini
    ChatSvc -- "Save Cache Entry" --> Pinecone

    UI -- "3. POST /api/video/summary & /api/video/tts" --> API
    API <--> SupaDB
    API <--> SupaStore
    API -- "Generate on Miss / force=true" --> ChatSvc

    UI -- "4. Seek [MM:SS]" --> YT
    UI <--> BrowserStore
```

### Key Request Flows

1. **Video Ingestion (`POST /api/video/process`, `GET /api/video/status/{video_id}`, `GET /api/video/timeline/{video_id}`):**

   - Checks Pinecone for existing video vectors unless `force=true`.
   - Acquires a distributed Redis lock (`lock:video:{video_id}`) so simultaneous requests for the same unindexed video process only once; concurrent callers receive HTTP `202` and poll `/api/video/status/{video_id}`.
   - Fetches YouTube captions (falling back to Groq `whisper-large-v3-turbo`), chunks into ~1,000-char timestamped segments, upserts 768-dim vectors to Pinecone (`namespace=video_id`), and saves the full ordered timeline to Supabase `public.videos`.
   - When `force=true`, clears the Pinecone video namespace, matching `__qa_cache__` entries, Supabase `videos` row, and stored `summary.wav`.
2. **Streaming Q&A (`POST /api/chat/stream`):**

   - Uses `X-Gemini-Api-Key` if provided, otherwise the server `GEMINI_API_KEY`.
   - For standalone queries (`history == []`), embeds once and queries Pinecone `__qa_cache__` (`filter={"video_id": ...}`, `score >= 0.94`). Hits return cached `sources`, `token`, and `done` SSE events immediately; misses reuse the same vector for RAG retrieval, stream Gemini tokens, and persist the answer back to `__qa_cache__`.
   - Classifies upstream failures: `invalid_api_key` (`401`) and `context_limit` (`400`) abort immediately; `rate_limit` (`429`/`503`) retries up to 3 times (`35s` wait) while streaming SSE `status` notices and `: keepalive` heartbeats.
3. **Summaries & Voice Briefings (`POST /api/video/summary`, `POST /api/video/tts`):**

   - Summaries check Supabase Postgres (`public.videos.summary`) unless `force=true` (triggered by **Regenerate**), guarded by a per-video `asyncio.Lock` to prevent duplicate generation.
   - Regenerating a summary clears stale `audio_path` and deletes `{video_id}/summary.wav` in Supabase Storage.
   - TTS audio checks Supabase Storage (`{video_id}/summary.wav`) first, synthesizing and uploading on cache miss.

---

## Repository Structure

```
YT-QnA/
├── backend/                              # Python Backend (FastAPI)
│   ├── api/
│   │   ├── server.py                     # FastAPI app, routes, BYOK header & error responses
│   │   ├── services.py                   # VideoTaskCoordinator (Redis lock + Supabase + Pinecone)
│   │   └── chat_service.py               # RAG SSE streaming, semantic cache, 429 retry, TTS
│   ├── DataBases/
│   │   ├── PineconeStore.py              # Transcript vectors + __qa_cache__ semantic cache
│   │   ├── SupabaseStore.py              # Async httpx client for Supabase Postgres & Storage
│   │   ├── RedisLock.py                  # Async Redis distributed lock (Lua release) & status
│   │   ├── supabase_schema.sql           # public.videos table DDL
│   │   └── VectorStore.py                # Legacy local vector store
│   ├── utils/                            # Transcript, HelperFunctions, LLM, Summarizer, AudioDownloader
│   ├── tests/                            # 36 unit & endpoint tests across 5 test files
│   ├── requirements.txt                  # Python dependencies
│   ├── Dockerfile
│   ├── streamlit_app.py                  # Legacy Streamlit app (preserved)
│   └── .env.example
├── frontend/                             # React 19 + TypeScript + Vite Sticker UI
│   ├── src/
│   │   ├── components/
│   │   │   ├── StickerPrimitives.tsx     # StickerButton, StickerLabel, StickerCard, Section
│   │   │   ├── Navbar.tsx                # 80px orange header + mobile menu drawer
│   │   │   ├── Sidebar.tsx               # Collapsible cream rail + recent sessions
│   │   │   ├── HeroSection.tsx           # Sticker hero, URL bar, rotated preview cards
│   │   │   ├── StorylineSection.tsx      # Alternating Cream / Orange / Brown architecture bands
│   │   │   ├── YouTubePlayer.tsx         # Framed YouTube IFrame player (0.25s polling)
│   │   │   ├── TimelineStream.tsx        # Scroll-synced transcript stream & search
│   │   │   ├── ChatView.tsx              # Sticker chat UI + retry status banner
│   │   │   ├── SummaryView.tsx           # Summary card + Regenerate + error banners
│   │   │   ├── AudioPlayer.tsx           # Voice briefing scrubber & speed toggle
│   │   │   └── MarkdownRenderer.tsx      # Markdown + clickable [MM:SS] timestamp chips
│   │   ├── App.tsx                       # Studio state, BYOK panel, SSE reader, footer
│   │   ├── index.css                     # Sticker palette tokens, fonts, focus rings
│   │   └── types.ts
│   ├── public/favicon.svg
│   ├── index.html                        # Bagel Fat One & DM Sans Google Fonts
│   ├── package.json
│   └── vite.config.ts
├── render.yaml                           # Render Blueprint (Backend Web Service + Static Site)
├── plan.md                               # Initial Architecture Blueprint
├── .env.example
└── README.md
```

---

## Quickstart (Running Locally)

### Prerequisites

- **Python 3.11+** (3.13 recommended)
- **Node.js 18+** & npm
- **Required Keys:**
  - **Google Gemini API Key:** [Google AI Studio](https://aistudio.google.com/apikey)
  - **Pinecone API Key:** [Pinecone Console](https://app.pinecone.io/) (Free Starter tier, `us-east-1`)
- **Optional Services & Keys:**
  - **Groq API Key:** [Groq Console](https://console.groq.com/keys) (Whisper STT fallback for captionless videos)
  - **Supabase Project:** Run [`backend/DataBases/supabase_schema.sql`](./backend/DataBases/supabase_schema.sql) in the Supabase SQL Editor and create a Storage bucket named `video-audio`
  - **Redis:** Local Redis, Render Key Value, Redis Cloud, or Upstash (`REDIS_URL`)

---

### 1. Setup Backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `backend/.env` with your keys (see [Environment Variables Reference](#environment-variables-reference)).

Run the unit test suite:

```bash
python -m unittest discover -s tests -v
```

Start the FastAPI backend server:

```bash
uvicorn api.server:app --reload --port 8000
```

Backend API docs available at: `http://localhost:8000/docs`

---

### 2. Setup Frontend

Open a new terminal window:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. Vite proxies `/api/*` requests to `http://localhost:8000`.

---

## Deployment on Render

This repository includes a [`render.yaml`](./render.yaml) blueprint that deploys:

1. **`yt-qna-backend`** (Web Service, Free Tier, Python).
2. **`yt-qna-frontend`** (Static Site, Free Tier, Global CDN).

### Blueprint Steps:

1. Push this repository to GitHub.
2. In your [Render Dashboard](https://dashboard.render.com/), click **New > Blueprint** and connect the repository.
3. Set the required secrets (`GEMINI_API_KEY`, `PINECONE_API_KEY`) and any optional keys (`GROQ_API_KEY`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `REDIS_URL`).
4. Click **Apply** to build and deploy both services.

---

## Environment Variables Reference

| Variable                      |   Required   | Description                                                                                          |
| :---------------------------- | :-----------: | :--------------------------------------------------------------------------------------------------- |
| `GEMINI_API_KEY`            | **Yes** | Google Gemini API key for indexing embeddings and default chat, summary, and TTS.                    |
| `PINECONE_API_KEY`          | **Yes** | Pinecone API key for transcript vectors and `__qa_cache__` semantic caching.                       |
| `PINECONE_INDEX_NAME`       |      No      | Pinecone index name (default: `yt-qna`). Auto-created if missing.                                  |
| `PINECONE_CLOUD`            |      No      | Cloud provider for auto-created Pinecone index (default: `aws`).                                   |
| `PINECONE_REGION`           |      No      | Region for auto-created Pinecone index (default: `us-east-1`).                                     |
| `GROQ_API_KEY`              |      No      | Groq API key for `whisper-large-v3-turbo` fallback on captionless videos.                          |
| `SUPABASE_URL`              |      No      | Supabase project URL for persistent timelines, summaries, and TTS audio storage.                     |
| `SUPABASE_SERVICE_ROLE_KEY` |      No      | Supabase service role key used by backend REST and Storage calls.                                    |
| `SUPABASE_STORAGE_BUCKET`   |      No      | Supabase Storage bucket for TTS audio (default: `video-audio`).                                    |
| `REDIS_URL`                 |      No      | Redis connection string for distributed ingestion locks and shared job status.                       |
| `VITE_BACKEND_URL`          |      No      | Frontend API base URL when deployed separately from the backend (empty uses Vite proxy/same-origin). |

---

## License

This project is licensed under the Apache 2.0 License — see the [LICENSE](./LICENSE) file for details.
