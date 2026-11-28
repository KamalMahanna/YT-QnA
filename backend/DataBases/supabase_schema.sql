-- Run this once in your Supabase SQL Editor.
-- Also create a Storage bucket matching SUPABASE_STORAGE_BUCKET (default: "video-audio").

CREATE TABLE IF NOT EXISTS public.videos (
  video_id TEXT PRIMARY KEY,
  timeline JSONB NOT NULL DEFAULT '[]'::jsonb,
  chunk_count INTEGER NOT NULL DEFAULT 0,
  summary TEXT,
  audio_path TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
