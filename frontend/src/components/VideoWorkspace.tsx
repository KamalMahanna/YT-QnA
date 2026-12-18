import { memo, useState, useEffect, useRef, useCallback } from 'react'
import { YouTubePlayer } from './YouTubePlayer'
import { ChatView } from './ChatView'
import { SummaryView } from './SummaryView'
import type { useChatHistory } from '../useChatHistory'
import type { useVideoQueue } from '../useVideoQueue'
import { BACKEND_URL, fetchSummary, videoTitle } from '../videos'

function buildJsonHeaders(apiKey: string) {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  if (apiKey.trim()) headers['X-Gemini-Api-Key'] = apiKey.trim()
  return headers
}

interface VideoWorkspaceProps {
  detailed: boolean
  chats: ReturnType<typeof useChatHistory>
  videoId: string
  queue: ReturnType<typeof useVideoQueue>
  geminiApiKey: string
  onAddVideos: (links?: string) => void
}

const VideoSummary = memo(function VideoSummary({ videoId, number, title, detailed, chunkCount, geminiApiKey, onSeek }: {
  videoId: string
  detailed: boolean
  chunkCount?: number
  number: number
  title: string
  geminiApiKey: string
  onSeek: (seconds: number, id: string) => void
}) {
  const [restoredCount, setRestoredCount] = useState<number | null>()
  useEffect(() => {
    if (!detailed || chunkCount != null || restoredCount !== undefined) return
    const controller = new AbortController()
    fetch(`${BACKEND_URL}/api/video/status/${videoId}`, { signal: controller.signal })
      .then(response => response.ok ? response.json() : null)
      .then(data => {
        if (!controller.signal.aborted) setRestoredCount(data?.chunk_count ?? null)
      })
      .catch(() => { if (!controller.signal.aborted) setRestoredCount(null) })
    return () => controller.abort()
  }, [videoId, detailed, chunkCount, restoredCount])
  const count = chunkCount ?? restoredCount
  const requests = useRef<AbortController | null>(null)
  useEffect(() => {
    const controller = new AbortController()
    requests.current = controller
    return () => controller.abort()
  }, [])

  // Summary & TTS Audio state
  const [summary, setSummary] = useState(() => localStorage.getItem(`yt_summary_${videoId}`)?.trim() || null)
  const [isLoadingSummary, setIsLoadingSummary] = useState(false)
  const [summaryError, setSummaryError] = useState<string | null>(null)
  const [audioBlob, setAudioBlob] = useState<Blob | null>(null)
  const [isLoadingAudio, setIsLoadingAudio] = useState(false)
  const [audioError, setAudioError] = useState<string | null>(null)

  const generateSummary = useCallback(async (force: boolean) => {
    const signal = requests.current?.signal
    if (!signal || signal.aborted) return
    setIsLoadingSummary(true)
    setSummaryError(null)
    try {
      const text = await fetchSummary(videoId, force, buildJsonHeaders(geminiApiKey), signal)
      if (signal.aborted) return
      setSummary(text)
      setAudioBlob(null)
      setAudioError(null)
      try {
        localStorage.setItem(`yt_summary_${videoId}`, text)
      } catch {
        // Keep the summary readable if browser storage is full.
      }
    } catch (error) {
      if (!signal.aborted) setSummaryError(error instanceof Error ? error.message : 'Could not load the summary.')
    } finally {
      if (!signal.aborted) setIsLoadingSummary(false)
    }
  }, [videoId, geminiApiKey])

  useEffect(() => {
    if (summary || isLoadingSummary || summaryError) return
    // Defer until mount settles so Strict Mode doesn't start the same request twice.
    const timer = window.setTimeout(() => generateSummary(false), 0)
    return () => window.clearTimeout(timer)
  }, [summary, isLoadingSummary, summaryError, generateSummary])

  // Fetch TTS Audio
  const handleFetchAudio = useCallback(async () => {
    if (!summary) return
    setIsLoadingAudio(true)
    setAudioError(null)

    try {
      const res = await fetch(`${BACKEND_URL}/api/video/tts`, {
        method: 'POST',
        signal: requests.current?.signal,
        headers: buildJsonHeaders(geminiApiKey),
        body: JSON.stringify({ text: summary, video_id: videoId }),
      })
      if (res.ok) {
        const blob = await res.blob()
        setAudioBlob(blob)
      } else {
        let detail = `Audio generation failed (${res.status})`
        try {
          const errData = await res.json()
          detail = errData.detail || errData.error || detail
        } catch {
          // ignore
        }
        setAudioError(detail)
      }
    } catch (err: any) {
      setAudioError(err?.message || 'Network error generating audio.')
    } finally {
      setIsLoadingAudio(false)
    }
  }, [summary, geminiApiKey, videoId])

  return (
    <div className="border-b-2 border-ink/20 last:border-none pb-4 last:pb-0">
      {(number > 0 || detailed) && (
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2 text-sm font-bold">
          <span className="min-w-0 flex-1">{number > 0 && `Video ${number} · `}{title}</span>
          {detailed && (
            <span className="bg-sesame rounded-lg border-2 border-ink px-2 py-0.5 text-xs tabular-nums">
              {count === undefined ? 'Counting…' : count === null ? 'Count unavailable' :
                `${count.toLocaleString()} ${count === 1 ? 'chunk' : 'chunks'}`}
            </span>
          )}
        </div>
      )}
      <SummaryView
        summary={summary}
        isLoadingSummary={isLoadingSummary}
        summaryError={summaryError}
        onGenerateSummary={generateSummary}
        audioBlob={audioBlob}
        isLoadingAudio={isLoadingAudio}
        audioError={audioError}
        onFetchAudio={handleFetchAudio}
        onSeek={seconds => onSeek(seconds, videoId)}
      />
    </div>
  )
})

export function VideoWorkspace({ detailed, chats, queue, videoId, geminiApiKey, onAddVideos }: VideoWorkspaceProps) {
  const [seek, setSeek] = useState<{ id: string, seconds: number } | null>(null)
  useEffect(() => {
    if (seek && seek.id !== videoId) setSeek(null)
  }, [videoId, seek])

  const { jobs, selectVideo } = queue
  const jump = useCallback((seconds: number, id = videoId) => {
    if (!jobs.some(job => job.id === id && job.status === 'ready')) {
      window.open(`https://www.youtube.com/watch?v=${encodeURIComponent(id)}&t=${seconds}s`, '_blank', 'noopener')
      return
    }
    selectVideo(id)
    setSeek({ id, seconds })
  }, [videoId, jobs, selectVideo])

  return (
    <>
      <div className="order-1 min-w-0 lg:col-start-1 lg:row-start-1">
        <YouTubePlayer
          videoId={videoId}
          seek={seek?.id === videoId ? seek : null}
          onPlayerReady={player => {
            const title = player.getVideoData?.().title
            if (title) queue.setTitle(videoId, title)
          }}
        />
      </div>

      <div className="order-3 min-w-0 lg:col-start-2 lg:row-start-1 lg:row-span-2 bg-cream border-[3px] border-ink shadow-hard rounded-[20px] overflow-hidden flex flex-col h-[clamp(360px,calc(100svh-56.25vw-192px),600px)] lg:h-[clamp(555px,calc(100dvh-150px),800px)]">
        <ChatView
          detailed={detailed}
          sourceCount={chats.sources.length}
          session={chats.session}
          onSendMessage={text => chats.send(text, buildJsonHeaders(geminiApiKey), detailed)}
          onSeek={jump}
          onAddVideos={onAddVideos}
        >
          {queue.jobs.map((job, index) => job.status === 'ready' && (
            <VideoSummary
              key={job.id}
              detailed={detailed}
              chunkCount={job.chunk_count}
              videoId={job.id}
              number={queue.jobs.length > 1 ? index + 1 : 0}
              geminiApiKey={geminiApiKey}
              title={job.title || videoTitle(job.id) || job.id}
              onSeek={jump}
            />
          ))}
        </ChatView>
      </div>
    </>
  )
}
