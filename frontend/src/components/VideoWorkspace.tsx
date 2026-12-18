import { useState, useEffect, useRef, useCallback } from 'react'
import { YouTubePlayer } from './YouTubePlayer'
import { ChatView } from './ChatView'
import { SummaryView } from './SummaryView'
import type { useChatHistory } from '../useChatHistory'
import { BACKEND_URL, fetchSummary } from '../videos'

function buildJsonHeaders(apiKey: string) {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  if (apiKey.trim()) headers['X-Gemini-Api-Key'] = apiKey.trim()
  return headers
}

interface VideoWorkspaceProps {
  chats: ReturnType<typeof useChatHistory>
  videoId: string
  active: boolean
  readOnly: boolean
  onTitle: (title: string) => void
  geminiApiKey: string
  onAddVideos: (links?: string) => void
}

export function VideoWorkspace({
  chats, videoId, active, readOnly, onTitle, geminiApiKey, onAddVideos,
}: VideoWorkspaceProps) {
  const requests = useRef<AbortController | null>(null)
  useEffect(() => {
    const controller = new AbortController()
    requests.current = controller
    return () => controller.abort()
  }, [])

  const [seekTimestamp, setSeekTimestamp] = useState<number | null>(null)
  const session = chats.activeFor(videoId)

  // Summary & TTS Audio state
  const [summary, setSummary] = useState(() => localStorage.getItem(`yt_summary_${videoId}`)?.trim() || null)
  const [isLoadingSummary, setIsLoadingSummary] = useState(false)
  const [summaryError, setSummaryError] = useState<string | null>(null)
  const [audioBlob, setAudioBlob] = useState<Blob | null>(null)
  const [isLoadingAudio, setIsLoadingAudio] = useState(false)
  const [audioError, setAudioError] = useState<string | null>(null)

  useEffect(() => {
    if (!active) setSeekTimestamp(null)
  }, [active])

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
    if (!active || readOnly || summary || isLoadingSummary || summaryError) return
    // Defer until mount settles so Strict Mode doesn't start the same request twice.
    const timer = window.setTimeout(() => generateSummary(false), 0)
    return () => window.clearTimeout(timer)
  }, [active, readOnly, summary, isLoadingSummary, summaryError, generateSummary])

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

  if (!active) return null

  return (
    <>
      <div className="order-1 min-w-0 lg:col-start-1 lg:row-start-1">
        <YouTubePlayer
          videoId={videoId}
          seekTimestamp={seekTimestamp}
          onPlayerReady={player => {
            const title = player.getVideoData?.().title
            if (title) onTitle(title)
          }}
        />
      </div>

      <div className="order-3 min-w-0 lg:col-start-2 lg:row-start-1 lg:row-span-2 bg-cream border-[3px] border-ink shadow-hard rounded-[20px] overflow-hidden flex flex-col h-[clamp(360px,calc(100svh-56.25vw-192px),600px)] lg:h-[clamp(555px,calc(100dvh-150px),800px)]">
        <ChatView
          summaryPending={!readOnly && !summary && !summaryError}
          session={session}
          readOnly={readOnly}
          onSendMessage={text => chats.send(videoId, text, buildJsonHeaders(geminiApiKey))}
          onSeek={setSeekTimestamp}
          onNewChat={() => chats.select(videoId, null)}
          onAddVideos={onAddVideos}
        >
          {!readOnly && (
            <SummaryView
              summary={summary}
              isLoadingSummary={isLoadingSummary}
              summaryError={summaryError}
              onGenerateSummary={generateSummary}
              audioBlob={audioBlob}
              isLoadingAudio={isLoadingAudio}
              audioError={audioError}
              onFetchAudio={handleFetchAudio}
              onSeek={setSeekTimestamp}
            />
          )}
        </ChatView>
      </div>
    </>
  )
}
